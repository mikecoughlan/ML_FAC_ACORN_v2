"""
shap_figures.py
===============

The ACORN v2 SHAP figures and their summary numbers, from the test-set attributions of training/test_set_shap.py.

	python training/shap_figures.py                    # the |j| run of Sci and Op
	python training/shap_figures.py --signed           # the signed run (file names shap_signed_*)
	python training/shap_figures.py --channel spread   # what drives the ensemble spread instead of the mean

Two runs answer different questions:
	|j| run      does an input make the area's current stronger or weaker, whatever its direction?
	signed run   does an input push the area's current upward or downward (positive j = upward, the AMPERE convention)?

How importance is measured
--------------------------
For every explained map, each input's SHAP values are summed over the 120 steps of the window (its attribution S), and its
share of that map's explanation is |S| / (sum over inputs of |S|). Importance is the mean share over the maps, so areas with
very different current strengths are comparable. The time-before-t channel is the same for every window, so its
attribution is zero; it is left out.

Figures (in --output, default <training.output_folder>/figures/)
-------
	shap_importance              each input's share in the 12 regions (Sci above, Op below); inset: each region's top input
	shap_lags                    the share of the mean |attribution| within the last L minutes, against L
	shap_half_life               the lag holding half of an input's attribution, region by region
	shap_storm_<month>_<region>  one storm: the region's current (AMPERE and the models), then each input group's attribution
	shap_series_<input>_<month>  one input through the storm and its attribution in several regions, Sci and Op
	shap_combined_<model>_<input>_<month>  the input against its attribution (all maps) and its attribution in every region
	                             through the storm
	shap_numbers.txt             the summary numbers
A summary of each area (attributions summed over the window, mean |attribution| per step) is cached next to the SHAP values
(summary_<channel>/), so later runs are quick.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

import matplotlib

if __name__ == '__main__':
	matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors, patheffects
from scipy.stats import spearmanr

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))
sys.path.insert(0, str(REPOSITORY / 'training'))
from evaluation_figures import FONT_SIZES, HALO, FigureWriter, model_cmap, polar_axes  # noqa: E402

DEFAULT_CONFIG = REPOSITORY / 'config.json'
MODEL_COLOURS = {'sci': '#2f7c4f', 'op': '#a6611a'}
MODEL_LABELS = {'sci': 'ACORN Sci', 'op': 'ACORN Op'}

# Display names and units of the inputs
NAMES = {'Vx': '$V_x$', 'BX_GSE': '$B_x$', 'BY_GSM': '$B_y$', 'BZ_GSM': '$B_z$', 'proton_density': 'Np', 'sin_month': 'sin(month)',
		 'cos_month': 'cos(month)', 'sin_day_of_year': 'sin(day of year)', 'cos_day_of_year': 'cos(day of year)', 'F107': 'F10.7',
		 'SML': 'SML', 'SMU': 'SMU', 'SYM_H': 'SYM-H', 'ASY_H': 'ASY-H', 'PCN': 'PCN', 'PCS': 'PCS',
		 'missing mask': 'Missing-data mask', 'time before t': 'Time before t'}
UNITS = {'Vx': 'km/s', 'BX_GSE': 'nT', 'BY_GSM': 'nT', 'BZ_GSM': 'nT', 'proton_density': 'cm$^{-3}$', 'F107': 'sfu', 'SML': 'nT', 'SMU': 'nT',
		 'SYM_H': 'nT', 'ASY_H': 'nT', 'PCN': 'mV/m', 'PCS': 'mV/m'}

# Regions: three latitude bands x four MLT sectors, plus the whole grid
BANDS = {'R0': 'R0 (80–90°)', 'R1': 'R1 (70–79°)', 'R2': 'R2 (50–69°)'}
SECTORS = {'Dayside': 'Day', 'Dusk': 'Dusk', 'Nightside': 'Night', 'Dawn': 'Dawn'}
TWELVE_REGIONS = [f'{band} {sector}' for band in BANDS for sector in SECTORS]
AREAS = ['Overall'] + TWELVE_REGIONS

# Importance figure: one bar colour per region (a hue per MLT sector, darker towards the pole), and the inset's fill colour
# of each region's most important input
REGION_BAR_COLOURS = {'R0 Dayside': '#7a4f00', 'R1 Dayside': '#c98a00', 'R2 Dayside': '#f0c75e', 'R0 Dusk': '#8e1f2f', 'R1 Dusk': '#d1495b',
					  'R2 Dusk': '#f0a3ad', 'R0 Nightside': '#2b3742', 'R1 Nightside': '#5f6b78', 'R2 Nightside': '#aab4be',
					  'R0 Dawn': '#0b5563', 'R1 Dawn': '#2a9d8f', 'R2 Dawn': '#94d2bd'}
TOP_COLOURS = {'BZ_GSM': '#1d4e89', 'cos_month': '#d9d9d9', 'SML': '#e66101', 'BY_GSM': '#7fb3d5', 'SMU': '#fdb863', 'Vx': '#5a5a5a',
			   'proton_density': '#b2abd2', 'SYM_H': '#2a9d8f', 'F107': '#f6e8c3'}
LIGHT_FILLS = {'cos_month', 'BY_GSM', 'SMU', 'F107', 'proton_density'}				# dark text on these
BAR_EXCLUDE = ('missing mask',)														# not drawn (its share is 1-3 %)

# Lag figure: (model, input, region) lines in each panel
LAG_PANELS = {'a': [('op', 'BZ_GSM', 'R0 Dayside'), ('op', 'BZ_GSM', 'R1 Nightside'), ('op', 'BZ_GSM', 'R2 Dusk')],
			  'b': [('sci', 'SML', 'R1 Nightside'), ('sci', 'SMU', 'R1 Nightside'), ('sci', 'BZ_GSM', 'R1 Nightside')]}
LINESTYLES = ['-', '--', ':', '-.']

# Half-life figure: (model, inputs) per row
HALF_LIFE_ROWS = [('sci', ['SML', 'SMU', 'SYM_H']), ('sci', ['Vx', 'BY_GSM', 'BZ_GSM']), ('op', ['Vx', 'BY_GSM', 'BZ_GSM'])]
HALF_LIFE_MIN_SHARE = 5																# % of the region's attribution; below it the region is grey
HALF_LIFE_RANGE = (4, None)															# minutes, log colour scale; None = the largest shown

# Storm figures
STORM = ('2023-05-05', '2023-05-09')
STORM_REGION = 'R1 Nightside'
GROUPS = {'SML': ['SML'], 'SMU': ['SMU'], 'SYM-H, ASY-H': ['SYM_H', 'ASY_H'], 'Bz': ['BZ_GSM'], 'By': ['BY_GSM'],
		  'Vx, Np, Bx': ['Vx', 'proton_density', 'BX_GSE'], 'Season': ['sin_month', 'cos_month', 'sin_day_of_year', 'cos_day_of_year'],
		  'F10.7': ['F107'], 'PCN, PCS': ['PCN', 'PCS'], 'Missing-data mask': ['missing mask']}
GROUP_COLOURS = {'SML': '#b03a2e', 'SMU': '#e8927c', 'SYM-H, ASY-H': '#2a9d8f', 'Bz': '#1d4e89', 'By': '#7fb3d5', 'Vx, Np, Bx': '#8a949b',
				 'Season': '#d4a017', 'F10.7': '#efdc9a', 'PCN, PCS': '#6a4c93', 'Missing-data mask': '#d9d9d9'}
SERIES = [('BZ_GSM', ['R0 Dayside', 'R1 Dusk', 'R1 Nightside', 'R2 Dusk']), ('BY_GSM', ['R0 Dawn', 'R0 Dayside', 'R0 Dusk'])]
COMBINED = [('op', 'BZ_GSM', ['R0 Dayside', 'R1 Nightside', 'R2 Dusk']), ('op', 'BY_GSM', ['R0 Dawn', 'R0 Dayside', 'R0 Dusk'])]


def file_tag(parameter: str) -> str:
	'''A plain-text input name for file names: 'Bz', 'Vx', ...'''
	return NAMES[parameter].replace('$', '').replace('_', '').replace('(', '').replace(')', '').replace(' ', '_')


# =====================================================================================================================
# Loading
# =====================================================================================================================

def area_finished(folder: Path, number_of_maps: int) -> bool:
	'''True when an area's SHAP run has finished and its shap.npy is complete.'''
	if not all((folder / name).exists() for name in ('done.npy', 'prediction.npy', 'base_value.npy', 'meta.json', 'shap.npy')):
		return False
	try:
		return bool(np.load(folder / 'done.npy').all()) and np.load(folder / 'shap.npy', mmap_mode='r').shape[0] == number_of_maps
	except (ValueError, OSError):
		return False


def load_attributions(shap_folder, channel: int = 0, verbose: bool = True) -> dict:
	'''
	One model's attributions, summarised per area (and cached in <shap_folder>/summary_<channel>/).

	Args:
		shap_folder (Path): the output of test_set_shap.py
		channel (int): 0 the ensemble mean, 1 the spread (default 0)
		verbose (bool): say which areas are not finished (default True)

	Returns:
		dict: 'features', 'minutes' (before t of each step), 'times', 'inputs_now' (maps, parameters), 'ampere' {area: (maps,)},
			'info' (run_info), 'meta' {area: meta.json}, 'regions' {area: {'S' (maps, inputs) attribution summed over the window,
			'absstep' (steps, inputs) mean |attribution|, 'pred' (maps,), 'base'}}
	'''
	shap_folder = Path(shap_folder)
	info = json.loads((shap_folder / 'run_info.json').read_text())
	times = pd.to_datetime(np.load(shap_folder / 'times.npy'))
	cache_folder = shap_folder / f'summary_{channel}'
	regions, meta, unfinished = {}, {}, []
	for area in info['regions']:
		area_folder = shap_folder / area['tag']
		cache = cache_folder / f"{area['tag']}.npz"
		if not cache.exists():
			if not area_finished(area_folder, len(times)):
				unfinished.append(area['label'])
				continue
			shap_values = np.load(area_folder / 'shap.npy', mmap_mode='r')								# (maps, 2, steps, inputs) float16
			number_of_maps, _, number_of_steps, number_of_inputs = shap_values.shape
			window_sums, mean_absolute = np.zeros((number_of_maps, number_of_inputs), np.float32), np.zeros((number_of_steps, number_of_inputs))
			for start in range(0, number_of_maps, 4000):
				block = np.asarray(shap_values[start:start + 4000, channel], dtype=np.float32)
				window_sums[start:start + 4000] = block.sum(1)
				mean_absolute += np.abs(block).sum(0)
			cache_folder.mkdir(parents=True, exist_ok=True)
			np.savez(cache, S=window_sums, absstep=mean_absolute / number_of_maps, pred=np.load(area_folder / 'prediction.npy')[:, channel],
					 base=np.load(area_folder / 'base_value.npy')[channel])
		summary = np.load(cache)
		regions[area['label']] = {key: summary[key] for key in ('S', 'absstep', 'pred', 'base')}
		meta[area['label']] = json.loads((area_folder / 'meta.json').read_text())
	if unfinished and verbose:
		print(f'  {shap_folder}: not finished: {", ".join(unfinished)}')
	return {'features': info['feature_names'], 'minutes': np.array(info['minutes_before_t']), 'times': times,
			'inputs_now': np.load(shap_folder / 'inputs_now.npy'), 'info': info, 'meta': meta, 'regions': regions,
			'ampere': dict(zip([area['label'] for area in info['regions']], np.load(shap_folder / 'ampere_region.npy').T))}


class ShapFigures:
	'''
	The ACORN v2 SHAP figures for one run (|j| or signed) of one or more models.

	Args:
		attributions (dict): {model name ('sci', 'op'): load_attributions(...)}
		signed (bool): a signed run (default False)
	'''

	def __init__(self, attributions: dict, signed: bool = False):
		self.attributions, self.signed = attributions, signed
		self.models = list(attributions)
		self.importance = {model: pd.DataFrame({area: self.area_importance(model, area) for area in AREAS if area in attributions[model]['regions']})
						   .reindex(columns=AREAS) for model in self.models}

	def ready(self, needs, what: str) -> bool:
		'''True if every (model, area) of needs is loaded; otherwise says what is missing.'''
		lacking = sorted({f'{MODEL_LABELS.get(model, model)} {area}' for model, area in needs
						  if model not in self.attributions or area not in self.attributions[model]['regions']})
		if lacking:
			print(f'skipped {what}: waiting for {", ".join(lacking)}')
		return not lacking

	def area_importance(self, model: str, area: str) -> pd.Series:
		'''Mean share (%) of each input in an area's attributions (time-before-t left out).'''
		features = self.attributions[model]['features']
		keep = [position for position, feature in enumerate(features) if feature != 'time before t']
		window_sums = np.abs(self.attributions[model]['regions'][area]['S'][:, keep])
		totals = window_sums.sum(1, keepdims=True)
		return pd.Series(np.nanmean(window_sums / np.where(totals > 0, totals, np.nan), 0) * 100, index=[features[position] for position in keep])

	# -----------------------------------------------------------------------------------------------------------------
	# Polar sectors
	# -----------------------------------------------------------------------------------------------------------------

	def _sector_patch(self, model: str, area: str, points: int = 120) -> tuple:
		'''(theta, r) outline of a region on the polar grid, its centre, and whether it touches the pole.'''
		meta = self.attributions[model]['meta'][area]
		inner, outer = min(meta['mlat_indices']), max(meta['mlat_indices']) + 1
		start, span = meta['mlt_indices'][0], len(meta['mlt_indices'])
		arc = np.linspace(start, start + span, points) * 2 * np.pi / 24
		centre = ((start + span / 2) * 2 * np.pi / 24, (inner + outer) / 2)
		return np.r_[arc, arc[::-1]], np.r_[np.full(points, inner), np.full(points, outer)], centre, inner == 0

	def _sector_axes(self, ax, mlt_tick_step: int = 3, tick_size: int = 11) -> None:
		polar_axes(ax, tick_size, mlt_tick_step)
		ax.set_ylim(0, 40)
		ax.set_yticklabels([])
		ax.tick_params(axis='x', labelsize=tick_size, pad=1)
		ax.grid(False)

	def _top_input_polar(self, ax, model: str) -> list:
		'''Each region filled with the colour of its most important input, the input named inside.'''
		self._sector_axes(ax)
		shown = []
		for region in TWELVE_REGIONS:
			top = self.importance[model].drop(list(BAR_EXCLUDE), errors='ignore')[region].idxmax()
			shown.append(top)
			theta, radius, (theta_centre, radius_centre), at_pole = self._sector_patch(model, region)
			ax.fill(theta, radius, color=TOP_COLOURS.get(top, '#333333'), zorder=2)
			ax.plot(np.r_[theta, theta[0]], np.r_[radius, radius[0]], color='white', lw=1.2, zorder=3)
			if at_pole:
				radius_centre = 0.68 * radius.max()													# the R0 wedges meet at the pole
			ax.text(theta_centre, radius_centre, NAMES[top].replace('(', '\n('), ha='center', va='center', fontsize=8 if at_pole else 11,
					linespacing=0.85, zorder=4, color='#222222' if top in LIGHT_FILLS else 'white', fontweight='bold')
		return list(dict.fromkeys(shown))

	# -----------------------------------------------------------------------------------------------------------------
	# Figures
	# -----------------------------------------------------------------------------------------------------------------

	def importance_figure(self):
		'''Each input's mean share in the 12 regions, one panel per model, with each region's top input on a polar inset.'''
		tables = {model: self.importance[model].drop(list(BAR_EXCLUDE), errors='ignore')[TWELVE_REGIONS] for model in self.models}
		y_max = 1.12 * max(table.values.max() for table in tables.values())
		fig, axes = plt.subplots(len(self.models), 1, figsize=(15, 5.6 * len(self.models)))
		for ax, model, letter in zip(np.atleast_1d(axes), self.models, 'abcdef'):
			table = tables[model].loc[tables[model].mean(axis=1).sort_values(ascending=False).index]
			number_of_inputs, number_of_regions = len(table.index), len(TWELVE_REGIONS)
			width = 0.84 / number_of_regions
			for position, region in enumerate(TWELVE_REGIONS):
				ax.bar(np.arange(number_of_inputs) + (position - (number_of_regions - 1) / 2) * width, table[region].values, width=width * 0.92,
					   color=REGION_BAR_COLOURS[region], label=region)
			ax.set_xticks(np.arange(number_of_inputs))
			ax.set_xticklabels([NAMES[feature] for feature in table.index])
			ax.set_xlim(-0.6, number_of_inputs - 0.4)
			ax.set_ylim(0, y_max)
			ax.set_ylabel('share of attribution (%)')
			ax.set_title(f'({letter}) {MODEL_LABELS[model]}', loc='left', color=MODEL_COLOURS[model], fontweight='bold')
			ax.spines[['top', 'right']].set_visible(False)
			polar = ax.inset_axes([0.69, 0.25, 0.30, 0.75], projection='polar')
			polar.set_facecolor('none')
			shown = self._top_input_polar(polar, model)
			polar.set_title('most important input', fontsize=12, pad=4)
			polar.legend([plt.Rectangle((0, 0), 1, 1, color=TOP_COLOURS.get(feature, '#333333')) for feature in shown], [NAMES[feature] for feature in shown],
						 loc='center right', bbox_to_anchor=(-0.1, 0.5), ncol=1, frameon=False, fontsize=11, handlelength=1.2)
		handles = [plt.Rectangle((0, 0), 1, 1, color=REGION_BAR_COLOURS[f'{band} {sector}']) for sector in SECTORS for band in BANDS]
		fig.tight_layout(rect=(0, 0.14 / len(self.models), 1, 1))
		fig.legend(handles, [f'{band} {sector}' for sector in SECTORS for band in BANDS], loc='lower center', ncol=len(SECTORS), frameon=False,
				   fontsize=12, bbox_to_anchor=(0.5, 0.0), columnspacing=2.5)
		return fig

	def cumulative_lag(self, model: str, parameter: str, area: str) -> tuple:
		'''(lag in minutes, % of the mean |attribution| within the last lag minutes).'''
		attributions = self.attributions[model]
		weights = attributions['regions'][area]['absstep'][:, attributions['features'].index(parameter)]
		order = np.argsort(attributions['minutes'])
		return attributions['minutes'][order], np.cumsum(weights[order]) / weights.sum() * 100

	def half_life(self, model: str, parameter: str, area: str) -> float:
		'''The lag (minutes) within which half of the input's mean |attribution| lies (beyond 60 min: to the nearest 5 min).'''
		lag, cumulative = self.cumulative_lag(model, parameter, area)
		half = lag[np.searchsorted(cumulative, 50)]
		return 5 * np.round(half / 5) if half > 60 else half

	def lags_figure(self, panels: dict):
		'''The share of the attribution within the last L minutes, against L, for the (model, input, region) lines of each panel.'''
		fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 5.2), sharey=True, squeeze=False)
		for ax, (letter, lines) in zip(axes.flat, panels.items()):
			for (model, parameter, area), style in zip(lines, LINESTYLES):
				lag, cumulative = self.cumulative_lag(model, parameter, area)
				half = lag[np.searchsorted(cumulative, 50)]
				ax.step(np.r_[0, lag], np.r_[0, cumulative], where='post', color=MODEL_COLOURS[model], ls=style, lw=2.4,
						label=f'{NAMES[parameter]} → {area}  (half within {half:.0f} min)')
			ax.axhline(50, color='#9a9a9a', lw=1)
			ax.axvline(60, color='#c8c8c8', lw=1, ls=':')
			models = sorted({line[0] for line in lines})
			ax.set_title(f'({letter}) ' + ', '.join(MODEL_LABELS[model] for model in models), loc='left',
						 color=MODEL_COLOURS[models[0]] if len(models) == 1 else 'black')
			ax.set_xlim(0, 360)
			ax.set_xticks([0, 30, 60, 120, 180, 240, 300, 360])
			ax.set_xlabel('lag L before t (minutes)')
			ax.legend(loc='lower right', frameon=False)
		axes.flat[0].set_ylabel('attribution within the last L minutes (%)')
		axes.flat[0].set_ylim(0, 100)
		fig.tight_layout()
		return fig

	def half_life_figure(self, rows):
		'''For each (model, inputs) row: each input's half-life in every region (grey where it carries little attribution).'''
		columns = max(len(parameters) for _, parameters in rows)
		top = HALF_LIFE_RANGE[1] or max(self.half_life(model, parameter, region) for model, parameters in rows for parameter in parameters
										for region in TWELVE_REGIONS if self.importance[model].loc[parameter, region] >= HALF_LIFE_MIN_SHARE)
		norm = colors.LogNorm(HALF_LIFE_RANGE[0], top, clip=True)
		fig = plt.figure(figsize=(3.6 * columns + 1.2, 3.6 * len(rows)))
		grid = fig.add_gridspec(len(rows), columns + 1, width_ratios=[1] * columns + [0.08], wspace=0.4, hspace=0.35)
		letters = iter('abcdefghijklmnopqrstuvwxyz')
		for row_number, (model, parameters) in enumerate(rows):
			cmap = model_cmap(MODEL_COLOURS[model], 'density')
			for column_number, parameter in enumerate(parameters):
				ax = fig.add_subplot(grid[row_number, column_number], projection='polar')
				self._sector_axes(ax, mlt_tick_step=6, tick_size=10)
				for region in TWELVE_REGIONS:
					half, weak = self.half_life(model, parameter, region), self.importance[model].loc[parameter, region] < HALF_LIFE_MIN_SHARE
					theta, radius, (theta_centre, radius_centre), at_pole = self._sector_patch(model, region)
					ax.fill(theta, radius, color='#ececec' if weak else cmap(norm(half)), zorder=2)
					ax.plot(np.r_[theta, theta[0]], np.r_[radius, radius[0]], color='white', lw=1.2, zorder=3)
					if at_pole:
						radius_centre = 0.68 * radius.max()
					ax.text(theta_centre, radius_centre, f'{half:.0f}', ha='center', va='center', fontsize=8 if at_pole else 11, zorder=4,
							color='#9a9a9a' if weak else 'black', fontweight='bold', path_effects=None if weak else HALO)
				ax.set_title(f'({next(letters)}) {MODEL_LABELS[model]}: {NAMES[parameter]}', fontsize=13, color=MODEL_COLOURS[model], pad=12)
			if row_number == len(rows) - 1 or rows[row_number + 1][0] != model:					# one colour bar per model
				first = min(position for position, (other, _) in enumerate(rows) if other == model)
				bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_subplot(grid[first:row_number + 1, -1]))
				ticks = [tick for tick in (4, 8, 15, 30, 60, 120) if HALF_LIFE_RANGE[0] <= tick < 0.85 * top] + [top]
				bar.set_ticks(ticks)
				bar.set_ticklabels([f'{tick:.0f}' for tick in ticks])
				bar.minorticks_off()
				bar.set_label(f'{MODEL_LABELS[model]}: half-life (min)')
		fig.text(0.5, 0.04 - 0.005 * len(rows), f"grey: input carries < {HALF_LIFE_MIN_SHARE} % of the region's attribution", ha='center', fontsize=12,
				 color='#666666')
		return fig

	@staticmethod
	def _on_grid(times, values, step: str = '10min') -> pd.DataFrame:
		'''Values on a regular time grid, NaN in gaps (so lines and fills do not bridge missing data).'''
		grid = pd.date_range(times.min().floor(step), times.max().ceil(step), freq=step)
		return pd.DataFrame(values, index=times).reindex(grid, method='nearest', tolerance=pd.Timedelta('6min'))

	def _storm_values(self, model: str, values, storm=STORM) -> pd.DataFrame:
		times = self.attributions[model]['times']
		within = (times >= pd.Timestamp(storm[0])) & (times < pd.Timestamp(storm[1]))
		return self._on_grid(times[within], np.asarray(values)[within])

	def storm_figure(self, storm=STORM, area: str = STORM_REGION):
		'''(a) The area's current through a storm, AMPERE and each model; then each input group's attribution, stacked, per model.'''
		fig, axes = plt.subplots(1 + len(self.models), 1, figsize=(13, 3.4 + 3.6 * len(self.models)), sharex=True,
								 gridspec_kw={'height_ratios': [1] + [1.25] * len(self.models)})
		start, end = pd.Timestamp(storm[0]), pd.Timestamp(storm[1])
		ampere = self._storm_values(self.models[0], self.attributions[self.models[0]]['ampere'][area], storm)
		axes[0].plot(ampere.index, ampere[0], color='black', lw=1.6, label='AMPERE', zorder=1)
		for model in self.models:
			prediction = self._storm_values(model, self.attributions[model]['regions'][area]['pred'], storm)
			axes[0].plot(prediction.index, prediction[0], color=MODEL_COLOURS[model], lw=2, label=MODEL_LABELS[model], zorder=2)
		if self.signed:
			axes[0].axhline(0, color='#9a9a9a', lw=0.8)
		axes[0].set_ylabel(('mean j' if self.signed else 'mean |j|') + ' (µA/m²)')
		axes[0].set_title(f'(a) {area}', loc='left')
		axes[0].legend(loc='upper right', frameon=False, ncol=3)

		handles = {}
		for ax, model, letter in zip(axes[1:], self.models, 'bcdef'):
			attributions = self.attributions[model]
			features, region = attributions['features'], attributions['regions'][area]
			groups = {name: [features.index(feature) for feature in members if feature in features] for name, members in GROUPS.items()}
			groups = {name: columns for name, columns in groups.items() if columns}
			values = self._storm_values(model, np.stack([region['S'][:, columns].sum(1) for columns in groups.values()], 1), storm)
			for part in (np.clip(values.values, 0, None), np.clip(values.values, None, 0)):			# positive above zero, negative below
				base = np.zeros(len(values))
				for position, name in enumerate(groups):
					top = base + np.nan_to_num(part[:, position])
					gap = np.isnan(part[:, position])
					handles[name] = ax.fill_between(values.index, np.where(gap, np.nan, base), np.where(gap, np.nan, top), color=GROUP_COLOURS[name], lw=0)
					base = top
			total = self._storm_values(model, region['pred'] - region['base'], storm)
			ax.plot(total.index, total[0], color='black', lw=1, label='prediction − background mean')
			ax.axhline(0, color='#555555', lw=0.8)
			ax.set_ylabel('attribution (µA/m²)')
			ax.set_title(f'({letter}) {MODEL_LABELS[model]}', loc='left', color=MODEL_COLOURS[model], fontweight='bold')
		order = [name for name in GROUPS if name in handles]
		axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b\n%H:%M'))
		axes[-1].set_xlim(start, end)
		fig.tight_layout()
		fig.legend([handles[name] for name in order], order, loc='upper center', bbox_to_anchor=(0.5, 0.0), frameon=False, ncol=5, fontsize=12)
		return fig

	def input_series_figure(self, parameter: str, areas, storm=STORM):
		'''An input's value through a storm, then its attribution in each area, every model on the same axes.'''
		models = [model for model in self.models if parameter in self.attributions[model]['features']]
		fig, axes = plt.subplots(1 + len(areas), 1, figsize=(13, 2.6 + 2.2 * len(areas)), sharex=True, gridspec_kw={'height_ratios': [1.15] + [1] * len(areas)})
		first = self.attributions[models[0]]
		value = self._storm_values(models[0], first['inputs_now'][:, first['features'].index(parameter)], storm)
		axes[0].plot(value.index, value[0], color='black', lw=1.4)
		axes[0].axhline(0, color='#9a9a9a', lw=0.8)
		axes[0].set_ylabel(f'{NAMES[parameter]} ({UNITS.get(parameter, "")})')
		axes[0].set_title(f'(a) {NAMES[parameter]} at t', loc='left')
		limit = 0
		for ax, area, letter in zip(axes[1:], areas, 'bcdefghij'):
			for model in models:
				attributions = self.attributions[model]
				attribution = self._storm_values(model, attributions['regions'][area]['S'][:, attributions['features'].index(parameter)], storm)
				ax.plot(attribution.index, attribution[0], color=MODEL_COLOURS[model], lw=1.8, zorder=2, label=f'{MODEL_LABELS[model]}: {NAMES[parameter]}')
				limit = max(limit, np.nanmax(np.abs(attribution[0])))
			ax.axhline(0, color='#555555', lw=0.8)
			ax.set_ylabel('attribution\n(µA/m²)')
			ax.set_title(f'({letter}) {NAMES[parameter]} → {area}', loc='left')
		for ax in axes[1:]:
			ax.set_ylim(-1.1 * limit, 1.1 * limit)
		axes[1].legend(loc='upper left', frameon=False, ncol=3, fontsize=11)
		axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b\n%H:%M'))
		axes[-1].set_xlim(pd.Timestamp(storm[0]), pd.Timestamp(storm[1]))
		fig.tight_layout()
		return fig

	def _sign_panel(self, ax, model: str, parameter: str, area: str, letter: str):
		'''An input's value at t against its attribution in one area, every explained map (2-D histogram, log counts).'''
		attributions = self.attributions[model]
		column = attributions['features'].index(parameter)
		x, y = attributions['inputs_now'][:, column], attributions['regions'][area]['S'][:, column]
		finite = np.isfinite(x) & np.isfinite(y)
		x, y = x[finite], y[finite]
		image = ax.hist2d(x, y, bins=[np.linspace(*np.percentile(x, [0.5, 99.5]), 70), np.linspace(*np.percentile(y, [0.5, 99.5]), 70)],
						  cmap=model_cmap(MODEL_COLOURS[model], 'density'), norm=colors.LogNorm(), cmin=1)[3]
		ax.axhline(0, color='#7a7a7a', lw=1, ls='--')
		ax.axvline(0, color='#7a7a7a', lw=1, ls='--')
		ax.set_title(f'({letter}) {area}    ρ = {spearmanr(x, y)[0]:+.2f}', loc='left', fontsize=14)
		ax.set_xlabel(f'{NAMES[parameter]} ({UNITS[parameter]})')
		ax.set_ylabel('attribution (µA/m²)')
		return image

	def input_combined_figure(self, model: str, parameter: str, scatter_areas, storm=STORM):
		'''
		Top: the input against its attribution in three areas (every test map). Below: its attribution through the storm in all
		twelve regions, one strip per MLT sector (rows R0, R1, R2), with the input's value drawn over each strip.
		'''
		attributions = self.attributions[model]
		column = attributions['features'].index(parameter)
		value = self._storm_values(model, attributions['inputs_now'][:, column], storm)
		strips_by_sector = {sector: self._storm_values(model, np.stack([attributions['regions'][f'{band} {sector}']['S'][:, column] for band in BANDS], 1), storm)
							for sector in SECTORS}
		limit = np.nanpercentile(np.abs(np.concatenate([strip.values.ravel() for strip in strips_by_sector.values()])), 99.5)
		value_limit = np.nanmax(np.abs(value[0])) * 1.1

		fig = plt.figure(figsize=(14, 14))
		outer = fig.add_gridspec(2, 2, height_ratios=[1, 2.3], width_ratios=[1, 0.022], hspace=0.22, wspace=0.13)
		top = outer[0, 0].subgridspec(1, len(scatter_areas), wspace=0.42)
		strips = outer[1, 0].subgridspec(len(SECTORS), 1, hspace=0.38)
		letters = iter('abcdefghij')
		for position, area in enumerate(scatter_areas):
			density_image = self._sign_panel(fig.add_subplot(top[0, position]), model, parameter, area, next(letters))
		axes = []
		for position, sector in enumerate(SECTORS):
			ax = fig.add_subplot(strips[position, 0], sharex=axes[0] if axes else None)
			axes.append(ax)
			strip = strips_by_sector[sector]
			times = mdates.date2num(strip.index.to_pydatetime())
			step = times[1] - times[0]
			attribution_image = ax.pcolormesh(np.r_[times - step / 2, times[-1] + step / 2], np.arange(len(BANDS) + 1), np.ma.masked_invalid(strip.values.T),
											  cmap='bwr', vmin=-limit, vmax=limit, shading='flat')
			ax.set_yticks(np.arange(len(BANDS)) + 0.5)
			ax.set_yticklabels(list(BANDS))
			ax.set_ylim(len(BANDS), 0)
			ax.set_title(f'({next(letters)}) {sector}', loc='left', fontsize=14)
			twin = ax.twinx()																			# the input itself, over the strip
			twin.plot(value.index, value[0], color='black', lw=1.2, path_effects=[patheffects.withStroke(linewidth=2.6, foreground='white')])
			twin.axhline(0, color='black', lw=0.6, ls=':')
			twin.set_ylim(-value_limit, value_limit)
			twin.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=3, symmetric=True, integer=True))
			twin.yaxis.tick_left()
			twin.yaxis.set_label_position('left')
			ax.yaxis.tick_right()
			ax.tick_params(axis='y', length=0)
			twin.set_ylabel(f'{NAMES[parameter]} ({UNITS.get(parameter, "")})', fontsize=12)
			twin.tick_params(axis='y', labelsize=11)
			if position < len(SECTORS) - 1:
				ax.tick_params(axis='x', labelbottom=False)
		axes[-1].xaxis_date()
		axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b\n%H:%M'))
		axes[-1].set_xlim(pd.Timestamp(storm[0]), pd.Timestamp(storm[1]))
		fig.colorbar(density_image, cax=fig.add_subplot(outer[0, 1]), label='counts')
		bar = fig.colorbar(attribution_image, cax=fig.add_subplot(outer[1, 1]))
		bar.set_label('attribution (µA/m²)\n' + ('blue: downward, red: upward' if self.signed else 'blue lowers |j|, red raises it'))
		fig.suptitle(f'{MODEL_LABELS[model]}: {NAMES[parameter]}', x=0.06, y=0.935, ha='left', fontsize=22, color=MODEL_COLOURS[model], fontweight='bold')
		return fig

	def numbers(self) -> str:
		'''The summary numbers: top input per region, overall importance, lag shares and completeness.'''
		lines = ['Top input per region:']
		top = {model: self.importance[model][TWELVE_REGIONS].idxmax() for model in self.models}
		lines.append(pd.DataFrame({MODEL_LABELS[model]: top[model].map(NAMES) for model in self.models}).to_string())
		for model in self.models:
			lines.append(f"\n{MODEL_LABELS[model]}: whole grid {self.importance[model]['Overall'].sort_values(ascending=False).head(4).round(1).to_dict()}")
			lines.append(f"{MODEL_LABELS[model]}: mean of the 12 regions {self.importance[model][TWELVE_REGIONS].mean(axis=1).sort_values(ascending=False).head(4).round(1).to_dict()}")
		for lines_of_panel in LAG_PANELS.values():
			for model, parameter, area in lines_of_panel:
				if model in self.attributions:
					lag, cumulative = self.cumulative_lag(model, parameter, area)
					lines.append(f'{MODEL_LABELS[model]} {NAMES[parameter]} -> {area}: {np.interp(15, lag, cumulative):.0f}% within 15 min, '
								 f'{np.interp(60, lag, cumulative):.0f}% within 60 min')
		for model in self.models:
			regions = self.attributions[model]['regions']
			completeness = [np.corrcoef(regions[area]['S'].sum(1), regions[area]['pred'] - regions[area]['base'])[0, 1] for area in AREAS]
			lines.append(f'{MODEL_LABELS[model]}: completeness r from {min(completeness):.3f} to {max(completeness):.3f} across areas')
		return '\n'.join(lines)

	def save_all(self, writer: FigureWriter) -> None:
		'''Every figure whose areas are all finished, and the summary numbers.'''
		prefix = 'shap_signed_' if self.signed else 'shap_'
		if self.ready([(model, area) for model in self.models for area in TWELVE_REGIONS], 'importance'):
			writer.figure(self.importance_figure(), f'{prefix}importance')
		lag_panels = {letter: [line for line in lines if line[0] in self.attributions] for letter, lines in LAG_PANELS.items()}
		lag_panels = {letter: lines for letter, lines in lag_panels.items() if lines}
		if lag_panels and self.ready([(model, area) for lines in lag_panels.values() for model, _, area in lines], 'lags'):
			writer.figure(self.lags_figure(lag_panels), f'{prefix}lags')
		rows = [row for row in HALF_LIFE_ROWS if row[0] in self.attributions]
		if rows and self.ready([(model, area) for model, _ in rows for area in TWELVE_REGIONS], 'half-life'):
			writer.figure(self.half_life_figure(rows), f'{prefix}half_life')
		if self.ready([(model, STORM_REGION) for model in self.models], 'storm'):
			writer.figure(self.storm_figure(), f"{prefix}storm_{STORM[0][:7]}_{STORM_REGION.replace(' ', '_')}")
		for parameter, areas in SERIES:
			if self.ready([(model, area) for model in self.models for area in areas], f'series {parameter}'):
				writer.figure(self.input_series_figure(parameter, areas), f'{prefix}series_{file_tag(parameter)}_{STORM[0][:7]}')
		for model, parameter, scatter_areas in COMBINED:
			if model in self.attributions and self.ready([(model, area) for area in TWELVE_REGIONS], f'combined {model} {parameter}'):
				writer.figure(self.input_combined_figure(model, parameter, scatter_areas), f'{prefix}combined_{model}_{file_tag(parameter)}_{STORM[0][:7]}')
		if self.ready([(model, area) for model in self.models for area in AREAS], 'numbers'):
			numbers = self.numbers()
			(writer.output_folder / f'{prefix}numbers.txt').write_text(numbers)
			print(numbers)
		for model in self.models:
			self.importance[model].round(3).to_csv(writer.output_folder / f'{prefix}importance_{model}.csv')


def main():
	parser = argparse.ArgumentParser(description='The ACORN v2 SHAP figures (see the module docstring).')
	parser.add_argument('--models', nargs='+', default=['sci', 'op'], help="models in config.json 'models' (default sci op)")
	parser.add_argument('--signed', action='store_true', help='the signed run (test_set_shap.py --signed)')
	parser.add_argument('--channel', choices=['mean', 'spread'], default='mean')
	parser.add_argument('--shap-folder', action='append', default=[], metavar='MODEL=FOLDER', help="a model's SHAP folder (default <run folder>/<model>/shap)")
	parser.add_argument('--output', default=None, help='output folder (default <training.output_folder>/figures)')
	parser.add_argument('--formats', nargs='+', default=['png'])
	parser.add_argument('--dpi', type=int, default=300)
	parser.add_argument('--config', default=str(DEFAULT_CONFIG))
	arguments = parser.parse_args()

	plt.rcParams.update(FONT_SIZES)
	config = json.loads(Path(arguments.config).read_text())
	runs_folder = Path(arguments.config).parent / config['training']['output_folder']
	folders = dict(item.split('=', 1) for item in arguments.shap_folder)
	attributions = {}
	for model in arguments.models:
		MODEL_COLOURS.setdefault(model, '#6a4c93')
		MODEL_LABELS.setdefault(model, f'ACORN {model}')
		folder = Path(folders.get(model, runs_folder / model / ('shap_signed' if arguments.signed else 'shap')))
		if (folder / 'run_info.json').exists():
			attributions[model] = load_attributions(folder, 0 if arguments.channel == 'mean' else 1)
			if attributions[model]['info'].get('absolute', True) == arguments.signed:
				raise ValueError(f"{folder} is {'an |j|' if arguments.signed else 'a signed'} run; use {'no ' if arguments.signed else ''}--signed")
		else:
			print(f'{model}: no SHAP run in {folder}')
	if not attributions:
		raise SystemExit('No SHAP runs found: run training/test_set_shap.py first.')
	writer = FigureWriter(arguments.output or runs_folder / 'figures', arguments.formats, arguments.dpi)
	if arguments.channel == 'spread':
		writer.prefix = 'spread_'
	ShapFigures(attributions, arguments.signed).save_all(writer)
	print(f'\nSaved to {writer.output_folder}')


if __name__ == '__main__':
	main()
