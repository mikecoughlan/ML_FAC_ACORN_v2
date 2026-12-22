"""
plotting.py
===========

Polar maps, videos and the real-time figure of ACORN predictions.

	from ensemble_prediction import ACORNEnsemble
	from plotting import plot_time, plot_all, make_video

	result = ACORNEnsemble('sci').predict(start='2023-05-06 00:00', end='2023-05-06 12:00', frequency_minutes=10)
	plot_time(result, 0, 'first.png')                 # one figure: ensemble mean and spread
	plot_all(result, 'plots/')                        # one PNG per time
	make_video(result, 'storm.mp4', fps=10)           # an animation through the times (.mp4 or .gif)

Each frame shows the ensemble mean (red = upward current, blue = downward) and the ensemble spread on polar maps: the pole
in the centre, 40 deg MLAT (the edge of the grid) at the edge, noon at the top, midnight at the bottom and dawn (06 MLT) on the right. All frames
of one call share the same colour scales, so they can be compared with each other.

This module leaves the matplotlib backend alone, so figures show inline in a notebook. The command-line scripts choose the
file-only backend ('Agg') themselves before importing it.

Videos: .mp4 needs ffmpeg, either from the imageio-ffmpeg package (in requirements.txt) or an ffmpeg on the PATH. If
neither is found, the video is written as an animated .gif instead (larger, but needs nothing extra).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation

try:
	from tqdm.auto import tqdm
except ImportError:																	# progress bars are optional
	tqdm = None

LOWEST_MLAT_SHOWN = 40																# edge of the polar plots, deg MLAT (the whole grid)


# =====================================================================================================================
# Colour scales
# =====================================================================================================================

def colour_limits(result, mean_limit: Optional[float] = None, spread_limit: Optional[float] = None) -> tuple:
	'''
	The colour limits shared by every frame of one call: the 99.9th percentile of |mean| and of the spread over all times,
	so a single extreme cell does not wash out the rest.

	Args:
		result (ACORNPrediction): the predictions
		mean_limit (float, optional): use this limit for the mean maps instead (uA/m^2)
		spread_limit (float, optional): use this limit for the spread maps instead (uA/m^2)

	Returns:
		tuple of float: (mean_limit, spread_limit)
	'''
	if mean_limit is None:
		mean_limit = float(np.percentile(np.abs(result.mean), 99.9)) or 1.0
	if spread_limit is None:
		spread_limit = float(np.percentile(result.std, 99.9)) or 1.0
	return mean_limit, spread_limit


def nice_limit(values: np.ndarray, percentile: float = 99.5, smallest: float = 0.05) -> float:
	'''
	A colour-bar limit suited to one map: the given percentile of |values|, rounded up to 1, 1.5, 2, 3, 5 or 7.5 x 10^n and at
	least `smallest`. A quiet map and a storm map both use the full colour range.

	Args:
		values (np.ndarray): the map
		percentile (float): percentile of |values| the limit covers (default 99.5)
		smallest (float): the smallest limit returned (default 0.05)

	Returns:
		float: the limit
	'''
	value = max(float(np.percentile(np.abs(values), percentile)), smallest)
	decade = 10 ** np.floor(np.log10(value))
	return round(float(next(step * decade for step in (1, 1.5, 2, 3, 5, 7.5, 10) if step * decade >= value * (1 - 1e-9))), 10)


# =====================================================================================================================
# One polar map
# =====================================================================================================================

def polar_panel(ax, grid: np.ndarray, cmap: str, vmin: float, vmax: float, title: str = ''):
	'''
	Draws one (50, 24) map on a polar axis: row 0 (89 deg MLAT) at the centre, the columns MLT 0 ... 23 h.

	Args:
		ax: a matplotlib polar axis
		grid (np.ndarray): (50, 24) map
		cmap (str): colour map name
		vmin, vmax (float): colour limits
		title (str): panel title (default none)

	Returns:
		the mesh drawn, for a colour bar
	'''
	theta = np.linspace(0, 2 * np.pi, 25)												# MLT 0 ... 24 h -> 0 ... 2 pi (cell edges)
	radius = np.arange(51)																# colatitude 1 ... 50 deg (cell edges; row 0 = 89 deg)
	ax.set_theta_zero_location('S')													# midnight at the bottom, so noon at the top and dawn right
	mesh = ax.pcolormesh(theta, radius, grid, cmap=cmap, vmin=vmin, vmax=vmax, shading='flat')
	ax.set_ylim(0, 90 - LOWEST_MLAT_SHOWN)
	latitude_rings = np.arange(10, 90 - LOWEST_MLAT_SHOWN + 1, 10)
	ax.set_yticks(latitude_rings)
	ax.set_yticklabels([f'{90 - ring}°' for ring in latitude_rings], fontsize=7)
	ax.set_xticks(np.linspace(0, 2 * np.pi, 4, endpoint=False))
	ax.set_xticklabels(['00', '06', '12', '18'])
	ax.grid(alpha=0.4)
	if title:
		ax.set_title(title, fontsize=11, pad=10)
	return mesh


# =====================================================================================================================
# A frame: mean and spread
# =====================================================================================================================

def _make_frame_figure(mean_limit: float, spread_limit: float) -> tuple:
	'''The two-panel figure (mean, spread) with colour bars. Returns the figure, the two meshes and the title text.'''
	figure, axes = plt.subplots(1, 2, figsize=(11, 5.4), subplot_kw={'projection': 'polar'})
	blank_map = np.zeros((50, 24))
	mean_mesh = polar_panel(axes[0], blank_map, 'bwr', -mean_limit, mean_limit, 'Ensemble mean')
	spread_mesh = polar_panel(axes[1], blank_map, 'Purples', 0, spread_limit, 'Ensemble spread')
	figure.colorbar(mean_mesh, ax=axes[0], shrink=0.75, pad=0.1, label='current density (µA/m²), + upward')
	figure.colorbar(spread_mesh, ax=axes[1], shrink=0.75, pad=0.1, label='spread (µA/m²)')
	title = figure.suptitle('', fontsize=13)
	return figure, mean_mesh, spread_mesh, title


def _frame_title(result, time_index: int) -> str:
	'''The title of one frame: model, time and the missing fraction of its input window.'''
	text = f'ACORN {result.model.capitalize()} v2   {result.times[time_index]:%Y-%m-%d %H:%M} UT'
	missing_fraction = result.missing_fraction[time_index]
	if missing_fraction > 0:
		text += f'   (input window {missing_fraction:.0%} missing)'
	return text


def _show_time(result, time_index: int, mean_mesh, spread_mesh, title) -> None:
	'''Puts the maps and title of one predicted time into the frame figure.'''
	mean_mesh.set_array(result.mean[time_index].ravel())
	spread_mesh.set_array(result.std[time_index].ravel())
	title.set_text(_frame_title(result, time_index))


def plot_time(result, time_index: int, file_path, mean_limit: Optional[float] = None, spread_limit: Optional[float] = None,
			  dpi: int = 120) -> Path:
	'''
	Saves the mean and spread of one predicted time as a PNG.

	Args:
		result (ACORNPrediction): the predictions
		time_index (int): which predicted time
		file_path (str or Path): the PNG to write
		mean_limit, spread_limit (float, optional): colour limits (default: colour_limits over all times of result)
		dpi (int): resolution (default 120)

	Returns:
		Path: the file written
	'''
	mean_limit, spread_limit = colour_limits(result, mean_limit, spread_limit)
	figure, mean_mesh, spread_mesh, title = _make_frame_figure(mean_limit, spread_limit)
	_show_time(result, time_index, mean_mesh, spread_mesh, title)
	figure.savefig(file_path, dpi=dpi, bbox_inches='tight')
	plt.close(figure)
	return Path(file_path)


def plot_all(result, folder, mean_limit: Optional[float] = None, spread_limit: Optional[float] = None, dpi: int = 120,
			 progress: bool = True) -> Path:
	'''
	Saves one PNG per predicted time, all on the same colour scales, named acorn_<model>_YYYYMMDD_HHMM.png.

	Args:
		result (ACORNPrediction): the predictions
		folder (str or Path): where to write (created if needed)
		mean_limit, spread_limit (float, optional): colour limits (default: colour_limits over all times)
		dpi (int): resolution (default 120)
		progress (bool): show a progress bar (default True)

	Returns:
		Path: the folder
	'''
	folder = Path(folder)
	folder.mkdir(parents=True, exist_ok=True)
	mean_limit, spread_limit = colour_limits(result, mean_limit, spread_limit)
	figure, mean_mesh, spread_mesh, title = _make_frame_figure(mean_limit, spread_limit)
	time_indices = range(len(result))
	if progress and tqdm is not None:
		time_indices = tqdm(time_indices, desc='Plotting', unit='map')
	for time_index in time_indices:
		_show_time(result, time_index, mean_mesh, spread_mesh, title)
		figure.savefig(folder / f'acorn_{result.model}_{result.times[time_index]:%Y%m%d_%H%M}.png', dpi=dpi, bbox_inches='tight')
	plt.close(figure)
	return folder


# =====================================================================================================================
# Video
# =====================================================================================================================

def _ffmpeg_available() -> bool:
	'''True if matplotlib can write .mp4: through imageio-ffmpeg's bundled program, or an ffmpeg on the PATH.'''
	try:
		import imageio_ffmpeg
		matplotlib.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
		return True
	except Exception:																	# noqa: BLE001 -- not installed or not usable
		return shutil.which('ffmpeg') is not None


def make_video(result, file_path, fps: int = 10, mean_limit: Optional[float] = None, spread_limit: Optional[float] = None,
			   dpi: int = 100, progress: bool = True) -> Path:
	'''
	Animates the mean and spread through all predicted times. If .mp4 is asked for but no ffmpeg is found, a .gif with the
	same name is written instead (with a message).

	Args:
		result (ACORNPrediction): the predictions (at least 2 times)
		file_path (str or Path): .mp4 or .gif (.mp4 is added if neither)
		fps (int): frames (predicted times) per second; with 2-minute predictions, 15 shows half an hour per second (default 10)
		mean_limit, spread_limit (float, optional): colour limits (default: colour_limits over all times)
		dpi (int): resolution (default 100)
		progress (bool): show a progress bar (default True)

	Returns:
		Path: the file written
	'''
	if len(result) < 2:
		raise ValueError('A video needs at least 2 predicted times (use --start/--end, --date or a timestamps file).')
	file_path = Path(file_path)
	if file_path.suffix not in ('.mp4', '.gif'):
		file_path = file_path.with_name(file_path.name + '.mp4')
	if file_path.suffix == '.mp4' and not _ffmpeg_available():
		file_path = file_path.with_suffix('.gif')
		print(f'ffmpeg not found (pip install imageio-ffmpeg for .mp4); writing an animated GIF instead: {file_path}')
	writer = animation.FFMpegWriter(fps=fps, bitrate=2400) if file_path.suffix == '.mp4' else animation.PillowWriter(fps=fps)

	mean_limit, spread_limit = colour_limits(result, mean_limit, spread_limit)
	figure, mean_mesh, spread_mesh, title = _make_frame_figure(mean_limit, spread_limit)

	# .mp4 (H.264) needs an even number of pixels in each direction
	width, height = (2 * round(size * dpi / 2) / dpi for size in figure.get_size_inches())
	figure.set_size_inches(width, height)

	progress_bar = tqdm(total=len(result), desc='Video', unit='frame') if progress and tqdm is not None else None
	with writer.saving(figure, str(file_path), dpi):
		for time_index in range(len(result)):
			_show_time(result, time_index, mean_mesh, spread_mesh, title)
			writer.grab_frame()
			if progress_bar is not None:
				progress_bar.update()
	if progress_bar is not None:
		progress_bar.close()
	plt.close(figure)
	return file_path


# =====================================================================================================================
# Real-time figure: the latest maps and the integrated current through the run
# =====================================================================================================================

def realtime_figure(live, model_colour: str = '#a6611a'):
	'''
	The figure of a real-time run: the ensemble mean and spread at the latest predicted time (colour bars scaled to these
	maps with nice_limit), and the integrated |j| through the run (the mean of the members' totals, with their 5-95 % range)
	with a 'now' line for live runs.

	Args:
		live (realtime_inputs.LivePrediction): from LiveData.predict_latest
		model_colour (str): colour of the integrated current (default '#a6611a', the Op model's colour)

	Returns:
		matplotlib.figure.Figure
	'''
	result, member_totals, now = live.result, live.integrated_current, live.now
	figure = plt.figure(figsize=(12, 10))
	layout = figure.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.3, wspace=0.25)

	# The latest mean and spread maps
	mean_limit, spread_limit = nice_limit(result.mean[-1]), nice_limit(result.std[-1], smallest=0.02)
	panels = [(result.mean[-1], 'bwr', -mean_limit, mean_limit, 'Ensemble mean', 'current density (µA/m²), + upward', 'both'),
			  (result.std[-1], 'Purples', 0, spread_limit, 'Ensemble spread', 'spread (µA/m²)', 'max')]
	for column, (map_values, cmap, low, high, title, colour_bar_label, extend) in enumerate(panels):
		ax = figure.add_subplot(layout[0, column], projection='polar')
		mesh = polar_panel(ax, map_values, cmap, low, high, title)
		figure.colorbar(mesh, ax=ax, shrink=0.7, pad=0.1, label=colour_bar_label, extend=extend)

	# The integrated current through the run
	ax = figure.add_subplot(layout[1, :])
	low, high = np.percentile(member_totals, [5, 95], axis=1)
	ax.fill_between(result.times, low, high, color=model_colour, alpha=0.25, lw=0, label='5-95 % of members')
	ax.plot(result.times, member_totals.mean(1), color=model_colour, lw=2, label=f'ACORN {result.model.capitalize()} (mean of members)')
	if now is not None:
		ax.axvline(now, color='k', ls='--', lw=1)
		ax.text(now, ax.get_ylim()[1], ' now', va='top', fontsize=11)
	ax.set_ylabel('Integrated |FAC| (MA)')
	ax.set_xlabel('UT')
	ax.legend(loc='upper left', frameon=False)
	for side in ('top', 'right'):
		ax.spines[side].set_visible(False)

	made = f'made {now:%Y-%m-%d %H:%M} UT from the {live.source}' if now is not None else f'chosen time, from the {live.source}'
	figure.suptitle(f'ACORN {result.model.capitalize()} v2, {result.times[-1]:%Y-%m-%d %H:%M} UT\n({made})', fontsize=15,
					fontweight='bold', y=0.99)
	figure.subplots_adjust(top=0.86)
	return figure


# =====================================================================================================================
# SHAP figures (shap_explain.py)
# =====================================================================================================================

def outline_area(ax, rows, columns, colour: str = 'limegreen') -> None:
	'''
	Draws the outline of an area on a polar map from polar_panel: every cell edge between a cell in the area and one outside.

	Args:
		ax: the polar axis
		rows, columns (list of int): the area's cells
		colour (str): line colour (default 'limegreen')
	'''
	inside = np.zeros((52, 24), bool)												# one empty row either side of the 50 grid rows
	inside[1:-1][np.ix_(list(rows), list(columns))] = True
	arc = np.linspace(0, 1, 12)														# points along one cell's latitude edge
	for padded_row, column in zip(*np.nonzero(inside)):
		row = padded_row - 1
		for row_step, edge_radius in ((-1, row), (1, row + 1)):						# poleward and equatorward edges
			if not inside[padded_row + row_step, column]:
				ax.plot((column + arc) * 2 * np.pi / 24, np.full(arc.size, edge_radius), color=colour, lw=2.2, solid_capstyle='round')
		for column_step, edge_column in ((-1, column), (1, column + 1)):				# the two MLT edges (MLT wraps around)
			if not inside[padded_row, (column + column_step) % 24]:
				ax.plot([edge_column * 2 * np.pi / 24] * 2, [row, row + 1], color=colour, lw=2.2, solid_capstyle='round')


def shap_figure(explanations, mean_map: Optional[np.ndarray] = None):
	'''
	SHAP explanations of one time, one column per area, side by side: the area on the mean map (if mean_map is given), the
	net effect of each input parameter (bars, one scale for all areas), and when in the window each parameter mattered (heat
	map, one colour scale for all areas). The parameters are in the same order in every column.

	Args:
		explanations (list of shap_explain.Explanation, or one): the areas, all for the same time
		mean_map (np.ndarray, optional): (50, 24) the ensemble mean at that time, for the area maps

	Returns:
		matplotlib.figure.Figure
	'''
	from shap_explain import LABELS

	explanations = list(explanations) if isinstance(explanations, (list, tuple)) else [explanations]
	parameter_columns = explanations[0].parameter_columns()
	parameter_names = [explanations[0].input_names[column] for column in parameter_columns]
	net_effects = np.array([1e3 * explanation.net[parameter_columns] for explanation in explanations])			# nA/m^2
	step_effects = [1e3 * explanation.shap_values[:, parameter_columns] for explanation in explanations]
	parameter_order = np.argsort(-np.abs(net_effects).max(0))												# largest effect first
	minutes_before_t = explanations[0].minutes_before_t

	number_of_areas, has_map = len(explanations), mean_map is not None
	row_heights = [1.3] * has_map + [1, 1.15]
	figure = plt.figure(figsize=(6.2 * number_of_areas + 1.6, 3.3 * sum(row_heights) + 0.6))
	layout = figure.add_gridspec(len(row_heights), number_of_areas + 1, height_ratios=row_heights,
								 width_ratios=[1] * number_of_areas + [0.04], hspace=0.45, wspace=0.12)
	bar_limit = 1.1 * max(np.abs(net_effects).max(), 1e-9)
	colour_limit = max(max(np.abs(effects).max() for effects in step_effects), 1e-9)
	bar_positions = np.arange(len(parameter_order))
	tick_minutes = [360, 240, 120, 60, 30, 0]
	ordered_labels = [LABELS.get(parameter_names[index], parameter_names[index]) for index in parameter_order]

	for column, (explanation, net_effect, effects) in enumerate(zip(explanations, net_effects, step_effects)):
		first_row = 0
		if has_map:																						# the area on the mean map
			ax = figure.add_subplot(layout[0, column], projection='polar')
			map_limit = nice_limit(mean_map)
			polar_panel(ax, mean_map, 'bwr', -map_limit, map_limit)
			outline_area(ax, explanation.rows, explanation.columns)
			ax.set_title(explanation.label, fontsize=15, fontweight='bold', pad=14)
			first_row = 1

		ax = figure.add_subplot(layout[first_row, column])													# net effect of each parameter
		ax.barh(bar_positions, net_effect[parameter_order], color=['#b2182b' if value >= 0 else '#2166ac' for value in net_effect[parameter_order]])
		ax.axvline(0, color='k', lw=0.8)
		ax.set_xlim(-bar_limit, bar_limit)
		ax.set_ylim(len(parameter_order) - 0.5, -0.5)
		ax.set_yticks(bar_positions, ordered_labels if column == 0 else [], fontsize=12)
		ax.set_xlabel('Net SHAP (nA/m$^2$)')
		ax.set_title(('' if has_map else f'{explanation.label}\n') +
					 f'prediction {explanation.prediction:.3f} vs climatology {explanation.climatology:.3f} $\\mu$A/m$^2$', fontsize=11)
		for side in ('top', 'right'):
			ax.spines[side].set_visible(False)

		ax = figure.add_subplot(layout[first_row + 1, column])												# when in the window
		mesh = ax.pcolormesh(np.arange(effects.shape[0] + 1), np.arange(len(parameter_order) + 1), effects[:, parameter_order].T,
							 cmap='bwr', vmin=-colour_limit, vmax=colour_limit)
		ax.set_ylim(len(parameter_order), 0)
		ax.set_yticks(bar_positions + 0.5, ordered_labels if column == 0 else [], fontsize=12)
		ax.set_xticks([int(np.argmin(np.abs(minutes_before_t - minutes))) + 0.5 for minutes in tick_minutes], [str(minutes) for minutes in tick_minutes])
		ax.axvline(60, color='k', lw=1, ls='--')																# 5-minute means before, single minutes after
		ax.set_xlabel('Minutes before the predicted time')
		if column == 0:
			ax.text(30, -0.2, '5-min means', ha='center', va='bottom', fontsize=10)
			ax.text(90, -0.2, '1-min values', ha='center', va='bottom', fontsize=10)

	colour_bar_axis = figure.add_subplot(layout[first_row + 1, number_of_areas])
	figure.colorbar(mesh, cax=colour_bar_axis).set_label('SHAP (nA/m$^2$ per step)')
	figure.suptitle(f'What drives the prediction at {explanations[0].time:%Y-%m-%d %H:%M} UT: mean |j| over each area, against the '
					f'training climatology\n(red raises |j|, blue lowers it)', fontsize=15, fontweight='bold')
	return figure


def lag_profile_figure(explanations, number_of_parameters: int = 3):
	'''
	For each area (one column each), SHAP through the window (red) with the parameter's own value (grey), for the input
	parameters with the largest net effect. The month terms and F10.7 are constant through a window and are not shown.

	Args:
		explanations (list of shap_explain.Explanation, or one): the areas, all for the same time
		number_of_parameters (int): parameters shown for each area (default 3)

	Returns:
		matplotlib.figure.Figure
	'''
	from shap_explain import LABELS, SLOW_PARAMETERS

	explanations = list(explanations) if isinstance(explanations, (list, tuple)) else [explanations]
	minutes = -explanations[0].minutes_before_t
	figure, axes = plt.subplots(number_of_parameters, len(explanations), figsize=(7 * len(explanations), 2.6 * number_of_parameters + 0.8),
								sharex=True, squeeze=False)
	for column, explanation in enumerate(explanations):
		parameter_columns = explanation.parameter_columns(leave_out=SLOW_PARAMETERS)
		effects = 1e3 * explanation.shap_values[:, parameter_columns]											# nA/m^2
		for row, index in enumerate(np.argsort(-np.abs(effects.sum(0)))[:number_of_parameters]):
			name = explanation.input_names[parameter_columns[index]]
			ax = axes[row, column]
			ax.plot(minutes, effects[:, index], color='#b2182b', lw=1.6, drawstyle='steps-mid')
			ax.axhline(0, color='k', lw=0.7)
			ax.axvline(-60, color='k', ls='--', lw=0.8)
			ax.set_ylabel(f'{LABELS.get(name, name)}\nSHAP (nA/m$^2$)', color='#b2182b')
			value_axis = ax.twinx()
			value_axis.plot(minutes, explanation.unscaled_window[:, parameter_columns[index]], color='grey', lw=1.2, drawstyle='steps-mid')
			value_axis.set_ylabel(f'{LABELS.get(name, name)} value', color='grey')
		axes[0, column].set_title(explanation.label, fontsize=14, fontweight='bold')
		axes[-1, column].set_xlabel('Minutes before the predicted time')
	figure.suptitle(f"SHAP through the window (red) and the parameter's value (grey), {explanations[0].time:%Y-%m-%d %H:%M} UT", fontsize=14)
	figure.tight_layout()
	return figure


def region_shap_figure(region_explanations, columns_per_row: int = 4):
	'''
	One polar panel per input parameter: its net SHAP in each of the 12 regions (each panel with its own colour scale).

	Args:
		region_explanations (list of shap_explain.Explanation): from ShapExplainer.explain_regions
		columns_per_row (int): panels per row (default 4)

	Returns:
		matplotlib.figure.Figure
	'''
	from shap_explain import LABELS

	parameter_columns = region_explanations[0].parameter_columns()
	number_of_rows = int(np.ceil(len(parameter_columns) / columns_per_row))
	figure, axes = plt.subplots(number_of_rows, columns_per_row, figsize=(3.4 * columns_per_row, 3.4 * number_of_rows),
								subplot_kw={'projection': 'polar'}, squeeze=False)
	for ax, input_column in zip(axes.ravel(), parameter_columns):
		net_map = np.full((50, 24), np.nan)
		for explanation in region_explanations:
			net_map[np.ix_(explanation.rows, explanation.columns)] = 1e3 * explanation.net[input_column]			# nA/m^2
		colour_limit = np.nanmax(np.abs(net_map)) or 1.0
		name = region_explanations[0].input_names[input_column]
		mesh = polar_panel(ax, net_map, 'bwr', -colour_limit, colour_limit, LABELS.get(name, name))
		figure.colorbar(mesh, ax=ax, fraction=0.045, pad=0.08).ax.tick_params(labelsize=7)
	for ax in axes.ravel()[len(parameter_columns):]:
		ax.set_visible(False)
	figure.suptitle(f'Net SHAP (nA/m$^2$) by region and input parameter, {region_explanations[0].time:%Y-%m-%d %H:%M} UT', fontsize=13)
	figure.tight_layout()
	return figure


def shap_time_series_figure(explanations_by_area: dict, number_of_parameters: int = 5):
	'''
	SHAP through a time range, one row per area: the net effect of the input parameters with the largest effects over the
	range (lines), and prediction - climatology (dashed), which the effects of all inputs add up to approximately.

	Args:
		explanations_by_area (dict): {area label: list of shap_explain.Explanation in time order} (ShapExplainer.explain_times)
		number_of_parameters (int): parameters drawn in each row, the largest by their summed |net effect| (default 5)

	Returns:
		matplotlib.figure.Figure
	'''
	from shap_explain import LABELS

	labels = list(explanations_by_area)
	figure, axes = plt.subplots(len(labels), 1, figsize=(12, 3.4 * len(labels) + 0.8), sharex=True, squeeze=False)
	for ax, label in zip(axes[:, 0], labels):
		explanations = explanations_by_area[label]
		times = [explanation.time for explanation in explanations]
		parameter_columns = explanations[0].parameter_columns()
		net_effects = 1e3 * np.array([explanation.net[parameter_columns] for explanation in explanations])			# (time, parameter), nA/m^2
		largest = np.argsort(-np.abs(net_effects).sum(0))[:number_of_parameters]
		for colour_index, index in enumerate(largest):
			name = explanations[0].input_names[parameter_columns[index]]
			ax.plot(times, net_effects[:, index], lw=1.8, marker='o', ms=3, color=plt.cm.tab10(colour_index), label=LABELS.get(name, name))
		departure = 1e3 * np.array([explanation.prediction - explanation.climatology for explanation in explanations])
		ax.plot(times, departure, color='k', ls='--', lw=1.4, label='prediction - climatology')
		ax.axhline(0, color='grey', lw=0.7)
		ax.set_ylabel('Net SHAP (nA/m$^2$)')
		ax.set_title(label, fontsize=13, fontweight='bold', loc='left')
		ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=9, frameon=False)			# beside the panel, clear of the lines
		for side in ('top', 'right'):
			ax.spines[side].set_visible(False)
	axes[-1, 0].set_xlabel('UT')
	figure.suptitle('What drives the predictions through the period: net SHAP of the largest input parameters\n'
					'(mean |j| over each area, against the training climatology; positive raises |j|)', fontsize=13)
	figure.tight_layout()
	return figure


MODEL_COLOURS = {'sci': '#2f7c4f', 'op': '#a6611a'}											# each model's colour in every figure


def model_comparison_figure(predictions_by_model: dict):
	'''
	Two or more models over the same period, side by side: each model's ensemble mean at the last predicted time (one shared
	colour scale), and the integrated |j| of every model through the period (the mean of the members' totals, with their
	5-95 % range).

	Args:
		predictions_by_model (dict): {model name: realtime_inputs.LivePrediction}, all for the same times

	Returns:
		matplotlib.figure.Figure
	'''
	model_names = list(predictions_by_model)
	last_maps = [predictions_by_model[name].result.mean[-1] for name in model_names]
	mean_limit = max(nice_limit(last_map) for last_map in last_maps)								# one scale, so the maps compare directly
	figure = plt.figure(figsize=(6 * len(model_names) + 1, 10))
	layout = figure.add_gridspec(2, len(model_names), height_ratios=[1.25, 1], hspace=0.3, wspace=0.25)

	for column, (name, last_map) in enumerate(zip(model_names, last_maps)):
		ax = figure.add_subplot(layout[0, column], projection='polar')
		mesh = polar_panel(ax, last_map, 'bwr', -mean_limit, mean_limit, f'ACORN {name.capitalize()}: ensemble mean')
		figure.colorbar(mesh, ax=ax, shrink=0.7, pad=0.1, label='current density (µA/m²), + upward', extend='both')

	ax = figure.add_subplot(layout[1, :])
	for name in model_names:
		prediction = predictions_by_model[name]
		colour = MODEL_COLOURS.get(name, 'k')
		low, high = np.percentile(prediction.integrated_current, [5, 95], axis=1)
		ax.fill_between(prediction.result.times, low, high, color=colour, alpha=0.2, lw=0)
		ax.plot(prediction.result.times, prediction.integrated_current.mean(1), color=colour, lw=2,
				label=f'ACORN {name.capitalize()} (mean of members; band: 5-95 %)')
	ax.set_ylabel('Integrated |j| (MA)')
	ax.set_xlabel('UT')
	ax.legend(loc='upper left', frameon=False)
	for side in ('top', 'right'):
		ax.spines[side].set_visible(False)

	last_time = predictions_by_model[model_names[0]].result.times[-1]
	figure.suptitle(f"ACORN {' and '.join(name.capitalize() for name in model_names)} v2, {last_time:%Y-%m-%d %H:%M} UT",
					fontsize=15, fontweight='bold', y=0.97)
	return figure
