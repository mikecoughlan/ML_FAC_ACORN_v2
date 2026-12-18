"""
shap_explain.py
===============

SHAP explanations of ACORN predictions: how much each input parameter, at each step of its 6-hour window, raised or
lowered the predicted mean |j| over an area of the map. Needs the shap package (pip install shap).

	from ensemble_prediction import ACORNEnsemble
	from shap_explain import ShapExplainer

	acorn = ACORNEnsemble('op')
	explainer = ShapExplainer(acorn)
	parameter_data = acorn.input_preparer.load_parameters('2023-05-05 22:00', '2023-05-06 06:00')
	explanation = explainer.explain(parameter_data, '2023-05-06 05:00', area='R1 Dusk')
	explanation.net                     # (n_inputs,) the net effect of each input, uA/m^2
	explanation.shap_values             # (120, n_inputs) the effect of each input at each window step

What is explained
-----------------
The quantity explained is the mean |j| over the cells of an area, of the ensemble mean (the mean of the 24 members with their
fixed noise). |j| is taken before averaging, so the oppositely signed Region 1 and Region 2 currents do not cancel.

SHAP compares the prediction with a background: 200 input windows from the training record, spread evenly over the deciles
of |Vx| x |Bz| (models/<model>/shap_background.npz), so the values read as "what makes this moment different from the
conditions the model learned on". The SHAP values over all inputs and steps add up approximately to
prediction - climatology, the mean prediction over the background (within about 5 % with the default 200 samples; e.g.
0.154 against 0.149 uA/m^2 for 'R1 Dusk' at 2023-05-06 05:00).

The method is shap.GradientExplainer (expected gradients), seeded so the same call gives the same values. One area takes
one to two minutes on a laptop CPU; a smaller background (ShapExplainer(acorn, background=...)) or fewer samples is faster.

Areas
-----
	'overall'                  the whole grid
	'R0 Dayside' ... 'R2 Dawn' 12 regions: three latitude rings (R0 80-90, R1 70-79, R2 50-69 deg MLAT) x four MLT sectors
	                           (Dayside 09-14, Dusk 15-20, Nightside 21-02, Dawn 03-08 h)
	a custom area              explain(..., mlat_range=(60, 75), mlt_range=(21, 3), label='Night oval'); the MLT range
	                           may wrap through midnight
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from model_classes import run_members

NUMBER_OF_MLAT_ROWS, NUMBER_OF_MLT_COLUMNS = 50, 24
HIGHEST_MLAT, LOWEST_MLAT = 90.0, 40.0								# grid edges: row 0 covers 89-90 deg, row 49 covers 40-41 deg
BOOKKEEPING_CHANNELS = ['missing mask', 'time before t']			# the two channels added to the input parameters
SLOW_PARAMETERS = ['sin_month', 'cos_month', 'sin_day_of_year', 'cos_day_of_year', 'F107']				# constant through a window
LABELS = {'Vx': '$V_x$', 'BX_GSE': '$B_x$', 'BY_GSM': '$B_y$', 'BZ_GSM': '$B_z$', 'proton_density': r'$\rho_{sw}$',
		  'sin_month': 'sin(month)', 'cos_month': 'cos(month)', 'sin_day_of_year': 'sin(day of year)', 'cos_day_of_year': 'cos(day of year)',
		  'F107': 'F10.7', 'SML': 'SML', 'SMU': 'SMU', 'SYM_H': 'SYM-H', 'ASY_H': 'ASY-H', 'PCN': 'PCN', 'PCS': 'PCS'}

# The 12 regions: three latitude rings x four MLT sectors
REGIONS = [{'label': f'{ring} {sector}', 'mlat_range': mlat_range, 'mlt_range': mlt_range}
		   for ring, mlat_range in (('R0', (80.0, 90.0)), ('R1', (70.0, 79.0)), ('R2', (50.0, 69.0)))
		   for sector, mlt_range in (('Dayside', (9, 14)), ('Dusk', (15, 20)), ('Nightside', (21, 2)), ('Dawn', (3, 8)))]


# =====================================================================================================================
# Areas of the grid
# =====================================================================================================================

def mlat_rows(mlat_range: tuple) -> list:
	'''
	The grid rows covering a magnetic-latitude band.

	Args:
		mlat_range (tuple of float): (equatorward edge, poleward edge), degrees

	Returns:
		list of int: the rows (row 0 is the pole)
	'''
	low_mlat, high_mlat = mlat_range
	degrees_per_row = (HIGHEST_MLAT - LOWEST_MLAT) / NUMBER_OF_MLAT_ROWS
	first_row = max(int((HIGHEST_MLAT - high_mlat) / degrees_per_row), 0)
	last_row = min(int((HIGHEST_MLAT - low_mlat) / degrees_per_row), NUMBER_OF_MLAT_ROWS - 1)
	return list(range(first_row, last_row + 1))


def mlt_columns(mlt_range: tuple) -> list:
	'''
	The grid columns from one MLT hour to another, wrapping through midnight if the first is larger.

	Args:
		mlt_range (tuple of int): (first hour, last hour), both included

	Returns:
		list of int: the columns
	'''
	first_column, last_column = int(mlt_range[0]) % NUMBER_OF_MLT_COLUMNS, int(mlt_range[1]) % NUMBER_OF_MLT_COLUMNS
	if first_column > last_column:
		return list(range(first_column, NUMBER_OF_MLT_COLUMNS)) + list(range(0, last_column + 1))
	return list(range(first_column, last_column + 1))


def area_cells(area: str = 'overall', mlat_range: Optional[tuple] = None, mlt_range: Optional[tuple] = None,
			   label: Optional[str] = None) -> tuple:
	'''
	The grid cells of an area.

	Args:
		area (str): 'overall', a region label such as 'R1 Dusk', or 'custom' (default 'overall')
		mlat_range, mlt_range (tuple, optional): the band and sector of a custom area (giving both makes the area custom)
		label (str, optional): a name for a custom area (default from its ranges)

	Returns:
		tuple: (rows, columns, label)
	'''
	if mlat_range is not None and mlt_range is not None:
		rows = mlat_rows(mlat_range)
		if not rows:
			raise ValueError(f'mlat_range {mlat_range} selects no rows (the grid covers {LOWEST_MLAT:g}-{HIGHEST_MLAT:g} deg).')
		default_label = f'MLAT {mlat_range[0]:g}-{mlat_range[1]:g}, MLT {mlt_range[0]:g}-{mlt_range[1]:g}'
		return rows, mlt_columns(mlt_range), label or default_label
	if area == 'overall':
		return list(range(NUMBER_OF_MLAT_ROWS)), list(range(NUMBER_OF_MLT_COLUMNS)), label or 'Overall'
	matching_regions = [region for region in REGIONS if region['label'].lower() == str(area).lower()]
	if not matching_regions:
		raise ValueError(f"Unknown area {area!r}. Use 'overall', mlat_range + mlt_range, or one of: " + ', '.join(r['label'] for r in REGIONS))
	region = matching_regions[0]
	return mlat_rows(region['mlat_range']), mlt_columns(region['mlt_range']), label or region['label']


# =====================================================================================================================
# The quantity explained
# =====================================================================================================================

class AreaMeanCurrent(nn.Module):
	'''
	The ensemble's mean |j| over an area, as one number per input window: the function SHAP explains.

	Args:
		models (list of NoisyTEMD): the trained models of the ensemble
		noise (list of tuple): each model's fixed member noise (z, eps)
		rows, columns (list of int): the cells of the area
	'''

	def __init__(self, models: Sequence[nn.Module], noise: Sequence[tuple], rows: Sequence[int], columns: Sequence[int]):
		super().__init__()
		self.models = nn.ModuleList(models)
		self.noise = list(noise)
		self.register_buffer('rows', torch.as_tensor(list(rows), dtype=torch.long))
		self.register_buffer('columns', torch.as_tensor(list(columns), dtype=torch.long))

	def forward(self, windows: torch.Tensor) -> torch.Tensor:
		'''
		Args:
			windows (torch.Tensor): (N, 1, T, F) or (N, T, F) network inputs

		Returns:
			torch.Tensor: (N, 1) the mean |j| over the area of the ensemble mean, uA/m^2
		'''
		windows = windows[:, 0] if windows.dim() == 4 else windows
		members = torch.cat([run_members(model, windows, z, eps) for model, (z, eps) in zip(self.models, self.noise)], 1)
		ensemble_mean = members.mean(1)																	# (N, 50, 24)
		area_values = ensemble_mean[:, self.rows][:, :, self.columns]
		return area_values.abs().mean(dim=(1, 2)).unsqueeze(-1)


# =====================================================================================================================
# The explanation
# =====================================================================================================================

@dataclass
class Explanation:
	'''
	The SHAP explanation of one prediction over one area.

	Args:
		label (str): the area's name
		time (pd.Timestamp): the predicted time
		input_names (list of str): the input channels: the input parameters, then the two bookkeeping channels
		shap_values (np.ndarray): (n_steps, n_inputs) the effect of each input at each window step, uA/m^2
		net (np.ndarray): (n_inputs,) the sum over the window: each input's net effect
		total (np.ndarray): (n_inputs,) the sum of |SHAP| over the window: how much each input mattered either way
		minutes_before_t (np.ndarray): (n_steps,) minutes before t at the centre of each step
		unscaled_window (np.ndarray): (n_steps, n_parameters) the input parameters' own values through the window
		prediction (float): the mean |j| over the area at this time, uA/m^2
		climatology (float): the mean of the same quantity over the background, uA/m^2
		rows, columns (list of int): the area's cells
	'''
	label: str
	time: pd.Timestamp
	input_names: list
	shap_values: np.ndarray
	net: np.ndarray
	total: np.ndarray
	minutes_before_t: np.ndarray
	unscaled_window: np.ndarray
	prediction: float
	climatology: float
	rows: list
	columns: list

	def share(self) -> np.ndarray:
		'''(n_inputs,) each input's share of the summed |SHAP|, %.'''
		return 100 * self.total / max(self.total.sum(), 1e-30)

	def consistency(self) -> np.ndarray:
		'''(n_inputs,) net / summed |SHAP|: +-1 if the input pushed one way through the whole window, 0 if it cancelled itself.'''
		return np.divide(self.net, self.total, out=np.zeros_like(self.net), where=self.total > 0)

	def peak_minutes_before_t(self) -> np.ndarray:
		'''(n_inputs,) the minutes before t of the step where each input's |SHAP| was largest.'''
		return self.minutes_before_t[np.abs(self.shap_values).argmax(0)]

	def parameter_columns(self, leave_out: Sequence[str] = ()) -> list:
		'''
		The positions of the input parameters among the inputs, without the bookkeeping channels and any names in leave_out.

		Args:
			leave_out (list of str): input parameters to leave out as well (e.g. SLOW_PARAMETERS)

		Returns:
			list of int
		'''
		return [position for position, name in enumerate(self.input_names) if name not in BOOKKEEPING_CHANNELS and name not in leave_out]


class ShapExplainer:
	'''
	Explains the predictions of one ACORN ensemble with SHAP.

	Args:
		acorn (ACORNEnsemble): the ensemble
		background (np.ndarray, optional): (M, n_steps, n_inputs) scaled background windows (default: the model's
			models/<model>/shap_background.npz)
		number_of_samples (int): samples per explanation of the gradient method (default 200)
		random_seed (int): seed of the gradient method's sampling, so the same call gives the same values (default 0)
	'''

	def __init__(self, acorn, background: Optional[np.ndarray] = None, number_of_samples: int = 200, random_seed: int = 0):
		self.acorn = acorn
		if background is None:
			background = np.load(acorn.model_folder / 'shap_background.npz')['network_inputs']
		self.background = np.asarray(background, np.float32)
		self.number_of_samples = number_of_samples
		self.random_seed = random_seed
		self.input_names = list(acorn.input_preparer.channel_names)
		self.minutes_before_t = np.round(acorn.input_preparer.time_before_t_channel * acorn.input_preparer.time_history).astype(int)

	def explain_inputs(self, network_inputs: np.ndarray, unscaled_window: np.ndarray, time, area: str = 'overall',
					   mlat_range: Optional[tuple] = None, mlt_range: Optional[tuple] = None, label: Optional[str] = None) -> Explanation:
		'''
		Explains one prediction from its network inputs.

		Args:
			network_inputs (np.ndarray): (n_steps, n_inputs) the scaled window (from InputPreparer.scale_windows)
			unscaled_window (np.ndarray): (n_steps, n_parameters) the same window before scaling (from build_windows)
			time: the predicted time
			area, mlat_range, mlt_range, label: the area (see area_cells)

		Returns:
			Explanation
		'''
		import shap

		rows, columns, area_label = area_cells(area, mlat_range, mlt_range, label)
		area_mean = AreaMeanCurrent(self.acorn.models, self.acorn.noise, rows, columns).to(self.acorn.device).eval()
		background_tensor = torch.tensor(self.background, device=self.acorn.device).unsqueeze(1)		# (M, 1, T, F)
		window_tensor = torch.tensor(np.asarray(network_inputs, np.float32)[None], device=self.acorn.device).unsqueeze(1)

		explainer = shap.GradientExplainer(area_mean, background_tensor)
		raw_values = explainer.shap_values(window_tensor, nsamples=self.number_of_samples, rseed=self.random_seed)
		shap_values = np.squeeze(np.asarray(raw_values[0] if isinstance(raw_values, list) else raw_values))
		shap_values = shap_values.reshape(network_inputs.shape)

		with torch.no_grad():
			prediction = float(area_mean(window_tensor).cpu().numpy().ravel()[0])
			climatology = float(area_mean(background_tensor).cpu().numpy().mean())

		return Explanation(label=area_label, time=pd.Timestamp(time), input_names=self.input_names, shap_values=shap_values,
						   net=shap_values.sum(0), total=np.abs(shap_values).sum(0), minutes_before_t=self.minutes_before_t,
						   unscaled_window=np.asarray(unscaled_window), prediction=prediction, climatology=climatology,
						   rows=rows, columns=columns)

	def explain(self, parameter_data: pd.DataFrame, time, area: str = 'overall', mlat_range: Optional[tuple] = None,
				mlt_range: Optional[tuple] = None, label: Optional[str] = None) -> Explanation:
		'''
		Explains the prediction at one time.

		Args:
			parameter_data (pd.DataFrame): the input parameters on a continuous 1-minute grid with the 6 hours before `time`
				(InputPreparer.load_parameters, or realtime_inputs.LiveData.live_parameters)
			time: the predicted time
			area, mlat_range, mlt_range, label: the area (see area_cells)

		Returns:
			Explanation
		'''
		preparer = self.acorn.input_preparer
		time = pd.Timestamp(time)
		window_end_row = int((time - parameter_data.index[0]) // pd.Timedelta(minutes=1))
		unscaled_windows = preparer.build_windows(parameter_data[self.acorn.input_params].to_numpy(np.float64), [window_end_row])
		network_inputs = preparer.scale_windows(unscaled_windows)
		return self.explain_inputs(network_inputs[0], unscaled_windows[0], time, area, mlat_range, mlt_range, label)

	def explain_areas(self, parameter_data: pd.DataFrame, time, areas: Sequence) -> list:
		'''
		Explains the prediction at one time over several areas.

		Args:
			parameter_data (pd.DataFrame): as explain()
			time: the predicted time
			areas (list): each 'overall', a region label, or a dict {'label': ..., 'mlat': (low, high), 'mlt': (first, last)}

		Returns:
			list of Explanation, in the order of `areas`
		'''
		explanations = []
		for area in areas:
			if isinstance(area, dict):
				explanations.append(self.explain(parameter_data, time, mlat_range=tuple(area['mlat']), mlt_range=tuple(area['mlt']),
												 label=area.get('label')))
			else:
				explanations.append(self.explain(parameter_data, time, area=area))
		return explanations

	def explain_times(self, parameter_data: pd.DataFrame, times, areas: Sequence, progress: bool = True) -> dict:
		'''
		Explains the predictions at several times (a time range) over several areas. Each time and area takes one to two
		minutes on a laptop CPU, so space the times out (e.g. every 30 minutes) for long ranges.

		Args:
			parameter_data (pd.DataFrame): the input parameters on a continuous 1-minute grid with the 6 hours before the first time
			times: the predicted times (anything pandas reads as times)
			areas (list): as explain_areas
			progress (bool): print each time as it is done (default True)

		Returns:
			dict: {area label: list of Explanation, one per time, in time order}
		'''
		times = pd.DatetimeIndex(pd.to_datetime(times)).sort_values()
		explanations_by_area = {}
		for position, time in enumerate(times):
			if progress:
				print(f'SHAP {position + 1}/{len(times)}: {time:%Y-%m-%d %H:%M}', flush=True)
			for explanation in self.explain_areas(parameter_data, time, areas):
				explanations_by_area.setdefault(explanation.label, []).append(explanation)
		return explanations_by_area

	def explain_regions(self, parameter_data: pd.DataFrame, time) -> list:
		'''Explains the prediction at one time over all 12 regions (one to two minutes each on a laptop CPU). Returns a list of Explanation.'''
		return self.explain_areas(parameter_data, time, [region['label'] for region in REGIONS])


def save_explanations(file_path, explanations_by_area: dict):
	'''
	Saves SHAP explanations of one or more times to a compressed numpy file.

	For each area, with <area> its label in lower case with underscores (e.g. r1_dusk): <area>_times (ISO strings),
	<area>_shap_values (time, step, input), <area>_net (time, input), <area>_prediction and <area>_climatology (time,),
	<area>_rows and <area>_columns. Shared: input_names, minutes_before_t, area_labels.

	Args:
		file_path (str or Path): the .npz file
		explanations_by_area (dict): {area label: list of Explanation} (from explain_times), or {label: one Explanation}

	Returns:
		Path: the file written
	'''
	from pathlib import Path
	arrays = {}
	for label, explanations in explanations_by_area.items():
		explanations = explanations if isinstance(explanations, (list, tuple)) else [explanations]
		key = ''.join(character if character.isalnum() else '_' for character in label).strip('_').lower()
		arrays[f'{key}_times'] = np.array([explanation.time.isoformat() for explanation in explanations])
		arrays[f'{key}_shap_values'] = np.stack([explanation.shap_values for explanation in explanations]).astype(np.float32)
		arrays[f'{key}_net'] = np.stack([explanation.net for explanation in explanations]).astype(np.float32)
		arrays[f'{key}_prediction'] = np.array([explanation.prediction for explanation in explanations])
		arrays[f'{key}_climatology'] = np.array([explanation.climatology for explanation in explanations])
		arrays[f'{key}_rows'], arrays[f'{key}_columns'] = np.array(explanations[0].rows), np.array(explanations[0].columns)
		first_explanation = explanations[0]
	arrays.update(input_names=np.array(first_explanation.input_names), minutes_before_t=first_explanation.minutes_before_t,
				  area_labels=np.array(list(explanations_by_area)))
	file_path = Path(file_path)
	np.savez_compressed(file_path, **arrays)
	return file_path
