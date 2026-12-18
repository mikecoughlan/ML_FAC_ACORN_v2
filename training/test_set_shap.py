"""
test_set_shap.py
================

SHAP attributions over the test set, and the SHAP background the package uses for on-demand
explanations (shap_explain.py).

	python training/test_set_shap.py --model sci                                   # every 5th test map, all 13 areas
	python training/test_set_shap.py --model sci --start 2023-05-05 --end 2023-05-09 --stride 1    # one storm, every map
	python training/test_set_shap.py --model op --areas 0 6 7 --signed             # some areas, signed means
	python training/test_set_shap.py --model sci --background-file                 # write models/sci/shap_background.npz

This is a GPU job for the whole test set: each explained map costs `nsamples` forward and backward passes of the pooled
ensemble per area. For one time or a short range, shap_explain.py does the same on demand.

What is explained
-----------------
The trained models of one model type (seeds 4, 8, 26) pooled into one ensemble with fixed member noise (members_per_seed
members each, default 4), so the ensemble is one smooth function of the inputs. Two quantities per area: the mean |j| over
the area of the ensemble mean, and of the ensemble spread (member std with the (M+1)/M factor). |j| is taken before averaging,
so the oppositely signed Region 1 and Region 2 currents do not cancel (--signed averages the signed values).

Areas: the whole grid ('Overall') and the 12 regions of shap_explain.REGIONS (three latitude rings x four MLT sectors).

Background: `--background` (1000) training windows drawn at random (seed config.json training.random_seed), the same for
every area, so the attributions are departures from the training climatology.

The package background (--background-file): 200 windows of the whole training-period record, spread evenly over the
deciles of |Vx| x |Bz| at the window's last minute (every 10th minute where every input parameter is present), so storms
are represented in a small background.

Outputs (<training.output_folder>/<model>/shap/, or shap_signed/; read by training/shap_figures.py)
-------
	times.npy            (n,) datetime64[m] the explained test maps
	inputs_now.npy       (n, n_parameters) each input parameter's value at t (NaN where missing)
	ampere_region.npy    (n, 13) AMPERE mean |j| (or signed mean) over each area
	run_info.json        settings, channel names, minutes before t of each step, the areas
	<area tag>/          one folder per area, e.g. mlat70-79_mlt21-02/
		shap.npy         (n, 2, 120, n_channels) float16 SHAP values (0 mean, 1 spread; then step, input channel)
		prediction.npy   (n, 2) the explained values
		base_value.npy   (2,) their mean over the background (prediction - base_value = the sum of the SHAP values)
		done.npy         finished batches; an interrupted run continues from here
		meta.json        the area's bounds and cells
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))
sys.path.insert(0, str(REPOSITORY / 'training'))
from data_prep import DEFAULT_CONFIG_PATH as DEFAULT_CONFIG, Scaler, TrainingData  # noqa: E402
from shap_explain import REGIONS, mlat_rows, mlt_columns  # noqa: E402
from model_classes import NoisyTEMD, member_noise, member_noise_seed, run_members  # noqa: E402
from train import choose_device, run_folder  # noqa: E402

OUTPUT_NAMES = ['mean', 'spread']
AREAS = [{'label': 'Overall', 'mlat_range': (40.0, 90.0), 'mlt_range': (0, 23)}] + REGIONS


def area_tag(area: dict) -> str:
	'''A file-safe name of an area, e.g. 'mlat70-79_mlt21-02'.'''
	(low, high), (start, end) = area['mlat_range'], area['mlt_range']
	return f'mlat{int(low)}-{int(high)}_mlt{int(start):02d}-{int(end):02d}'


class AreaMeanAndSpread(torch.nn.Module):
	'''
	The pooled ensemble reduced to two numbers per input window: the mean |j| (or signed mean) over an area of the ensemble
	mean and of the ensemble spread. Calls without gradients are run `chunk` windows at a time.

	Args:
		models (list of NoisyTEMD): the trained models
		noise (list of tuple): each model's fixed member noise (z, eps)
		rows, columns (list of int): the area's cells
		absolute (bool): |j| before averaging (default True)
		chunk (int): windows per pass without gradients (default 16)
	'''

	def __init__(self, models, noise, rows, columns, absolute: bool = True, chunk: int = 16):
		super().__init__()
		self.models = torch.nn.ModuleList(models)
		self.noise = list(noise)
		self.absolute, self.chunk = absolute, chunk
		self.register_buffer('rows', torch.as_tensor(list(rows), dtype=torch.long))
		self.register_buffer('columns', torch.as_tensor(list(columns), dtype=torch.long))

	def forward(self, windows: torch.Tensor) -> torch.Tensor:
		'''(N, 1, T, F) or (N, T, F) -> (N, 2): area mean of the ensemble mean and of the ensemble spread.'''
		if not torch.is_grad_enabled() and len(windows) > self.chunk:
			return torch.cat([self.forward(windows[start:start + self.chunk]) for start in range(0, len(windows), self.chunk)])
		windows = windows[:, 0] if windows.dim() == 4 else windows
		members = torch.cat([run_members(model, windows, z, eps) for model, (z, eps) in zip(self.models, self.noise)], 1)
		number_of_members = members.shape[1]
		maps = torch.stack([members.mean(1), torch.sqrt(members.var(1) * (number_of_members + 1) / number_of_members + 1e-12)], 1)
		area_values = maps[:, :, self.rows][:, :, :, self.columns]
		return (area_values.abs() if self.absolute else area_values).mean(dim=(-2, -1))


def load_models(model_folder, seeds, members_per_seed: int, member_seed: int = 0) -> tuple:
	'''
	The trained models of one model type (seed<seed>.pt in the package format) and their fixed member noise.

	Returns:
		tuple: (list of NoisyTEMD in eval mode, list of (z, eps), list of checkpoint paths)
	'''
	models, noise, paths = [], [], []
	for seed in seeds:
		path = Path(model_folder) / f'seed{seed}.pt'
		checkpoint = torch.load(path, map_location='cpu', weights_only=True)
		model = NoisyTEMD(**checkpoint['model_config'])
		model.load_state_dict(checkpoint['state_dict'])
		models.append(model.eval())
		noise.append(member_noise(model, members_per_seed, member_noise_seed(checkpoint['training_seed'], member_seed)))
		paths.append(str(path))
	return models, noise, paths


def explain_area(area_model: AreaMeanAndSpread, background: np.ndarray, training_data: TrainingData, test_indices: np.ndarray, output_folder: Path,
				 batch_size: int, number_of_samples: int, explainer_batch: int, device: torch.device) -> None:
	'''
	The SHAP values of one area for every explained test map, written batch by batch so an interrupted run continues.

	Args:
		area_model (AreaMeanAndSpread): the quantity explained
		background (np.ndarray): (M, T, F) scaled background windows
		training_data (TrainingData): the test windows
		test_indices (np.ndarray): the test samples to explain
		output_folder (Path): the area's folder
		batch_size (int): test maps explained (and saved) at a time
		number_of_samples (int): GradientExplainer samples per map
		explainer_batch (int): windows per forward and backward pass inside the explainer (sets the GPU memory)
		device (torch.device)
	'''
	import shap

	output_folder.mkdir(parents=True, exist_ok=True)
	number_of_maps = len(test_indices)
	number_of_steps, number_of_channels = background.shape[1:]
	number_of_batches = (number_of_maps + batch_size - 1) // batch_size
	shap_path, done_path, prediction_path = output_folder / 'shap.npy', output_folder / 'done.npy', output_folder / 'prediction.npy'

	continuing = shap_path.exists() and done_path.exists()
	if continuing:
		shap_values = np.load(shap_path, mmap_mode='r+')
		done = np.load(done_path)
		if shap_values.shape != (number_of_maps, 2, number_of_steps, number_of_channels) or len(done) != number_of_batches:
			print(f'  {shap_path} does not match these settings; starting this area again.')
			continuing = False
	if not continuing:
		shap_values = np.lib.format.open_memmap(shap_path, mode='w+', dtype=np.float16, shape=(number_of_maps, 2, number_of_steps, number_of_channels))
		done = np.zeros(number_of_batches, dtype=bool)
	if done.all():
		print(f'  already finished: {output_folder}')
		return

	background_tensor = torch.tensor(background, dtype=torch.float32, device=device).unsqueeze(1)
	with torch.no_grad():
		explainer = shap.GradientExplainer(area_model, background_tensor, batch_size=explainer_batch)
		base_value = area_model(background_tensor).mean(0).cpu().numpy()
	np.save(output_folder / 'base_value.npy', base_value.astype(np.float32))
	prediction = np.load(prediction_path) if continuing and prediction_path.exists() else np.full((number_of_maps, 2), np.nan, dtype=np.float32)

	print(f'  {number_of_maps:,} maps in {number_of_batches:,} batches ({int(done.sum()):,} already done)', flush=True)
	for batch_number in range(number_of_batches):
		if done[batch_number]:
			continue
		start, stop = batch_number * batch_size, min((batch_number + 1) * batch_size, number_of_maps)
		inputs, _ = training_data.batch('test', test_indices[start:stop])
		windows = torch.tensor(inputs, dtype=torch.float32, device=device).unsqueeze(1)
		values = explainer.shap_values(windows, nsamples=number_of_samples)
		values = np.stack(values, axis=-1) if isinstance(values, list) else np.asarray(values)		# older shap: one array per output
		shap_values[start:stop] = values.reshape(stop - start, number_of_steps, number_of_channels, 2).transpose(0, 3, 1, 2).astype(np.float16)
		with torch.no_grad():
			prediction[start:stop] = area_model(windows).cpu().numpy()
		done[batch_number] = True
		shap_values.flush()
		np.save(done_path, done)
		np.save(prediction_path, prediction)
		if batch_number % 20 == 0:
			print(f'  batch {batch_number + 1:,} / {number_of_batches:,}', flush=True)
	print(f'  saved {output_folder}')



def climatology_background(training_data: TrainingData, number_of_windows: int = 200, seed: int = 0) -> tuple:
	'''
	The package's SHAP background: windows of the whole training-period record, spread evenly over the deciles of |Vx| x |Bz|
	at the window's last minute (every 10th minute where every input parameter is present).

	Returns:
		tuple: (scaled windows (number_of_windows, T, F) float32, their end times)
	'''
	values = training_data.parameter_values
	parameters = training_data.preparer.input_params
	ends = np.arange(training_data.preparer.time_history - 1, len(values), 10)
	ends = ends[~np.isnan(values[ends]).any(axis=1)]
	generator = np.random.default_rng(seed)
	driving = np.abs(values[ends, parameters.index('Vx')]) * np.abs(values[ends, parameters.index('BZ_GSM')])
	deciles = np.quantile(driving, np.linspace(0, 1, 11))
	chosen = []
	for low, high in zip(deciles[:-1], deciles[1:]):
		in_decile = (driving >= low) & (driving <= high)
		if in_decile.any():
			chosen.append(generator.choice(ends[in_decile], size=min(max(1, number_of_windows // 10), int(in_decile.sum())), replace=False))
	chosen = np.concatenate(chosen)[:number_of_windows]
	windows = training_data.preparer.scale_windows(training_data.preparer.build_windows(values, chosen)).astype(np.float32)
	return windows, training_data.grid_start + pd.to_timedelta(chosen, unit='min')


def main():
	parser = argparse.ArgumentParser(description='SHAP over the test set, or the package SHAP background (see the module docstring).')
	parser.add_argument('--model', required=True, help="a model in config.json 'models', e.g. sci or op")
	parser.add_argument('--models-from', choices=['runs', 'package'], default='runs',
						help="the trained models (and scaler) of training_data/runs/<model>/ or the package's models/<model>/ (default runs)")
	parser.add_argument('--seeds', type=int, nargs='+', default=None, help='default: config.json training.seeds')
	parser.add_argument('--members', type=int, default=4, help='members per seed (default 4)')
	parser.add_argument('--stride', type=int, default=5, help='explain every n-th test map (maps are 2 minutes apart; default 5)')
	parser.add_argument('--start', default=None, help='only test maps at or after this time')
	parser.add_argument('--end', default=None, help='only test maps at or before this time')
	parser.add_argument('--background', type=int, default=1000, help='random training windows in the background (default 1000)')
	parser.add_argument('--nsamples', type=int, default=200, help='GradientExplainer samples per map (default 200)')
	parser.add_argument('--batch', type=int, default=32, help='test maps explained and saved at a time (default 32)')
	parser.add_argument('--explainer-batch', type=int, default=16, help='windows per pass inside the explainer: lower it if the GPU runs out of memory')
	parser.add_argument('--areas', type=int, nargs='+', default=None, help='area numbers (0 Overall, 1-12 the regions); default all')
	parser.add_argument('--signed', action='store_true', help='explain the signed area mean instead of the mean |j|')
	parser.add_argument('--background-file', action='store_true', help="write the package's shap_background.npz instead")
	parser.add_argument('--device', default=None)
	parser.add_argument('--config', default=str(DEFAULT_CONFIG))
	arguments = parser.parse_args()

	config = json.loads(Path(arguments.config).read_text())
	settings = config['training']
	seeds = arguments.seeds or settings['seeds']
	model_folder = run_folder(config, arguments.model, arguments.config) if arguments.models_from == 'runs' else Path(arguments.config).parent / config['models'][arguments.model]['folder']
	training_data = TrainingData(arguments.model, arguments.config)
	training_data.use_scaler(Scaler.load(model_folder / 'scaler.json'))

	if arguments.background_file:
		windows, end_times = climatology_background(training_data)
		output_path = model_folder / 'shap_background.npz'
		np.savez_compressed(output_path, network_inputs=windows, end_times=end_times.astype(str).to_numpy(),
							description=np.array(f'{len(windows)} training-period windows spread over the deciles of |Vx| x |Bz|'))
		print(f'saved {output_path} {windows.shape}')
		return

	device = choose_device(arguments.device)
	output_root = model_folder / ('shap_signed' if arguments.signed else 'shap')
	output_root.mkdir(parents=True, exist_ok=True)

	# The background (random training windows) and the explained test maps (every stride-th, optionally within a time span)
	generator = np.random.default_rng(settings['random_seed'])
	number_of_training = training_data.number_of_samples('train')
	background_indices = np.sort(generator.choice(number_of_training, min(arguments.background, number_of_training), replace=False))
	background = training_data.batch('train', background_indices)[0]
	test_times = training_data.samples['test']['times']
	keep = np.ones(len(test_times), dtype=bool)
	if arguments.start:
		keep &= test_times >= pd.Timestamp(arguments.start)
	if arguments.end:
		keep &= test_times <= pd.Timestamp(arguments.end)
	test_indices = np.flatnonzero(keep)[::arguments.stride]
	print(f'Background {background.shape}; explaining {len(test_indices):,} test maps (every {arguments.stride}) -> {output_root}')

	# Each input parameter's value at t, and AMPERE over each area
	window_end_rows = training_data.samples['test']['window_end_rows'][test_indices]
	np.save(output_root / 'times.npy', test_times[test_indices].to_numpy().astype('datetime64[m]'))
	np.save(output_root / 'inputs_now.npy', training_data.parameter_values[window_end_rows].astype(np.float32))
	ampere = training_data.archive.maps(training_data.samples['test']['positions'][test_indices])
	ampere_area = np.zeros((len(test_indices), len(AREAS)), dtype=np.float32)
	for area_number, area in enumerate(AREAS):
		cells = ampere[:, mlat_rows(area['mlat_range'])][:, :, mlt_columns(area['mlt_range'])]
		ampere_area[:, area_number] = (cells if arguments.signed else np.abs(cells)).mean((1, 2))
	np.save(output_root / 'ampere_region.npy', ampere_area)

	models, noise, paths = load_models(model_folder, seeds, arguments.members)
	preparer = training_data.preparer
	run_info = {'model': arguments.model, 'seeds': seeds, 'checkpoints': paths, 'members_per_seed': arguments.members, 'stride': arguments.stride,
				'start': arguments.start, 'end': arguments.end, 'background': len(background), 'nsamples': arguments.nsamples,
				'absolute': not arguments.signed, 'channel_names': OUTPUT_NAMES, 'feature_names': preparer.channel_names,
				'minutes_before_t': np.round(preparer.time_before_t_channel * preparer.time_history).astype(int).tolist(),
				'regions': [{'label': area['label'], 'mlat_low': area['mlat_range'][0], 'mlat_high': area['mlat_range'][1],
							 'mlt_start': area['mlt_range'][0], 'mlt_end': area['mlt_range'][1], 'tag': area_tag(area)} for area in AREAS]}
	(output_root / 'run_info.json').write_text(json.dumps(run_info, indent=1, default=str))

	for area_number in (arguments.areas if arguments.areas is not None else range(len(AREAS))):
		area = AREAS[area_number]
		rows, columns = mlat_rows(area['mlat_range']), mlt_columns(area['mlt_range'])
		area_folder = output_root / area_tag(area)
		print(f"\nArea {area_number}: {area['label']} ({area_tag(area)})")
		area_folder.mkdir(parents=True, exist_ok=True)
		(area_folder / 'meta.json').write_text(json.dumps({'label': area['label'], 'mlat_range': area['mlat_range'], 'mlt_range': area['mlt_range'],
															'mlat_indices': rows, 'mlt_indices': columns, 'absolute': not arguments.signed}, indent=1))
		area_model = AreaMeanAndSpread(models, noise, rows, columns, not arguments.signed, arguments.explainer_batch).to(device).eval()
		explain_area(area_model, background, training_data, test_indices, area_folder, arguments.batch, arguments.nsamples, arguments.explainer_batch, device)
	print('\nAll areas finished.')


if __name__ == '__main__':
	main()
