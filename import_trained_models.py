"""
import_trained_models.py
========================

Converts the original training outputs into the files this package loads. Only needed when building the package from the
training repository; the package already contains the converted files.

	python import_trained_models.py --source /path/to/ML_FAC

reads, for the 'sci' and 'op' models,
	<source>/models/acorn_v2_<model>_temd_sec12_seed<seed>.pt   (seeds 4, 8, 26)  the trained weights
	<source>/models/scalers/scaler_v2_<model>.pkl                                  the fitted input StandardScaler
and writes
	models/<model>/seed<seed>.pt     plain weights + architecture settings (loads with torch.load(weights_only=True))
	models/<model>/scaler.json       the mean and standard deviation of each input parameter over the training set

The converted files contain only tensors, numbers and strings, so they load on any machine without the training code or a
particular scikit-learn version.
"""

import argparse
import json
import pickle
from pathlib import Path

import torch

from data_prep import Scaler
from model_classes import NoisyTEMD

PACKAGE_DIR = Path(__file__).resolve().parent
RUN_NAME = 'temd_sec12'
ARCHITECTURE_KEYS = {'n_features', 'out_channels', 'd_latent', 'enc_channels', 'dilations', 'seed_channels',
					 'dec_channels', 'seed_hw', 'out_hw', 'dropout', 'n_latent', 'n_spatial'}


def convert_model(source_folder: Path, model_name: str, model_settings: dict) -> None:
	'''
	Converts the scaler and the trained weights of one model.

	Args:
		source_folder (Path): the training repository (holding models/ and models/scalers/)
		model_name (str): 'sci' or 'op'
		model_settings (dict): the model's entry in config.json 'models'
	'''
	output_folder = PACKAGE_DIR / model_settings['folder']
	output_folder.mkdir(parents=True, exist_ok=True)

	# The scaler: a scikit-learn StandardScaler in the training repository, plain numbers here
	scaler_path = source_folder / 'models' / 'scalers' / f'scaler_v2_{model_name}.pkl'
	if scaler_path.exists():
		with open(scaler_path, 'rb') as scaler_file:
			standard_scaler = pickle.load(scaler_file)
		if len(standard_scaler.mean_) != len(model_settings['input_params']):
			raise ValueError(f'{scaler_path.name} has {len(standard_scaler.mean_)} inputs, config.json lists {len(model_settings["input_params"])}')
		Scaler(model_settings['input_params'], standard_scaler.mean_, standard_scaler.scale_).save(output_folder / 'scaler.json')
		print(f'{model_name} scaler -> {output_folder / "scaler.json"}')
	else:
		print(f'WARNING: {scaler_path} not found; {model_name} weights converted, but the model cannot run until scaler.json is written.')

	# One checkpoint per training seed
	for training_seed in model_settings['training_seeds']:
		original = torch.load(source_folder / 'models' / f'acorn_v2_{model_name}_{RUN_NAME}_seed{training_seed}.pt',
							  map_location='cpu', weights_only=False)
		training_info = original['training_info']
		if list(training_info['input_params']) != model_settings['input_params']:
			raise ValueError(f'seed {training_seed}: trained on {training_info["input_params"]}, config.json lists {model_settings["input_params"]}')
		if training_info.get('architecture') != 'temd':
			raise ValueError(f'seed {training_seed}: architecture {training_info.get("architecture")!r}, expected temd')
		unknown_settings = set(original['model_config']) - ARCHITECTURE_KEYS
		if unknown_settings:
			raise ValueError(f'seed {training_seed}: unexpected model settings {sorted(unknown_settings)}')
		model_config = {key: (list(value) if isinstance(value, tuple) else value) for key, value in original['model_config'].items()}

		# Check the weights fit this package's network before writing anything
		network = NoisyTEMD(**model_config)
		network.load_state_dict(original['model'])

		torch.save({'state_dict': {name: tensor.clone() for name, tensor in original['model'].items()},
					'model_config': model_config,
					'input_params': list(training_info['input_params']),
					'training_seed': int(training_info['seed']),
					'time_history': int(training_info['time_history']),
					'source_file': f'acorn_v2_{model_name}_{RUN_NAME}_seed{training_seed}.pt'},
				   output_folder / f'seed{training_seed}.pt')
		number_of_weights = sum(weights.numel() for weights in network.parameters())
		print(f'{model_name} seed {training_seed}: {number_of_weights:,} parameters -> {output_folder / f"seed{training_seed}.pt"}')


def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument('--source', required=True, help='the training repository (holding models/ and models/scalers/)')
	parser.add_argument('--models', nargs='+', default=['sci', 'op'])
	arguments = parser.parse_args()
	config = json.loads((PACKAGE_DIR / 'config.json').read_text())
	for model_name in arguments.models:
		convert_model(Path(arguments.source), model_name, config['models'][model_name])


if __name__ == '__main__':
	main()
