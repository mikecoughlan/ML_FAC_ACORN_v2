"""
train.py
========

Trains ACORN v2 models: for each training seed, a NoisyTEMD network (model_classes.py) trained with the ensemble loss
(ensemble_loss.py) on the training set of data_prep.TrainingData, then its test-set predictions for training/evaluation_scores.py.

	python training/train.py --model sci                       # the seeds in config.json (4, 8, 26), one after the other
	python training/train.py --model op --seeds 4              # one seed
	python training/train.py --model sci --install             # copy the trained models into models/sci/ (asks to overwrite)

The ACORN v2 defaults are in config.json 'training': learning rate, batch size, epochs, patience, members, the
loss weights (lambda) and the network sizes.

How a model is trained
----------------------
	Epochs        every 2-minute map of the training months is a sample (~1 million), so one full pass is very long. Each
	              pass is shuffled once (seeded by the training seed and the pass number) and cut into chunks_per_pass
	              (10) chunks; one chunk is one "epoch" for validation, the learning-rate schedule, early stopping and
	              checkpoints. Within a pass every map is seen exactly once.
	Members       every training window is run training_members (4) times with fresh noise; EnsembleLoss scores the members
	              together against AMPERE: lambda_crps CRPS (weighted above the strong-current threshold tau) + lambda_es energy
	              score + lambda_amp AMSE amplitude + lambda_dec AMSE decorrelation.
	Optimiser     Adam at learning_rate; the rate is multiplied by learning_rate_factor (0.5) when the validation loss has not
	              improved for learning_rate_patience (3) epochs; training stops when it has not improved for
	              early_stop_patience (6) epochs, or after `epochs` (50). The weights of the best validation epoch are kept.
	Test set      each test window is run with evaluation_members (8) members, member k always with the same fixed noise
	              (model_classes.member_noise, seed member_noise_seed(training seed)): the members the package gives.

The seed sets the starting weights, the batch order, the dropout masks and the noise draws. The month split is the same
for every seed.

Outputs (in config.json training.output_folder, default training_data/runs/<model>/)
-------
	scaler.json                    the input scaler fitted on the training windows (shared by the seeds)
	data_summary.json              samples per set, tau and the months of each set
	seed<seed>.pt                  the best weights, in the package format (copy into models/<model>/ with --install)
	seed<seed>/training_state.pt   the latest weights, optimiser, schedule and early-stopping state: an interrupted run
	                               continues from here when started again
	seed<seed>/losses.csv          per-epoch training and validation losses, each loss term and the learning rate
	seed<seed>/test/               test-set predictions: times.npy (N,) datetime64[m], ampere.npy (N, 50, 24) float32,
	                               members.npy (N, 8, 50, 24) float16, run_info.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, Sampler

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))
sys.path.insert(0, str(REPOSITORY / 'training'))
from data_prep import DEFAULT_CONFIG_PATH as DEFAULT_CONFIG, Scaler, TrainingData  # noqa: E402
from ensemble_loss import EnsembleLoss  # noqa: E402
from model_classes import NoisyTEMD, member_noise, member_noise_seed, run_members, sample_members  # noqa: E402

PREDICTION_BATCH = 64															# test windows per batch (each with all its members)


def run_folder(config: dict, model_name: str, config_path=DEFAULT_CONFIG) -> Path:
	'''The output folder of one model: <training.output_folder>/<model>.'''
	return Path(config_path).parent / config['training']['output_folder'] / model_name


def choose_device(device: str = None) -> torch.device:
	'''
	The device to train on.

	Args:
		device (str, optional): 'cuda', 'mps' or 'cpu' (default: CUDA if available, else CPU)

	Returns:
		torch.device
	'''
	return torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))


class ChunkSampler(Sampler):
	'''
	The training samples of one epoch: one chunk of a shuffled pass through the training set.

	Pass p is shuffled with torch.Generator().manual_seed(seed * 1_000_003 + p) and cut into chunks_per_pass equal chunks
	(the last takes the remainder); epoch e is chunk e % chunks_per_pass of pass e // chunks_per_pass. The order depends
	only on (seed, epoch), so a resumed run continues with the same chunks.

	Args:
		number_of_samples (int): samples in the training set
		chunks_per_pass (int): epochs per pass (1 is the usual full-pass epoch)
		seed (int): the training seed
	'''

	def __init__(self, number_of_samples: int, chunks_per_pass: int, seed: int):
		self.number_of_samples = number_of_samples
		self.chunks_per_pass = max(1, int(chunks_per_pass))
		self.seed = seed
		self.epoch = 0
		self.bounds = np.linspace(0, number_of_samples, self.chunks_per_pass + 1).astype(int)

	def set_epoch(self, epoch: int) -> None:
		'''Picks the pass (shuffle) and the chunk of it for an epoch.'''
		self.epoch = epoch

	def __iter__(self):
		pass_number, chunk = divmod(self.epoch, self.chunks_per_pass)
		order = torch.randperm(self.number_of_samples, generator=torch.Generator().manual_seed(self.seed * 1_000_003 + pass_number))
		return iter(order[self.bounds[chunk]:self.bounds[chunk + 1]].tolist())

	def __len__(self):
		chunk = self.epoch % self.chunks_per_pass
		return int(self.bounds[chunk + 1] - self.bounds[chunk])


class SetBatches(Dataset):
	'''
	The batches of one set for a torch DataLoader: item [i, j, ...] is the batch of samples i, j, ... (training_data.batch).

	Args:
		training_data (TrainingData): the sets, with the scaler set
		split_name (str): 'train', 'validation' or 'test'
	'''

	def __init__(self, training_data: TrainingData, split_name: str):
		self.training_data = training_data
		self.split_name = split_name

	def __len__(self):
		return self.training_data.number_of_samples(self.split_name)

	def __getitem__(self, sample_indices):
		inputs, ampere_maps = self.training_data.batch(self.split_name, sample_indices)
		return torch.from_numpy(inputs), torch.from_numpy(ampere_maps)


def batch_loader(training_data: TrainingData, split_name: str, batch_size: int, sampler: Sampler = None, workers: int = 0) -> DataLoader:
	'''
	A DataLoader of whole batches of one set, in the sampler's order (default: time order).

	Args:
		training_data (TrainingData): the sets
		split_name (str): 'train', 'validation' or 'test'
		batch_size (int): samples per batch (the last batch may be smaller)
		sampler (Sampler, optional): the sample order (default: time order)
		workers (int): background processes building batches (default 0: built in the main process)

	Returns:
		DataLoader yielding (inputs (B, T, F), AMPERE maps (B, 50, 24))
	'''
	dataset = SetBatches(training_data, split_name)
	sampler = sampler if sampler is not None else range(len(dataset))
	return DataLoader(dataset, sampler=BatchSampler(sampler, batch_size, drop_last=False), batch_size=None, num_workers=workers,
					  persistent_workers=workers > 0)


class SeedTraining:
	'''
	Training and test-set predictions of one model (one training seed).

	Args:
		training_data (TrainingData): the sets, with the scaler set
		seed (int): the training seed
		tau (float): the strong-current threshold of the loss, uA/m^2
		output_folder (Path): the model's run folder (run_folder)
		device (torch.device): where to train
		workers (int): background processes building batches (default 0)
	'''

	def __init__(self, training_data: TrainingData, seed: int, tau: float, output_folder: Path, device: torch.device, workers: int = 0):
		self.training_data = training_data
		self.settings = training_data.settings
		self.seed = seed
		self.tau = tau
		self.device = device
		self.workers = workers
		self.output_folder = Path(output_folder)
		self.seed_folder = self.output_folder / f'seed{seed}'
		self.seed_folder.mkdir(parents=True, exist_ok=True)
		self.state_path = self.seed_folder / 'training_state.pt'
		self.losses_path = self.seed_folder / 'losses.csv'
		self.checkpoint_path = self.output_folder / f'seed{seed}.pt'

		# Starting weights, dropout and training noise all come from torch's random numbers; the batch order from ChunkSampler
		torch.manual_seed(seed)
		torch.cuda.manual_seed_all(seed)
		self.model_config = dict(self.settings['network'], out_channels=1, n_features=len(training_data.preparer.channel_names))
		self.model = NoisyTEMD(**self.model_config).to(device)
		loss_settings = {key: value for key, value in self.settings['loss'].items() if key != 'strong_current_percentile'}
		self.loss = EnsembleLoss(tau=tau, **loss_settings).to(device)
		self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.settings['learning_rate'])
		self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, factor=self.settings['learning_rate_factor'],
																	patience=self.settings['learning_rate_patience'])

		# Everything that describes this model, saved with its weights and its predictions
		self.training_info = {'model_name': training_data.model_name, 'architecture': 'temd', 'seed': seed, 'tau': tau,
							  'input_params': training_data.preparer.input_params, 'channel_names': training_data.preparer.channel_names,
							  'loss_settings': self.settings['loss'], 'chunks_per_pass': self.settings['chunks_per_pass'],
							  'training_members': self.settings['training_members'], 'evaluation_members': self.settings['evaluation_members'],
							  'random_seed': self.settings['random_seed'], 'months': training_data.months}

		# Training progress, replaced by the saved state when a run is continued
		self.epoch = 0
		self.best_loss = None
		self.best_epoch = None
		self.epochs_without_improvement = 0
		self.finished = False
		self.history = []

	def _say(self, text: str) -> None:
		print(text, flush=True)

	# -----------------------------------------------------------------------------------------------------------------
	# Saving and continuing
	# -----------------------------------------------------------------------------------------------------------------

	def save_state(self) -> None:
		'''Writes the latest weights, optimiser, schedule and progress (training_state.pt) and the loss history (losses.csv).'''
		torch.save({'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(), 'scheduler': self.scheduler.state_dict(),
					'epoch': self.epoch, 'best_loss': self.best_loss, 'best_epoch': self.best_epoch,
					'epochs_without_improvement': self.epochs_without_improvement, 'finished': self.finished,
					'history': self.history, 'training_info': self.training_info}, self.state_path)
		pd.DataFrame(self.history).to_csv(self.losses_path, index=False)

	def load_state(self) -> bool:
		'''
		Continues from training_state.pt if it exists.

		Returns:
			bool: True if a saved state was loaded
		'''
		if not self.state_path.exists():
			return False
		state = torch.load(self.state_path, map_location='cpu', weights_only=False)
		saved_chunks = state['training_info'].get('chunks_per_pass')
		if saved_chunks != self.settings['chunks_per_pass'] or abs(state['training_info']['tau'] - self.tau) > 1e-6:
			raise RuntimeError(f'{self.state_path} was trained with other settings (chunks_per_pass {saved_chunks}, tau '
							   f"{state['training_info']['tau']}): move the folder aside to start again.")
		self.model.load_state_dict(state['model'])
		self.optimizer.load_state_dict(state['optimizer'])
		self.scheduler.load_state_dict(state['scheduler'])
		self.epoch, self.best_loss, self.best_epoch = state['epoch'] + 1, state['best_loss'], state['best_epoch']
		self.epochs_without_improvement, self.finished, self.history = state['epochs_without_improvement'], state['finished'], state['history']
		self._say(f'seed {self.seed}: ' + ('training had finished.' if self.finished else f'continuing from epoch {self.epoch}.'))
		return True

	def save_checkpoint(self) -> None:
		'''Writes the current weights in the package format (seed<seed>.pt, loads with torch.load(weights_only=True)).'''
		torch.save({'state_dict': {name: tensor.detach().cpu().clone() for name, tensor in self.model.state_dict().items()},
					'model_config': self.model_config, 'input_params': list(self.training_data.preparer.input_params),
					'training_seed': int(self.seed), 'time_history': int(self.training_data.preparer.time_history),
					'best_epoch': int(self.epoch), 'tau': float(self.tau)}, self.checkpoint_path)

	# -----------------------------------------------------------------------------------------------------------------
	# Training
	# -----------------------------------------------------------------------------------------------------------------

	def _run_epoch(self, loader: DataLoader, training: bool) -> dict:
		'''
		One pass over a loader: the mean loss and mean of each loss term. Updates the weights if training.

		Returns:
			dict: {'loss': ..., 'crps': ..., 'energy_score': ..., 'amse_amplitude': ..., 'amse_decorrelation': ...}
		'''
		self.model.train(training)
		sums, number_of_batches = {}, 0
		with torch.set_grad_enabled(training):
			for inputs, ampere_maps in loader:
				inputs, ampere_maps = inputs.to(self.device, torch.float32), ampere_maps.to(self.device, torch.float32)
				members = sample_members(self.model, inputs, self.settings['training_members'])		# (B, M, 50, 24), fresh noise
				batch_loss, parts = self.loss(members, ampere_maps, return_parts=True)
				if training:
					self.optimizer.zero_grad()
					batch_loss.backward()
					self.optimizer.step()
				for name, value in {'loss': batch_loss, **parts}.items():
					sums[name] = sums.get(name, 0.0) + value.item()
				number_of_batches += 1
		return {name: total / number_of_batches for name, total in sums.items()}

	def fit(self) -> None:
		'''Trains until early stopping or the last epoch, then keeps the weights of the best validation epoch.'''
		self.load_state()
		if self.finished:
			return
		batch_size = self.settings['batch_size']
		sampler = ChunkSampler(self.training_data.number_of_samples('train'), self.settings['chunks_per_pass'], self.seed)
		train_loader = batch_loader(self.training_data, 'train', batch_size, sampler, self.workers)
		validation_loader = batch_loader(self.training_data, 'validation', batch_size, workers=self.workers)

		while self.epoch < self.settings['epochs']:
			start = time.time()
			sampler.set_epoch(self.epoch)
			training_losses = self._run_epoch(train_loader, training=True)
			validation_losses = self._run_epoch(validation_loader, training=False)
			validation_loss = validation_losses['loss']
			self.history.append({'epoch': self.epoch, **{f'train_{k}': v for k, v in training_losses.items()},
								 **{f'validation_{k}': v for k, v in validation_losses.items()},
								 'learning_rate': self.optimizer.param_groups[0]['lr'], 'seconds': time.time() - start})
			self._say(f"seed {self.seed} epoch {self.epoch}: training {training_losses['loss']:.4f}, validation {validation_loss:.4f} ("
					  + ', '.join(f'{k} {v:.4f}' for k, v in validation_losses.items() if k != 'loss') + f') {time.time() - start:.0f} s')

			self.scheduler.step(validation_loss)
			if self.best_loss is None or validation_loss < self.best_loss:				# a new best: keep these weights
				self.best_loss, self.best_epoch, self.epochs_without_improvement = validation_loss, self.epoch, 0
				self.save_checkpoint()
			else:
				self.epochs_without_improvement += 1
			if self.epochs_without_improvement >= self.settings['early_stop_patience'] or self.epoch == self.settings['epochs'] - 1:
				self.finished = True
				self._say(f'seed {self.seed}: stopped after epoch {self.epoch}; best validation loss {self.best_loss:.4f} at epoch {self.best_epoch}')
			self.save_state()
			if self.finished:
				break
			self.epoch += 1

	def load_best(self) -> None:
		'''Loads the weights of the best validation epoch (seed<seed>.pt).'''
		checkpoint = torch.load(self.checkpoint_path, map_location='cpu', weights_only=True)
		self.model.load_state_dict(checkpoint['state_dict'])
		self.best_epoch = checkpoint.get('best_epoch')

	# -----------------------------------------------------------------------------------------------------------------
	# Test-set predictions
	# -----------------------------------------------------------------------------------------------------------------

	def predict_test_set(self) -> Path:
		'''
		The members of every test window, written to seed<seed>/test/ (memory-mapped, so the members are never all in memory).

		Returns:
			Path: the folder of the predictions
		'''
		self.load_best()
		test_folder = self.seed_folder / 'test'
		test_folder.mkdir(exist_ok=True)
		samples = self.training_data.samples['test']
		number_of_samples, number_of_members = len(samples['positions']), self.settings['evaluation_members']
		np.save(test_folder / 'times.npy', samples['times'].to_numpy().astype('datetime64[m]'))
		np.save(test_folder / 'ampere.npy', self.training_data.archive.maps(samples['positions']))
		members_file = np.lib.format.open_memmap(test_folder / 'members.npy', mode='w+', dtype=np.float16,
												 shape=(number_of_samples, number_of_members, 50, 24))

		noise_seed = member_noise_seed(self.seed)
		z, eps = member_noise(self.model, number_of_members, noise_seed)				# member k: the same noise for every window
		self.model.eval()
		position, squared_error = 0, 0.0
		with torch.no_grad():
			for inputs, ampere_maps in batch_loader(self.training_data, 'test', PREDICTION_BATCH, workers=self.workers):
				members = run_members(self.model, inputs.to(self.device, torch.float32), z, eps).cpu().numpy()
				members_file[position:position + len(members)] = members.astype(np.float16)
				squared_error += float(((members.mean(1) - ampere_maps.numpy()) ** 2).sum())
				position += len(members)
		members_file.flush()
		del members_file

		run_info = {**self.training_info, 'model_config': self.model_config, 'best_epoch': self.best_epoch,
					'checkpoint': str(self.checkpoint_path), 'member_noise_seed': noise_seed}
		(test_folder / 'run_info.json').write_text(json.dumps(run_info, indent=1, default=str))
		self._say(f'seed {self.seed}: {number_of_samples:,} test predictions in {test_folder}; RMSE of the ensemble mean '
				  f'{np.sqrt(squared_error / (number_of_samples * 50 * 24)):.4f} uA/m^2')
		return test_folder


def prepare_data(model_name: str, config_path=DEFAULT_CONFIG) -> tuple:
	'''
	The sets of one model, the scaler (fitted once and saved, then reused) and tau.

	Args:
		model_name (str): 'sci' or 'op'
		config_path (str or Path): config.json

	Returns:
		tuple: (TrainingData, tau)
	'''
	training_data = TrainingData(model_name, config_path)
	output_folder = run_folder(training_data.config, model_name, config_path)
	output_folder.mkdir(parents=True, exist_ok=True)
	scaler_path, summary_path = output_folder / 'scaler.json', output_folder / 'data_summary.json'

	if scaler_path.exists() and summary_path.exists():
		training_data.use_scaler(Scaler.load(scaler_path))
		tau = json.loads(summary_path.read_text())['tau']
		print(f'Using the scaler and tau ({tau:.4f}) saved in {output_folder}')
	else:
		training_data.fit_scaler().save(scaler_path)
		tau = training_data.strong_current_threshold()
		summary = {'model_name': model_name, 'tau': tau, 'channel_names': training_data.preparer.channel_names,
				   'samples': {name: training_data.number_of_samples(name) for name in training_data.samples},
				   'first_and_last_map': {name: [str(samples['times'].min()), str(samples['times'].max())]
										  for name, samples in training_data.samples.items()},
				   'random_seed': training_data.settings['random_seed'], 'months': training_data.months}
		summary_path.write_text(json.dumps(summary, indent=1))
	return training_data, tau


def install_models(model_name: str, seeds, config_path=DEFAULT_CONFIG, overwrite: bool = False) -> None:
	'''
	Copies trained models (seed<seed>.pt) and their scaler into models/<model>/, where the package loads them.

	The SHAP background (shap_background.npz) belongs to the old scaler: rebuild it afterwards (training/test_set_shap.py
	--background). config.json models.<model>.training_seeds must list the installed seeds.

	Args:
		model_name (str): 'sci' or 'op'
		seeds (list of int): the training seeds to install
		config_path (str or Path): config.json
		overwrite (bool): replace files already in models/<model>/ (default False: stop if any exist)
	'''
	config = json.loads(Path(config_path).read_text())
	source_folder = run_folder(config, model_name, config_path)
	destination_folder = Path(config_path).parent / config['models'][model_name]['folder']
	files = [f'seed{seed}.pt' for seed in seeds] + ['scaler.json']
	missing = [name for name in files if not (source_folder / name).exists()]
	if missing:
		raise FileNotFoundError(f'Not in {source_folder}: {missing}')
	existing = [name for name in files if (destination_folder / name).exists()]
	if existing and not overwrite:
		raise FileExistsError(f'{destination_folder} already has {existing} (the models in use). Add --overwrite to replace them.')
	destination_folder.mkdir(parents=True, exist_ok=True)
	for name in files:
		shutil.copy2(source_folder / name, destination_folder / name)
		print(f'{source_folder / name} -> {destination_folder / name}')
	if sorted(config['models'][model_name]['training_seeds']) != sorted(seeds):
		print(f"NOTE: config.json models.{model_name}.training_seeds is {config['models'][model_name]['training_seeds']}; set it to {list(seeds)}.")
	print('Rebuild the SHAP background for the new scaler: python training/test_set_shap.py --model', model_name, '--background')


def main():
	parser = argparse.ArgumentParser(description='Train ACORN v2 models and predict the test set (see the module docstring).')
	parser.add_argument('--model', required=True, help="a model in config.json 'models', e.g. sci or op")
	parser.add_argument('--seeds', type=int, nargs='+', default=None, help="training seeds (default: config.json training.seeds)")
	parser.add_argument('--config', default=str(DEFAULT_CONFIG))
	parser.add_argument('--device', default=None, help="'cuda', 'mps' or 'cpu' (default: CUDA if available)")
	parser.add_argument('--workers', type=int, default=0, help='background processes building batches (default 0)')
	parser.add_argument('--install', action='store_true', help='copy trained models and scaler into models/<model>/ instead of training')
	parser.add_argument('--overwrite', action='store_true', help='with --install: replace the files in models/<model>/')
	arguments = parser.parse_args()

	config = json.loads(Path(arguments.config).read_text())
	seeds = arguments.seeds or config['training']['seeds']
	if arguments.install:
		install_models(arguments.model, seeds, arguments.config, arguments.overwrite)
		return

	device = choose_device(arguments.device)
	print(f'Training ACORN {arguments.model}, seeds {seeds}, on {device}')
	training_data, tau = prepare_data(arguments.model, arguments.config)
	for seed in seeds:
		seed_training = SeedTraining(training_data, seed, tau, run_folder(config, arguments.model, arguments.config), device, arguments.workers)
		seed_training.fit()
		seed_training.predict_test_set()
		del seed_training
		if device.type == 'cuda':
			torch.cuda.empty_cache()
	print(f'Done. Score the seeds and the pooled ensemble with: python training/evaluation_scores.py --model {arguments.model}')


if __name__ == '__main__':
	main()
