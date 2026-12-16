"""
import_trained_models.py
========================

Converts the original training outputs into the files this package loads. You only need this if you are building the
package from the training repository; the released package already contains the converted files.

    python import_trained_models.py --source /path/to/ML_FAC

reads, for the 'sci' and 'op' models,
    <source>/models/acorn_v2_<model>_temd_sec12_seed<seed>.pt   (seeds 4, 8, 26)  the trained weights
    <source>/models/scalers/scaler_v2_<model>.pkl                                  the fitted input StandardScaler
and writes
    models/<model>/seed<seed>.pt     plain weights + architecture settings (loads with torch.load(weights_only=True))
    models/<model>/scaler.json       the per-driver training mean and standard deviation

The converted files contain only tensors, numbers and strings, so they load on any machine without the training code
or a particular scikit-learn version.
"""

import argparse
import json
import pickle
from pathlib import Path

import torch

from data_prep import Scaler
from model_classes import NoisyTEMD

PACKAGE_DIR = Path(__file__).resolve().parent
RUN = 'temd_sec12'
ARCHITECTURE_KEYS = {'n_features', 'out_channels', 'd_latent', 'enc_channels', 'dilations', 'seed_channels',
                     'dec_channels', 'seed_hw', 'out_hw', 'dropout', 'n_latent', 'n_spatial'}


def convert_model(source: Path, model: str, settings: dict) -> None:
    folder = PACKAGE_DIR / settings['folder']
    folder.mkdir(parents=True, exist_ok=True)

    # ---- scaler ----
    scaler_path = source / 'models' / 'scalers' / f'scaler_v2_{model}.pkl'
    if scaler_path.exists():
        with open(scaler_path, 'rb') as f:
            sk = pickle.load(f)
        if len(sk.mean_) != len(settings['input_params']):
            raise ValueError(f'{scaler_path.name} has {len(sk.mean_)} inputs, config.json lists {len(settings["input_params"])}')
        Scaler(settings['input_params'], sk.mean_, sk.scale_).save(folder / 'scaler.json')
        print(f'{model} scaler -> {folder / "scaler.json"}')
    else:
        print(f'WARNING: {scaler_path} not found; {model} weights converted, but the model cannot run until scaler.json is written.')

    # ---- one checkpoint per training seed ----
    for seed in settings['training_seeds']:
        original = torch.load(source / 'models' / f'acorn_v2_{model}_{RUN}_seed{seed}.pt', map_location='cpu', weights_only=False)
        info = original['training_info']
        if list(info['input_params']) != settings['input_params']:
            raise ValueError(f'seed {seed}: trained on {info["input_params"]}, config.json lists {settings["input_params"]}')
        if info.get('architecture') != 'temd':
            raise ValueError(f'seed {seed}: architecture {info.get("architecture")!r}, expected temd')
        unknown = set(original['model_config']) - ARCHITECTURE_KEYS
        if unknown:
            raise ValueError(f'seed {seed}: unexpected model settings {sorted(unknown)}')
        model_config = {k: (list(v) if isinstance(v, tuple) else v) for k, v in original['model_config'].items()}

        # make sure the weights fit the package's network before writing anything
        network = NoisyTEMD(**model_config)
        network.load_state_dict(original['model'])

        torch.save({'state_dict': {k: v.clone() for k, v in original['model'].items()},
                    'model_config': model_config,
                    'input_params': list(info['input_params']),
                    'training_seed': int(info['seed']),
                    'time_history': int(info['time_history']),
                    'source_file': f'acorn_v2_{model}_{RUN}_seed{seed}.pt'},
                   folder / f'seed{seed}.pt')
        print(f'{model} seed {seed}: {sum(p.numel() for p in network.parameters()):,} parameters -> {folder / f"seed{seed}.pt"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', required=True, help='the training repository (holding models/ and models/scalers/)')
    parser.add_argument('--models', nargs='+', default=['sci', 'op'])
    args = parser.parse_args()
    config = json.loads((PACKAGE_DIR / 'config.json').read_text())
    for model in args.models:
        convert_model(Path(args.source), model, config['models'][model])


if __name__ == '__main__':
    main()
