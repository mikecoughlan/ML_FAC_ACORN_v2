"""
run_realtime.py
===============

Near-real-time ACORN Op predictions from NOAA SWPC's live solar wind (see realtime.py). Needs an internet connection.

Examples
--------
	# the latest maps and the last 3 hours, saved to realtime_output/
	python run_realtime.py

	# the last 6 hours, one map every 10 minutes
	python run_realtime.py --hours 6 --freq 10min

	# F10.7 from the DRAO flux table instead of SWPC
	python run_realtime.py --f107-source drao

	# a chosen past time instead of the latest (the live data if they cover it, else the data files in data/)
	python run_realtime.py --time "2023-05-06 05:00"

	# every 10 minutes from cron:
	#   */10 * * * * cd /path/to/ACORN_v2 && python run_realtime.py --hours 1 --quiet >> realtime.log 2>&1

What is saved (in --output-dir, named by the latest predicted time)
-------------
	acorn_op_realtime_<YYYYMMDD_HHMM>.npz   the prediction in the run_acorn.py format (mean, std, members, ...), plus
	                                        integrated_current (time, member) in MA and the details of the run
	acorn_op_realtime_<YYYYMMDD_HHMM>.png   the latest mean and spread maps and the integrated current through the run
Read the .npz with inference.load_prediction(path) (the extra arrays with dict(numpy.load(path))).

The latest prediction is 40-65 minutes ahead of the wall clock: the solar wind measured at L1 now reaches Earth then.
The data sources, the local store and the default F10.7 source are set in the 'realtime' section of config.json.
"""

import argparse
import time
from pathlib import Path


def print_step(step_number: int, total_steps: int, text: str, start_time: float, quiet: bool) -> None:
	'''Prints a status line such as "[2/4] Predicting   (12 s elapsed)".'''
	if not quiet:
		print(f'\n[{step_number}/{total_steps}] {text}   ({time.time() - start_time:.0f} s elapsed)', flush=True)


def main():
	parser = argparse.ArgumentParser(
		description='Near-real-time ACORN Op v2 predictions from the NOAA SWPC propagated solar wind.',
		formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split('Examples')[1].split('What is saved')[0])
	parser.add_argument('--hours', type=float, default=3, help='how far back to predict, before the latest (or chosen) time (default 3)')
	parser.add_argument('--freq', default='2min', help="spacing of the predictions (default '2min', AMPERE's cadence)")
	parser.add_argument('--time', default=None, help='a chosen time (UT) instead of the latest, e.g. "2023-05-06 05:00"')
	parser.add_argument('--f107-source', choices=['swpc', 'drao'], default=None,
						help="F10.7 from SWPC (converted to the adjusted flux) or the DRAO flux table (default: config.json, 'swpc')")
	parser.add_argument('--store', default=None, help='local store of the live solar wind (default: config.json store_file)')
	parser.add_argument('--store-days', type=float, default=None, help='days of solar wind the store keeps (default: config.json, 7)')
	parser.add_argument('--no-store', action='store_true', help='use the live product only, without the local store')
	parser.add_argument('--output-dir', default='realtime_output', help='folder for the .npz and .png (default realtime_output/)')
	parser.add_argument('--no-plot', action='store_true', help='skip the figure')
	parser.add_argument('--noise-floor', type=float, default=0.1, help='|j| below this (uA/m^2) set to 0 in mean and members; 0 keeps the raw output')
	parser.add_argument('--device', default=None, help="'cpu', 'cuda' or 'mps' (default CUDA if available, else CPU)")
	parser.add_argument('--quiet', action='store_true', help='print only the summary')
	arguments = parser.parse_args()

	start_time, total_steps = time.time(), 3 if arguments.no_plot else 4
	import numpy as np																	# imported here so --help answers at once
	from inference import ACORNEnsemble
	from realtime import LiveData, summary

	print_step(1, total_steps, 'Loading the ACORN op ensemble', start_time, arguments.quiet)
	acorn = ACORNEnsemble('op', device=arguments.device, verbose=not arguments.quiet)

	# The command-line options replace the config.json values they are given for
	overrides = {'verbose': not arguments.quiet}
	if arguments.f107_source is not None:
		overrides['f107_source'] = arguments.f107_source
	if arguments.store_days is not None:
		overrides['store_days'] = arguments.store_days
	if arguments.no_store:
		overrides['store_file'] = None
	elif arguments.store is not None:
		overrides['store_file'] = arguments.store
	live_data = LiveData.from_config(acorn.config, **overrides)

	print_step(2, total_steps, 'Fetching the live input parameters and predicting', start_time, arguments.quiet)
	live = live_data.predict_latest(acorn, hours=arguments.hours, freq=arguments.freq, when=arguments.time,
									noise_floor=arguments.noise_floor or None)
	print('\n' + summary(live))

	print_step(3, total_steps, 'Saving', start_time, arguments.quiet)
	output_folder = Path(arguments.output_dir)
	output_folder.mkdir(parents=True, exist_ok=True)
	file_stem = output_folder / f'acorn_op_realtime_{live.result.times[-1]:%Y%m%d_%H%M}'
	saved_path = live.result.save(file_stem.with_suffix('.npz'))
	with np.load(saved_path) as saved:														# add the integrated current and the run details
		arrays = dict(saved)
	arrays.update(integrated_current=live.integrated_current.astype(np.float32), made_at=str(live.now),
				  parameter_source=live.source, f107_source=live_data.f107_source)
	np.savez_compressed(saved_path, **arrays)
	print(f'saved {saved_path}')

	if not arguments.no_plot:
		print_step(4, total_steps, 'Plotting', start_time, arguments.quiet)
		import matplotlib
		matplotlib.use('Agg')																	# draw to files; no window needed
		import matplotlib.pyplot as plt
		from plotting import realtime_figure
		figure = realtime_figure(live)
		figure.savefig(file_stem.with_suffix('.png'), dpi=150, bbox_inches='tight')
		plt.close(figure)
		print(f"saved {file_stem.with_suffix('.png')}")


if __name__ == '__main__':
	main()
