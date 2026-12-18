"""
run_realtime.py
===============

ACORN predictions for the latest live data, a chosen time or a chosen time range, with optional SHAP explanations.
The Op model runs on NOAA SWPC's live solar wind (see realtime_inputs.py); any period the live data do not cover, and the Sci
model, use the data files in data/ or downloaded OMNI, SuperMAG and F10.7 (see data_downloads.py). Needs an internet
connection for live data and downloads.

Examples
--------
	# the latest maps and the last 3 hours (Op, live data), saved to realtime_output/
	python run_realtime.py

	# the last 6 hours, one map every 10 minutes
	python run_realtime.py --hours 6 --freq 10

	# the 3 hours before a chosen time
	python run_realtime.py --time "2023-05-06 05:00"

	# both models over the same range, with a comparison figure
	python run_realtime.py --model both --start "2023-05-05 18:00" --end "2023-05-06 06:00" --freq 10

	# a chosen range, with the Sci model (downloaded data; set SUPERMAG_USER first)
	python run_realtime.py --model sci --start "2023-05-05 18:00" --end "2023-05-06 06:00" --freq 10

	# SHAP of the latest predicted time, over three areas
	python run_realtime.py --shap latest --shap-areas overall "R1 Dusk" "R1 Dawn"

	# SHAP through the prediction range, every 30 minutes
	python run_realtime.py --start "2023-05-06 00:00" --end "2023-05-06 06:00" --shap prediction --shap-freq 30

	# SHAP over its own range (here a narrower one inside the predictions), every 20 minutes
	python run_realtime.py --start "2023-05-05 18:00" --end "2023-05-06 06:00" --shap range \\
		--shap-start "2023-05-06 03:00" --shap-end "2023-05-06 05:00" --shap-freq 20

	# every 10 minutes from cron:
	#   */10 * * * * cd /path/to/ACORN_v2 && python run_realtime.py --hours 1 --quiet >> realtime_inputs.log 2>&1

What is saved (in --output-dir, named by the model and the last predicted time; with --model both, a set for each model)
-------------
	acorn_<model>_<YYYYMMDD_HHMM>.npz        the predictions in the run_acorn.py format (mean, std, members, ...), plus
	                                         integrated_current (time, member) in MA and the details of the run
	acorn_<model>_<YYYYMMDD_HHMM>.png        the last mean and spread maps and the integrated current through the period
	..._shap.npz                             the SHAP explanations (explain.save_explanations)
	..._shap.png, ..._shap_lags.png          SHAP of one time: the areas side by side, and the lag profiles
	..._shap_series.png                      SHAP over a range: the net effect of the largest parameters through time
	acorn_both_<YYYYMMDD_HHMM>.png           with --model both: the two models' last mean maps and integrated currents
Read the predictions with ensemble_prediction.load_prediction(path), the rest with dict(numpy.load(path)).

On live data the latest prediction is 40-65 minutes ahead of the wall clock: the solar wind measured at L1 now reaches
Earth then. SHAP takes one to two minutes per time and area on a laptop CPU, so space the SHAP times out for long ranges.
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
		description='ACORN v2 predictions for the latest live data, a chosen time or a range, with optional SHAP.',
		formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split('Examples')[1].split('What is saved')[0])

	which_times = parser.add_argument_group('which times')
	which_times.add_argument('--time', default=None, help='the last predicted time (UT), e.g. "2023-05-06 05:00" (default: the latest live data)')
	which_times.add_argument('--hours', type=float, default=3, help='how far back to predict before --time or the latest data (default 3)')
	which_times.add_argument('--start', default=None, help='the first predicted time of a range (with --end), instead of --time/--hours')
	which_times.add_argument('--end', default=None, help='the last predicted time of a range (with --start)')
	which_times.add_argument('--freq', type=int, default=2, metavar='MINUTES', help="minutes between the predictions (default 2, AMPERE's cadence)")

	model_and_data = parser.add_argument_group('model and data')
	model_and_data.add_argument('--model', choices=['op', 'sci', 'both'], default='op',
								help="'op' (default; can use live data), 'sci' (chosen times only), or 'both' (Sci and Op over the same chosen time or range)")
	model_and_data.add_argument('--source', choices=['auto', 'live', 'files', 'api'], default='auto',
								help="'live' (NOAA SWPC, Op only), 'files' (data/), 'api' (downloads), or 'auto' (default): live if it covers the period, else files, else downloads")
	model_and_data.add_argument('--f107-source', choices=['swpc', 'drao'], default=None,
								help="live F10.7 from SWPC (converted to the adjusted flux) or the DRAO flux table (default: config.json, 'swpc')")
	model_and_data.add_argument('--store', default=None, help='local store of the live solar wind (default: config.json store_file)')
	model_and_data.add_argument('--store-days', type=float, default=None, help='days of solar wind the store keeps (default: config.json, 7)')
	model_and_data.add_argument('--no-store', action='store_true', help='use the live product only, without the local store')
	model_and_data.add_argument('--noise-floor', type=float, default=0.1, help='|j| below this (uA/m^2) set to 0 in mean and members; 0 keeps the raw output')
	model_and_data.add_argument('--device', default=None, help="'cpu', 'cuda' or 'mps' (default CUDA if available, else CPU)")

	shap_options = parser.add_argument_group('SHAP')
	shap_options.add_argument('--shap', choices=['none', 'latest', 'prediction', 'range'], default='none',
							  help="'latest': the last predicted time; 'prediction': through the prediction times (every --shap-freq); "
								   "'range': over --shap-start to --shap-end (every --shap-freq); 'none' (default)")
	shap_options.add_argument('--shap-areas', nargs='+', default=['overall'],
							  help="areas: 'overall' and/or regions such as 'R1 Dusk' (default: overall)")
	shap_options.add_argument('--shap-freq', type=int, default=30, metavar='MINUTES', help="minutes between the SHAP times for 'prediction' and 'range' (default 30)")
	shap_options.add_argument('--shap-start', default=None, help="first SHAP time for --shap range (UT)")
	shap_options.add_argument('--shap-end', default=None, help="last SHAP time for --shap range (UT)")

	output = parser.add_argument_group('output')
	output.add_argument('--output-dir', default='realtime_output', help='folder for the outputs (default realtime_output/)')
	output.add_argument('--no-plot', action='store_true', help='skip the figures')
	output.add_argument('--quiet', action='store_true', help='print only the summary')
	arguments = parser.parse_args()

	if (arguments.start is None) != (arguments.end is None):
		parser.error('give --start and --end together')
	if arguments.start is not None and arguments.time is not None:
		parser.error('give either --time (with --hours) or --start/--end')
	if arguments.shap == 'range' and (arguments.shap_start is None or arguments.shap_end is None):
		parser.error('--shap range needs --shap-start and --shap-end')

	if arguments.model == 'both' and arguments.time is None and arguments.start is None:
		parser.error("--model both is for chosen times: the Sci model has no live data. Give --time or --start/--end.")

	import matplotlib
	matplotlib.use('Agg')																			# draw to files; no window needed
	model_names = ['sci', 'op'] if arguments.model == 'both' else [arguments.model]
	predictions_by_model = {}
	for model_name in model_names:
		predictions_by_model[model_name] = run_one_model(model_name, arguments)

	if len(model_names) > 1 and not arguments.no_plot:
		import matplotlib.pyplot as plt
		from plotting import model_comparison_figure
		last_time = predictions_by_model[model_names[0]].result.times[-1]
		comparison_path = Path(arguments.output_dir) / f'acorn_both_{last_time:%Y%m%d_%H%M}.png'
		figure = model_comparison_figure(predictions_by_model)
		figure.savefig(comparison_path, dpi=150, bbox_inches='tight')
		plt.close(figure)
		print(f'\nsaved {comparison_path}')


def run_one_model(model_name: str, arguments):
	'''
	Predicts (and explains, with --shap) for one model, and saves the outputs.

	Args:
		model_name (str): 'sci' or 'op'
		arguments (argparse.Namespace): the command-line options

	Returns:
		realtime_inputs.LivePrediction
	'''
	import matplotlib.pyplot as plt
	import numpy as np
	import pandas as pd
	from ensemble_prediction import ACORNEnsemble
	from realtime_inputs import LiveData, parameters_for_period, predict_period, prediction_times, summary

	start_time, total_steps = time.time(), 3 + (not arguments.no_plot) + (arguments.shap != 'none')
	print_step(1, total_steps, f'Loading the ACORN {model_name} ensemble', start_time, arguments.quiet)
	acorn = ACORNEnsemble(model_name, device=arguments.device, verbose=not arguments.quiet)

	# The command-line options replace the config.json live-data values they are given for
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

	print_step(2, total_steps, 'Getting the input parameters and predicting', start_time, arguments.quiet)
	prediction = predict_period(acorn, start_time=arguments.start, end_time=arguments.end or arguments.time, hours=arguments.hours,
								frequency_minutes=arguments.freq, source=arguments.source, live_data=live_data,
								noise_floor=arguments.noise_floor or None, verbose=not arguments.quiet)
	print(f'\nACORN {model_name}: ' + summary(prediction))

	print_step(3, total_steps, 'Saving', start_time, arguments.quiet)
	output_folder = Path(arguments.output_dir)
	output_folder.mkdir(parents=True, exist_ok=True)
	file_stem = output_folder / f'acorn_{model_name}_{prediction.result.times[-1]:%Y%m%d_%H%M}'
	saved_path = prediction.result.save(file_stem.with_suffix('.npz'))
	with np.load(saved_path) as saved:																# add the integrated current and the run details
		arrays = dict(saved)
	arrays.update(integrated_current=prediction.integrated_current.astype(np.float32), made_at=str(prediction.now),
				  parameter_source=prediction.source, f107_source=live_data.f107_source)
	np.savez_compressed(saved_path, **arrays)
	print(f'saved {saved_path}')

	step_number = 4
	if not arguments.no_plot:
		print_step(step_number, total_steps, 'Plotting', start_time, arguments.quiet)
		from plotting import MODEL_COLOURS, realtime_figure
		figure = realtime_figure(prediction, model_colour=MODEL_COLOURS[model_name])
		figure.savefig(file_stem.with_suffix('.png'), dpi=150, bbox_inches='tight')
		plt.close(figure)
		print(f"saved {file_stem.with_suffix('.png')}")
		step_number += 1

	if arguments.shap != 'none':
		from shap_explain import ShapExplainer, save_explanations
		from plotting import lag_profile_figure, shap_figure, shap_time_series_figure

		# The SHAP times, and input parameters that cover them
		predicted_times = prediction.result.times
		if arguments.shap == 'latest':
			shap_times = predicted_times[-1:]
		elif arguments.shap == 'prediction':
			shap_times = prediction_times(predicted_times[0], predicted_times[-1], arguments.shap_freq)
		else:
			shap_times = prediction_times(arguments.shap_start, arguments.shap_end, arguments.shap_freq)
		inside_prediction_data = shap_times[0] - pd.Timedelta(minutes=acorn.time_history - 1) >= prediction.parameter_data.index[0] \
			and shap_times[-1] <= prediction.parameter_data.index[-1]
		if inside_prediction_data:
			shap_parameter_data = prediction.parameter_data
		else:
			shap_parameter_data, _ = parameters_for_period(acorn, shap_times[0], shap_times[-1], arguments.source, live_data,
														   verbose=not arguments.quiet)

		minutes_needed = len(shap_times) * len(arguments.shap_areas) * 1.5
		print_step(step_number, total_steps, f'SHAP: {len(shap_times)} time(s) x {len(arguments.shap_areas)} area(s), '
					   f'about {minutes_needed:.0f} minutes on a laptop CPU', start_time, arguments.quiet)
		explainer = ShapExplainer(acorn)
		explanations_by_area = explainer.explain_times(shap_parameter_data, shap_times, arguments.shap_areas, progress=not arguments.quiet)
		print(f"saved {save_explanations(str(file_stem) + '_shap.npz', explanations_by_area)}")

		if not arguments.no_plot:
			if len(shap_times) == 1:
				explanations = [area_explanations[0] for area_explanations in explanations_by_area.values()]
				mean_map = prediction.result.mean[list(predicted_times).index(shap_times[0])] if shap_times[0] in predicted_times else None
				figures = {'_shap.png': shap_figure(explanations, mean_map), '_shap_lags.png': lag_profile_figure(explanations)}
			else:
				figures = {'_shap_series.png': shap_time_series_figure(explanations_by_area)}
			for suffix, figure in figures.items():
				figure.savefig(str(file_stem) + suffix, dpi=150, bbox_inches='tight')
				plt.close(figure)
				print(f'saved {file_stem}{suffix}')
	return prediction


if __name__ == '__main__':
	main()
