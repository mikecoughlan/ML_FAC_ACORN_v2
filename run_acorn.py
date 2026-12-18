"""
run_acorn.py
============

Command-line front end to the ACORN v2 ensemble. Predicts field-aligned current maps for the times you ask for, saves
them to a compressed numpy file (.npz), and can plot each time and/or make a video of the whole range.

Examples
--------
	# one time
	python run_acorn.py --time "2023-05-06 05:00" --output may6.npz

	# several single times
	python run_acorn.py --time "2023-05-06 05:00" "2023-05-06 12:00" --output two_times.npz

	# every 10 minutes through a range (start and end included), with a PNG per time and a video
	python run_acorn.py --start "2023-05-05 00:00" --end "2023-05-09 00:00" --freq 10 --output storm.npz \\
		--plot storm_plots --video storm.mp4

	# every 2 minutes (AMPERE's cadence) through one UT day, with the operational model
	python run_acorn.py --date 2023-05-06 --model op --output may6_op.npz

	# times listed in a file (one per line), keeping all 24 members
	python run_acorn.py --timestamps-file examples/example_timestamps.txt --save-members --output listed.npz

	# only a video, no data file
	python run_acorn.py --date 2023-05-06 --freq 4 --video may6.mp4 --fps 15

	# input parameters downloaded instead of read from data/ (any time OMNI and SuperMAG have published)
	SUPERMAG_USER=<your SuperMAG user name> python run_acorn.py --date 2026-10-01 --source api --output oct1.npz

What is saved
-------------
	mean                         (time, mlat, mlt)           ensemble-mean current density, uA/m^2 (the forecast)
	std                          (time, mlat, mlt)           ensemble spread, uA/m^2 (the forecast uncertainty)
	members                      (time, member, mlat, mlt)   the 24 members (only with --save-members)
	missing_fraction             (time,)                     fraction of each 6-hour input window with a parameter missing
	parameter_missing_fraction   (time, parameter)           the same for each input parameter
Read it with ensemble_prediction.load_prediction(path), or as a dict: dict(numpy.load(path)).
mlat runs 89 ... 40 deg, mlt 0 ... 23 h. Positive = upward current (out of the ionosphere), as AMPERE j_r.
|j| < 0.1 uA/m^2 is set to 0 in mean and members by default (--noise-floor 0 keeps the raw output).

Plots and videos show the ensemble mean and spread on polar maps (noon at the top, dawn on the right, 40-90 deg MLAT),
all on the same colour scales (see plotting.py).
"""

import argparse
import sys
import time


def print_step(step_number: int, total_steps: int, text: str, start_time: float) -> None:
	'''Prints a status line such as "[2/4] Predicting   (12 s elapsed)".'''
	print(f'\n[{step_number}/{total_steps}] {text}   ({time.time() - start_time:.0f} s elapsed)', flush=True)


def main():
	parser = argparse.ArgumentParser(
		description='Run the ACORN v2 field-aligned current ensemble (24 members) for given times.',
		formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split('Examples')[1].split('What is saved')[0])

	which_times = parser.add_argument_group('which times (give exactly one way)')
	which_times.add_argument('--time', nargs='+', help='one or more times, e.g. "2023-05-06 05:00"')
	which_times.add_argument('--start', help='start of a range (with --end)')
	which_times.add_argument('--end', help='end of a range, included (with --start)')
	which_times.add_argument('--date', help='a whole UT day, e.g. 2023-05-06')
	which_times.add_argument('--timestamps-file', help='a text/CSV file with one time per line (first column)')
	which_times.add_argument('--freq', type=int, default=2, metavar='MINUTES', help="minutes between the times for --start/--end and --date (default 2, AMPERE's cadence)")

	model_and_output = parser.add_argument_group('model and output')
	model_and_output.add_argument('--model', choices=['sci', 'op'], default='sci',
								  help="'sci' (default; uses SuperMAG and SYM-H/ASY-H) or 'op' (solar wind, IMF and F10.7 only)")
	model_and_output.add_argument('--output', '-o', help='output data file (.npz; the suffix is added if missing). Optional if --plot or --video is given')
	model_and_output.add_argument('--source', choices=['auto', 'files', 'api'], default='auto',
								  help="where the input parameters come from: 'files' (the data files in data/), 'api' (downloaded: OMNI from "
									   "NASA SPDF, SuperMAG, F10.7 from DRAO; the Sci model needs a SuperMAG user name, see data_downloads.py), or "
									   "'auto' (default): the files if they are present and cover the times, else the downloads")
	model_and_output.add_argument('--save-members', action='store_true', help='also save the 24 individual members')
	model_and_output.add_argument('--noise-floor', type=float, default=0.1,
								  help="set |j| below this (uA/m^2) to 0 in the mean and members (default 0.1, AMPERE's noise level); 0 keeps the raw output")
	model_and_output.add_argument('--device', default=None, help="'cpu', 'cuda' or 'mps' (default: cuda if available, else cpu)")
	model_and_output.add_argument('--batch-size', type=int, default=64, help='input windows run at once (lower it if memory runs out)')
	model_and_output.add_argument('--quiet', action='store_true', help='no progress bars or status messages')

	figures = parser.add_argument_group('plots and video')
	figures.add_argument('--plot', metavar='FOLDER', help='save a PNG of the mean and spread for every time in FOLDER')
	figures.add_argument('--video', metavar='FILE', help='save an animation through all times (.mp4, or .gif); needs at least 2 times')
	figures.add_argument('--fps', type=int, default=10, help='video frames (predicted times) per second (default 10)')
	figures.add_argument('--vmax', type=float, default=None,
						 help='colour limit of the mean maps, uA/m^2 (default: 99.9th percentile of |mean| over all times)')
	figures.add_argument('--dpi', type=int, default=120, help='resolution of the plots and video (default 120)')
	arguments = parser.parse_args()

	ways_given = [bool(arguments.time), bool(arguments.start or arguments.end), bool(arguments.date), bool(arguments.timestamps_file)]
	if sum(ways_given) != 1:
		parser.error('give exactly one of --time, --start/--end, --date, --timestamps-file')
	if not (arguments.output or arguments.plot or arguments.video):
		parser.error('nothing to write: give --output, --plot and/or --video')
	show_progress = not arguments.quiet
	say = print if show_progress else (lambda *args, **kwargs: None)

	total_steps = 2 + bool(arguments.output) + bool(arguments.plot) + bool(arguments.video)
	start_time = time.time()
	step_number = 1

	# 1. Load the models
	if show_progress:
		print_step(step_number, total_steps, f'Loading the ACORN {arguments.model} ensemble', start_time)
	from ensemble_prediction import ACORNEnsemble																# imported here so --help answers at once
	acorn = ACORNEnsemble(arguments.model, device=arguments.device, verbose=show_progress)
	step_number += 1

	# 2. Predict
	if show_progress:
		print_step(step_number, total_steps, 'Predicting', start_time)
	result = acorn.predict(times=arguments.time, start=arguments.start, end=arguments.end, frequency_minutes=arguments.freq, date=arguments.date,
						   timestamps_file=arguments.timestamps_file, keep_members=arguments.save_members, batch_size=arguments.batch_size,
						   noise_floor=arguments.noise_floor if arguments.noise_floor > 0 else None, progress=show_progress,
						   source=arguments.source)
	step_number += 1

	# 3. Save the predictions
	if arguments.output:
		if show_progress:
			print_step(step_number, total_steps, 'Saving the predictions', start_time)
		saved_path = result.save(arguments.output)
		say(f'Saved {len(result)} map(s) to {saved_path}')
		step_number += 1

	# 4. Plots and video
	if arguments.plot or arguments.video:
		import matplotlib
		matplotlib.use('Agg')																	# draw to files; no window needed
		import plotting
	if arguments.plot:
		if show_progress:
			print_step(step_number, total_steps, f'Plotting {len(result)} map(s)', start_time)
		plot_folder = plotting.plot_all(result, arguments.plot, mean_limit=arguments.vmax, dpi=arguments.dpi, progress=show_progress)
		say(f'Saved {len(result)} PNG(s) to {plot_folder}/')
		step_number += 1
	if arguments.video:
		if show_progress:
			print_step(step_number, total_steps, f'Making the video ({len(result)} frames at {arguments.fps} per second)', start_time)
		if len(result) < 2:
			print('Skipping the video: it needs at least 2 predicted times.')
		else:
			video_path = plotting.make_video(result, arguments.video, fps=arguments.fps, mean_limit=arguments.vmax, dpi=arguments.dpi,
											 progress=show_progress)
			say(f'Saved the video to {video_path}')

	say(f'\nFinished in {time.time() - start_time:.0f} s.')
	if result.skipped:
		print(f'{len(result.skipped)} requested time(s) were not predicted (outside the data), e.g. {next(iter(result.skipped))}.')
	return 0


if __name__ == '__main__':
	sys.exit(main())
