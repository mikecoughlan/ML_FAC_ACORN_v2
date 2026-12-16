"""
run_acorn.py
============

Command-line front end to the ACORN v2 ensemble. Predicts field-aligned current maps for the times you ask for, saves
them to a compressed numpy file (.npz), and optionally plots each time and/or makes a video of the whole range.

Examples
--------
    # one time
    python run_acorn.py --time "2023-05-06 05:00" --output may6.npz

    # several single times
    python run_acorn.py --time "2023-05-06 05:00" "2023-05-06 12:00" --output two_times.npz

    # every 10 minutes through a range (start and end included), with a PNG per time and a video
    python run_acorn.py --start "2023-05-05 00:00" --end "2023-05-09 00:00" --freq 10min --output storm.npz \\
        --plot storm_plots --video storm.mp4

    # every 2 minutes (AMPERE's cadence) through one UT day, with the operational model
    python run_acorn.py --date 2023-05-06 --model op --output may6_op.npz

    # times listed in a file (one per line), keeping all 24 members
    python run_acorn.py --timestamps-file examples/example_timestamps.txt --save-members --output listed.npz

    # only a video, no data file
    python run_acorn.py --date 2023-05-06 --freq 4min --video may6.mp4 --fps 15

What is saved
-------------
    mean               (time, mlat, mlt)          ensemble-mean current density, uA/m^2 (the forecast)
    std                (time, mlat, mlt)          ensemble spread, uA/m^2 (the forecast uncertainty)
    members            (time, member, mlat, mlt)  the 24 members (only with --save-members)
    missing_fraction   (time,)                    fraction of each 6-hour input window with a driver missing
    driver_missing_fraction (time, driver)        the same per driver
Read it with inference.load_prediction(path), or as a dict: dict(numpy.load(path)).
mlat runs 89 ... 40 deg, mlt 0 ... 23 h. Positive = upward current (out of the ionosphere), as AMPERE j_r.
|j| < 0.1 uA/m^2 is set to 0 in mean and members by default (--noise-floor 0 keeps the raw output).

Plots and videos show the ensemble mean and spread on polar maps (noon at the top, dawn on the right, 50-90 deg MLAT),
all on the same colour scales (see plotting.py).
"""

import argparse
import sys
import time


def step(number: int, total: int, text: str, began: float) -> None:
    """A status line: [2/4] Predicting ...   (12 s elapsed)"""
    print(f'\n[{number}/{total}] {text}   ({time.time() - began:.0f} s elapsed)', flush=True)


def main():
    parser = argparse.ArgumentParser(
        description='Run the ACORN v2 field-aligned current ensemble (24 members) for given times.',
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split('Examples')[1].split('What is saved')[0])

    when = parser.add_argument_group('which times (give exactly one way)')
    when.add_argument('--time', nargs='+', help='one or more times, e.g. "2023-05-06 05:00"')
    when.add_argument('--start', help='start of a range (with --end)')
    when.add_argument('--end', help='end of a range, included (with --start)')
    when.add_argument('--date', help='a whole UT day, e.g. 2023-05-06')
    when.add_argument('--timestamps-file', help='a text/CSV file with one time per line (first column)')
    when.add_argument('--freq', default='2min', help='spacing for --start/--end and --date (default 2min, AMPERE\'s cadence)')

    what = parser.add_argument_group('model and output')
    what.add_argument('--model', choices=['sci', 'op'], default='sci',
                      help="'sci' (default; uses SuperMAG and SYM-H/ASY-H) or 'op' (solar wind, IMF and F10.7 only)")
    what.add_argument('--output', '-o', help='output data file (.npz; the suffix is added if missing). '
                                             'Optional if --plot or --video is given')
    what.add_argument('--save-members', action='store_true', help='also save the 24 individual members')
    what.add_argument('--noise-floor', type=float, default=0.1,
                      help='set |j| below this (uA/m^2) to 0 in the mean and members (default 0.1, AMPERE\'s noise level, '
                           'as in the published evaluation); 0 keeps the raw network output')
    what.add_argument('--device', default=None, help="'cpu', 'cuda' or 'mps' (default: cuda if available, else cpu)")
    what.add_argument('--batch-size', type=int, default=64, help='input windows run at once (lower it if memory runs out)')
    what.add_argument('--quiet', action='store_true', help='no progress bars or status messages')

    figures = parser.add_argument_group('plots and video')
    figures.add_argument('--plot', metavar='FOLDER', help='save a PNG of the mean and spread for every time in FOLDER')
    figures.add_argument('--video', metavar='FILE', help='save an animation through all times (.mp4, or .gif); '
                                                         'needs at least 2 times')
    figures.add_argument('--fps', type=int, default=10, help='video frames (= predicted times) per second (default 10)')
    figures.add_argument('--vmax', type=float, default=None,
                         help='colour limit of the mean maps, uA/m^2 (default: 99.9th percentile of |mean| over all times)')
    figures.add_argument('--dpi', type=int, default=120, help='resolution of the plots and video (default 120)')
    args = parser.parse_args()

    if sum([bool(args.time), bool(args.start or args.end), bool(args.date), bool(args.timestamps_file)]) != 1:
        parser.error('give exactly one of --time, --start/--end, --date, --timestamps-file')
    if not (args.output or args.plot or args.video):
        parser.error('nothing to write: give --output, --plot and/or --video')
    progress = not args.quiet
    say = print if progress else (lambda *a, **k: None)

    total = 2 + bool(args.output) + bool(args.plot) + bool(args.video)
    began = time.time()
    n = 1

    # ---- 1. load the models ----
    if progress:
        step(n, total, f'Loading the ACORN {args.model} ensemble', began)
    from inference import ACORNEnsemble                  # imported here so --help is instant
    acorn = ACORNEnsemble(args.model, device=args.device, verbose=progress)
    n += 1

    # ---- 2. predict ----
    if progress:
        step(n, total, 'Predicting', began)
    result = acorn.predict(times=args.time, start=args.start, end=args.end, freq=args.freq, date=args.date,
                           timestamps_file=args.timestamps_file, keep_members=args.save_members,
                           batch_size=args.batch_size, noise_floor=args.noise_floor if args.noise_floor > 0 else None,
                           progress=progress)
    n += 1

    # ---- 3. save the data ----
    if args.output:
        if progress:
            step(n, total, 'Saving the predictions', began)
        path = result.save(args.output)
        say(f'Saved {len(result)} map(s) to {path}')
        n += 1

    # ---- 4. plots / video ----
    if args.plot or args.video:
        import plotting
    if args.plot:
        if progress:
            step(n, total, f'Plotting {len(result)} map(s)', began)
        folder = plotting.plot_all(result, args.plot, vmax=args.vmax, dpi=args.dpi, progress=progress)
        say(f'Saved {len(result)} PNG(s) to {folder}/')
        n += 1
    if args.video:
        if progress:
            step(n, total, f'Making the video ({len(result)} frames at {args.fps} per second)', began)
        if len(result) < 2:
            print('Skipping the video: it needs at least 2 predicted times.')
        else:
            video = plotting.make_video(result, args.video, fps=args.fps, vmax=args.vmax, dpi=args.dpi,
                                        progress=progress)
            say(f'Saved the video to {video}')

    say(f'\nFinished in {time.time() - began:.0f} s.')
    if result.skipped:
        print(f'{len(result.skipped)} requested time(s) were not predicted (outside the driver data), '
              f'e.g. {next(iter(result.skipped))}.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
