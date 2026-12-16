"""
plotting.py
===========

Polar maps and videos of ACORN predictions.

    from inference import ACORNEnsemble
    from plotting import plot_time, plot_all, make_video

    result = ACORNEnsemble('sci').predict(start='2023-05-06 00:00', end='2023-05-06 12:00', freq='10min')
    plot_time(result, 0, 'first.png')                  # one figure: ensemble mean and spread
    plot_all(result, 'plots/')                         # one PNG per time
    make_video(result, 'storm.mp4', fps=10)            # an animation through the times (.mp4 or .gif)

Each frame shows the ensemble mean (red = upward current, blue = downward) and the ensemble spread on polar maps:
pole in the centre, 50 deg MLAT at the edge, noon at the top, midnight at the bottom, dawn (06 MLT) on the right.
All frames of one call share the same colour scales, so the frames can be compared.

Videos: .mp4 needs ffmpeg, either the imageio-ffmpeg package (in requirements.txt) or an ffmpeg on the PATH. If
neither is found, the video is written as an animated .gif instead (larger, but needs nothing extra).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use('Agg')                                  # draw to files; no window needed
import matplotlib.pyplot as plt                        # noqa: E402
import numpy as np                                     # noqa: E402
from matplotlib import animation                       # noqa: E402

try:
    from tqdm.auto import tqdm
except ImportError:                                    # progress bars are optional
    tqdm = None

LOWEST_MLAT_SHOWN = 50                                 # edge of the polar plots, deg MLAT


# =====================================================================================================================
# Colour scales
# =====================================================================================================================

def colour_limits(result, vmax: Optional[float] = None, spread_max: Optional[float] = None):
    """
    Shared colour limits for every frame: the 99.9th percentile of |mean| and of the spread over all times (so a single
    extreme cell does not wash out the rest), unless given.
    """
    if vmax is None:
        vmax = float(np.percentile(np.abs(result.mean), 99.9)) or 1.0
    if spread_max is None:
        spread_max = float(np.percentile(result.std, 99.9)) or 1.0
    return vmax, spread_max


# =====================================================================================================================
# One polar map
# =====================================================================================================================

def polar_panel(ax, grid: np.ndarray, cmap: str, vmin: float, vmax: float, title: str = ''):
    """
    Draw one (50, 24) map on a polar axis: row 0 (89 deg MLAT) at the centre, columns = MLT 0 ... 23 h.
    Returns the mesh (for a colour bar).
    """
    theta = np.linspace(0, 2 * np.pi, 25)               # MLT 0 ... 24 h -> 0 ... 2 pi (cell edges)
    radius = np.arange(51)                              # colatitude 1 ... 50 deg (cell edges; row 0 = 89 deg)
    ax.set_theta_zero_location('S')                     # midnight at the bottom, so noon at the top and dawn right
    mesh = ax.pcolormesh(theta, radius, grid, cmap=cmap, vmin=vmin, vmax=vmax, shading='flat')
    ax.set_ylim(0, 90 - LOWEST_MLAT_SHOWN)
    rings = np.arange(10, 90 - LOWEST_MLAT_SHOWN + 1, 10)
    ax.set_yticks(rings)
    ax.set_yticklabels([f'{90 - r}°' for r in rings], fontsize=7)
    ax.set_xticks(np.linspace(0, 2 * np.pi, 4, endpoint=False))
    ax.set_xticklabels(['00', '06', '12', '18'])
    ax.grid(alpha=0.4)
    if title:
        ax.set_title(title, fontsize=11, pad=10)
    return mesh


# =====================================================================================================================
# A frame: mean + spread
# =====================================================================================================================

def _figure(result, vmax, spread_max):
    """The two-panel figure (mean, spread) with colour bars; returns fig, the two meshes and the title text."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), subplot_kw={'projection': 'polar'})
    blank = np.zeros((50, 24))
    mean_mesh = polar_panel(axes[0], blank, 'bwr', -vmax, vmax, 'Ensemble mean')
    spread_mesh = polar_panel(axes[1], blank, 'Purples', 0, spread_max, 'Ensemble spread')
    fig.colorbar(mean_mesh, ax=axes[0], shrink=0.75, pad=0.1, label='current density (µA/m²), + upward')
    fig.colorbar(spread_mesh, ax=axes[1], shrink=0.75, pad=0.1, label='spread (µA/m²)')
    title = fig.suptitle('', fontsize=13)
    return fig, mean_mesh, spread_mesh, title


def _frame_title(result, i: int) -> str:
    text = f'ACORN {result.model.capitalize()} v2   {result.times[i]:%Y-%m-%d %H:%M} UT'
    missing = result.missing_fraction[i]
    if missing > 0:
        text += f'   (input window {missing:.0%} missing)'
    return text


def _update(result, i, mean_mesh, spread_mesh, title):
    mean_mesh.set_array(result.mean[i].ravel())
    spread_mesh.set_array(result.std[i].ravel())
    title.set_text(_frame_title(result, i))


def plot_time(result, i: int, path, vmax: Optional[float] = None, spread_max: Optional[float] = None, dpi: int = 120):
    """Save the mean and spread of the i-th predicted time to `path` (PNG). Returns the path."""
    vmax, spread_max = colour_limits(result, vmax, spread_max)
    fig, mean_mesh, spread_mesh, title = _figure(result, vmax, spread_max)
    _update(result, i, mean_mesh, spread_mesh, title)
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return Path(path)


def plot_all(result, folder, vmax: Optional[float] = None, spread_max: Optional[float] = None, dpi: int = 120,
             progress: bool = True) -> Path:
    """
    One PNG per predicted time in `folder` (created if needed), named acorn_<model>_YYYYMMDD_HHMM.png, all on the same
    colour scales. Returns the folder.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    vmax, spread_max = colour_limits(result, vmax, spread_max)
    fig, mean_mesh, spread_mesh, title = _figure(result, vmax, spread_max)
    steps = range(len(result))
    if progress and tqdm is not None:
        steps = tqdm(steps, desc='Plotting', unit='map')
    for i in steps:
        _update(result, i, mean_mesh, spread_mesh, title)
        fig.savefig(folder / f'acorn_{result.model}_{result.times[i]:%Y%m%d_%H%M}.png', dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return folder


# =====================================================================================================================
# Video
# =====================================================================================================================

def _ffmpeg_available() -> bool:
    """True if matplotlib can write .mp4: via imageio-ffmpeg's bundled binary, or an ffmpeg on the PATH."""
    try:
        import imageio_ffmpeg
        matplotlib.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
        return True
    except Exception:
        return shutil.which('ffmpeg') is not None


def make_video(result, path, fps: int = 10, vmax: Optional[float] = None, spread_max: Optional[float] = None,
               dpi: int = 100, progress: bool = True) -> Path:
    """
    Animate the mean and spread through all predicted times and save to `path` (.mp4 or .gif). Needs at least 2 times.

    fps: frames (predicted times) per second. With 2-minute predictions, fps=15 shows half an hour per second.
    If .mp4 is asked for but no ffmpeg is found, a .gif with the same name is written instead (with a message).
    Returns the path written.
    """
    if len(result) < 2:
        raise ValueError('A video needs at least 2 predicted times (use --start/--end, --date or a timestamps file).')
    path = Path(path)
    if path.suffix not in ('.mp4', '.gif'):
        path = path.with_name(path.name + '.mp4')
    if path.suffix == '.mp4' and not _ffmpeg_available():
        path = path.with_suffix('.gif')
        print(f'ffmpeg not found (pip install imageio-ffmpeg for .mp4); writing an animated GIF instead: {path}')
    writer = animation.FFMpegWriter(fps=fps, bitrate=2400) if path.suffix == '.mp4' else animation.PillowWriter(fps=fps)

    vmax, spread_max = colour_limits(result, vmax, spread_max)
    fig, mean_mesh, spread_mesh, title = _figure(result, vmax, spread_max)
    # .mp4 (H.264) needs an even number of pixels in each direction
    width, height = (2 * round(size * dpi / 2) / dpi for size in fig.get_size_inches())
    fig.set_size_inches(width, height)
    bar = tqdm(total=len(result), desc='Video', unit='frame') if progress and tqdm is not None else None
    with writer.saving(fig, str(path), dpi):
        for i in range(len(result)):
            _update(result, i, mean_mesh, spread_mesh, title)
            writer.grab_frame()
            if bar is not None:
                bar.update()
    if bar is not None:
        bar.close()
    plt.close(fig)
    return path
