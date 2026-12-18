"""
example_usage.py
================

A short tour of the Python interface: predict one time and a short range, look at the members, and plot the ensemble mean,
the spread and two members on polar maps.

	cd ACORN_v2
	python examples/example_usage.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))			# so the package modules import from examples/
from ensemble_prediction import ACORNEnsemble  # noqa: E402
from plotting import polar_panel  # noqa: E402

# Load the 24-member Sci ensemble (3 trained models x 8 members)
acorn = ACORNEnsemble('sci')

# One time: the main phase of the May 2023 storm
result = acorn.predict(times='2023-05-06 05:00')
print('mean map', result.mean.shape, '| members', result.members.shape)
print(f'strongest current in the ensemble mean: {np.abs(result.mean[0]).max():.2f} uA/m^2; '
	  f'largest spread: {result.std[0].max():.2f} uA/m^2; input window missing: {result.missing_fraction[0]:.0%}')

# A range: every 10 minutes for 6 hours, saved to a numpy file
storm = acorn.predict(start='2023-05-06 00:00', end='2023-05-06 06:00', frequency_minutes=10)
saved_path = storm.save('example_storm.npz')
print(f'saved {len(storm)} maps to {saved_path}')

# Plot the ensemble mean, the spread and two individual members on polar MLAT/MLT maps
colour_limit = np.abs(result.members[0]).max()
figure, axes = plt.subplots(1, 4, figsize=(17, 4.6), subplot_kw={'projection': 'polar'})
mean_mesh = polar_panel(axes[0], result.mean[0], 'bwr', -colour_limit, colour_limit, 'Ensemble mean')
spread_mesh = polar_panel(axes[1], result.std[0], 'Purples', 0, result.std[0].max(), 'Ensemble spread')
polar_panel(axes[2], result.members[0, 0], 'bwr', -colour_limit, colour_limit, 'Member 0')
polar_panel(axes[3], result.members[0, 12], 'bwr', -colour_limit, colour_limit, 'Member 12')
figure.colorbar(mean_mesh, ax=axes[[0, 2, 3]].tolist(), label='current density (µA/m²), + upward', shrink=0.7)
figure.colorbar(spread_mesh, ax=axes[1], label='spread (µA/m²)', shrink=0.7)
figure.suptitle(f'ACORN Sci v2, {result.times[0]:%Y-%m-%d %H:%M} UT')
figure.savefig('example_maps.png', dpi=130, bbox_inches='tight')
print('saved example_maps.png')
