"""
Helpers shared by the slide_graphics/ curve scripts (the Gaussian density
of L1_gaussian.py and the logistic function of L5_logistic_parameters.py):
colours sampled from a Crameri map and parameter values formatted for
legends and tick labels.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import cmcrameri.cm as cmc
import numpy as np


def sample_colormap(name: str, value_range: tuple, n_colors: int) -> list:
    """n_colors evenly spaced colours of the cmcrameri map `name`, from value_range[0] to value_range[1]."""
    colormap = getattr(cmc, name)
    return [colormap(v) for v in np.linspace(*value_range, n_colors)]


def format_value(value: float) -> str:
    """A parameter value for a label: 0.5, 2, -4 (no trailing .0), with a true minus sign."""
    return f"{value:g}".replace("-", "\N{MINUS SIGN}")
