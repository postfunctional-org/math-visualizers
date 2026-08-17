"""Example of a hand-written function to feed `pretty_graph.py --func`.

    python3 pretty_graph.py --func example_function.py:swirl -m map -c candy \
        --range auto -d -3 3 --ss 2 -o swirl.png

A function may take just (x, y), or name any of the variables the renderer
offers: x, y, r (distance from center), theta (angle from center), w, h,
cx, cy.  Return one array for a scalar field, or a (3, H, W) array for RGB.
"""

import numpy as np


def f(x, y):
    """The default name --func looks for when you don't give one."""
    return x + y


def swirl(r, theta):
    """Arms that wind tighter toward the middle."""
    return np.sin(5 * theta + 6 / (r + 0.15))


def checkers(x, y, squares=16):
    """Hard-edged checkerboard in pixel or math coordinates."""
    return 255.0 * ((np.floor(x * squares) + np.floor(y * squares)) % 2)


def rgb_rings(x, y):
    """Three channels at once: concentric rings at three different periods."""
    d = np.hypot(x, y)
    return np.stack([
        127 + 127 * np.sin(d * 9.0),
        127 + 127 * np.sin(d * 11.0),
        127 + 127 * np.sin(d * 13.0),
    ])
