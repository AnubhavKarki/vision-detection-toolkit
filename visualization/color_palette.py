"""
EcoVision color palette for waste detection classes.

Classes: bin, trash, hand, trash_arm, not_bin, not_trash, not_hand.
"""

from __future__ import annotations


# EcoVision colour palette from the original notebook
DEFAULT_COLOR_PALETTE = {
    "bin": (0, 0, 224),
    "not_bin": (255, 80, 80),
    "hand": (148, 0, 211),
    "not_hand": (255, 80, 80),
    "trash": (0, 255, 0),
    "not_trash": (255, 80, 80),
    "trash_arm": (255, 140, 0),
}


def normalize_rgb(rgb_tuple: tuple[int, int, int]) -> tuple[float, float, float]:
    """Convert RGB (0-255) to normalized (0-1) for matplotlib."""
    return tuple(value / 255.0 for value in rgb_tuple)