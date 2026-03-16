from __future__ import annotations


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
    return tuple(value / 255.0 for value in rgb_tuple)