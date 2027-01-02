"""The lamplighter's taper and reflected fire in Vesper Chandeliers."""

from math import sin

import cv2 as cv
import numpy as np
from fire import ease


def taper(frame, t, weight):
    """The wax taper swings up from the lamplighter's grasp to the first wick."""
    active = ease((t - 0.12) / 0.5) * (1 - ease((t - 2.36) / 0.92))
    if not active:
        return
    # The man's high hand is pinned to the shoulder turn in figures.lamplighter.
    reach = ease((t + 0.8) / 2.7) * ease((4.5 - t) / 2.6)
    angle = -0.105 * reach
    gx = 1261 + 106 * angle
    gy = 1154 - 13 * angle
    turn = ease((t - 0.27) / 1.42) * ease((3.38 - t) / 1.53)
    theta = -0.48 + 0.58 * turn
    tx = gx + 126 * sin(theta)
    ty = gy - 126 * np.cos(theta)
    region = frame[928:1260, 1100:1420]
    paint = region.copy()

    def point(d):
        return (round(16 * (gx + d * sin(theta) - 1100)), round(16 * (gy - d * np.cos(theta) - 928)))

    for a, b, w, color in [
        (-32, 119, 4, (21, 32, 39)),
        (3, 118, 1, (73, 115, 147)),
        (113, 121, 4, (51, 102, 167)),
        (121, 126, 2, (124, 169, 206)),
    ]:
        cv.line(paint, point(a), point(b), color, w, cv.LINE_AA, 4)
    # Painted knuckles wrap around the shaft, obscuring its centre.
    for d in (-2, 1, 4):
        cv.ellipse(paint, point(d), (70, 25), theta * 57.3, 0, 360, (42, 65, 94), -1, cv.LINE_AA, 4)
    cv.addWeighted(paint, active, region, 1 - active, 0, dst=region)
    y, x = np.indices(region.shape[:2], "f")
    dx = x + 1100 - tx
    dy = y + 928 - ty + 3
    tip = np.exp(-((dx / 2.7) ** 2) - (dy / 5.8) ** 2)
    aureole = np.exp(-(dx * dx + dy * dy) / 341)
    light = tip[:, :, None] * np.float32([202, 241, 255]) + aureole[:, :, None] * np.float32(
        [28, 91, 151]
    )
    # Pool of reflected fire on the face and sleeve as he leans forwards.
    light += np.exp(-(((x - 172) / 30) ** 2) - ((y - 235) / 28) ** 2)[:, :, None] * np.float32(
        [9, 25, 49]
    )
    cv.addWeighted(region, 1, light, active, 0, dst=region, dtype=cv.CV_8U)
