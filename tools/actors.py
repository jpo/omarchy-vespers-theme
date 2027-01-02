"""Foreground props and the hands that set them moving.

Coordinates are relative to the last 500 rows of each painting.
"""

import itertools
from math import cos, pi, sin

import cv2 as cv
import numpy as np


def smooth(x):
    u = min(1.0, max(0.0, x))
    return u * u * (3 - 2 * u)


def composite(frame, cx, cy, color, opacity):
    h, w = opacity.shape
    x, y = round(cx) - w // 2, round(cy) - h // 2
    h = min(h, len(frame) - y)
    if h <= 0:
        return
    area = frame[y : y + h, x : x + w]
    area[:] = np.clip(area + (color[:h] - area) * opacity[:h, :, None], 0, 255).round()


def shade(frame, x, y, radius, strength):
    j, i = np.mgrid[-16:17, -68:69]
    matte = strength * np.exp(
        -(((i + round(x) - x) / radius) ** 2) - ((j + round(y) - y) / (0.24 * radius)) ** 2
    )
    composite(frame, x, y, np.zeros((*j.shape, 3)), matte)


def chase(frame, t):
    """A stitched leather ball bounces past the old man's walking sticks.

    It comes to rest just at the nose of the dog. His nudge sends it rolling
    towards the viewer and out through the bottom edge of the painting.
    """
    if t < 0.44 or t > 6.22:
        return
    hops = [
        (0.44, 1310, 545, 0),
        (1.43, 1599, 440, 165),
        (2.34, 1746, 439, 79),
        (3.09, 1823, 438, 32),
        (3.44, 1866, 438, 13),
        (3.67, 1888, 438, 5),
        (4.36, 1915, 436, 0),
        (4.88, 1915, 436, 0),
        (6.22, 2070, 544, 0),
    ]
    for (start, x0, y0, _), (end, x1, y1, height) in itertools.pairwise(hops):
        if t <= end:
            break
    u = (t - start) / (end - start)
    altitude = 4 * height * u * (1 - u)
    if end == 4.36:
        u = 1 - (1 - u) ** 2
    if start == 4.88:
        u *= smooth(u * 6)
    x = x0 + (x1 - x0) * u
    ground = y0 + (y1 - y0) * u
    radius = 11 + (ground - 438) * 0.039
    y = ground - altitude - radius
    shade(frame, x + altitude * 0.18, ground, 13 + 0.11 * altitude, 0.73 / (1 + altitude * 0.024))
    j, i = np.mgrid[-18:19, -18:19].astype(np.float32)
    i = (i + round(x) - x) / radius
    j = (j + round(y) - y) / radius
    z = np.sqrt(np.maximum(0, 1 - i * i - j * j))
    # Rotate two stitched seams with distance but keep the key light fixed.
    a = (x - 1500) / radius
    stripe = np.abs(i * cos(a) - z * sin(a) + 0.28 * j)
    light = np.clip(0.67 * z - 0.55 * j - 0.44 * i, 0, 1)
    weave = np.sin(20 * (i * cos(a) - z * sin(a)) + 12 * j) * 0.027
    dye = np.float32([23, 51, 166]) * (0.41 + 0.78 * light + weave)[..., None]
    dye += np.float32([86, 140, 86]) * (0.55 * np.exp(-((stripe / 0.075) ** 2)) + light**12)[..., None]
    alpha = np.clip((1 - i * i - j * j) * 4 + 0.5, 0, 1)
    composite(frame, x, y, cv.GaussianBlur(dye, (3, 3), 0.58), alpha)


def fetch(stage, t, angle):
    """Throw a small biscuit underhand, following the hound's moving jaw."""
    release, catch = 1.88, 2.64
    u = np.clip((t - release) / (catch - release), 0, 1)
    windup = smooth((t - 1.31) / 0.60) * 1.63
    mouth_x = 814 + 53 * cos(angle) + 12 * sin(angle)
    mouth_y = 427 + 53 * sin(angle) - 12 * cos(angle)
    x = (956 - 9 * cos(windup) - 23 * sin(windup)) * (1 - u) + mouth_x * u
    y = (424 + 23 * cos(windup) - 9 * sin(windup)) * (1 - u) + mouth_y * u - 4 * 67 * u * (1 - u)
    alpha = smooth((t - 1.31) / 0.3) * smooth((3.34 - t) / 0.58)
    if not alpha:
        return
    x, y = x - stage.origin[0], y - stage.origin[1]
    j, i = np.mgrid[-18:19, -18:19].astype(np.float32)
    a = pi * (2 * u - 0.08)
    p, q = i + round(x) - x, j + round(y) - y
    r = (p * cos(a) - q * sin(a)) / 11
    s = (p * sin(a) + q * cos(a)) / 6
    mask = np.clip((1 - r * r - s * s) * 2.8 + 0.5, 0, 1)
    grain = 0.048 * np.sin(16 * r + 5 * s)
    shade_factor = np.clip(
        0.62 + 0.45 * np.sqrt(np.clip(1 - s * s - r * r, 0, 1)) - 0.04 * q + grain, 0.26, 1.25
    )
    color = np.float32([94, 153, 196]) * shade_factor[..., None]
    mask = cv.GaussianBlur(mask, (3, 3), 0.7)
    composite(stage.canvas, x, y, color, mask * alpha)


def leaf(art):
    # The sunlit pier lends its mottled ivory to the folded parchment.
    paper = art[54:154, 634:704].astype(np.float32)
    paper[5:95, 4:66] *= 0.68
    paper[7:93, 6:64] /= 0.68
    return cv.GaussianBlur(paper, (3, 3), 0.7)


def parchment(frame, paper, t, weight):
    """A gust lifts a loose sheet from the priest to the pointing woman."""
    if t < 1.44 or t > 5.62:
        return
    u = smooth((t - 1.64) / 3.03)
    furl = smooth((t - 1.44) / 0.76) * smooth((5.62 - t) / 0.9)
    x = 816 + 365 * u + 8 * smooth((t - 4.7) / 0.8)
    y = 284 - 44 * u - 157 * sin(pi * u) + 52 * sin(2 * pi * u) + 23 * smooth((t - 4.65) / 0.9)
    shade(frame, x + 14, 400 - 25 * u, 27, 0.17 * weight * furl)
    # Project the two curled halves of the sheet about the crease. The
    # pitch passes close to edge-on as the leaf turns over in the draft.
    j, i = np.mgrid[-54:55, -54:55].astype(np.float32)
    p, q = i + round(x) - x, j + round(y) - y
    a = 0.28 + u * 2 * pi + 0.49 * sin(4 * pi * u)
    roll = cos(3 * pi * u + 0.35)
    width = 22 * (0.33 + 0.67 * furl)
    height = 31 * (0.13 + 0.87 * abs(roll)) * (0.14 + 0.86 * furl)
    r = (p * cos(a) - q * sin(a)) / width
    s = (p * sin(a) + q * cos(a) - 6 * furl * np.sin(2.9 * r + u * 10)) / height
    texture = cv.remap(
        paper, (r + 1) * 34, (s + 1) * 49, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    )
    texture *= ((0.85 + 0.15 * roll) - 0.17 * np.cos(2.9 * r + u * 10))[..., None]
    mask = np.clip((1 - np.abs(r)) * width + 0.45, 0, 1) * np.clip(
        (1 - np.abs(s)) * height + 0.45, 0, 1
    )
    composite(frame, x, y, texture, cv.GaussianBlur(mask, (5, 5), 0.79) * weight * smooth(furl * 4))
