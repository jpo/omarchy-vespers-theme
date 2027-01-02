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


def _arm(t):
    # Two linked bones pivot over the cloak. Wind up, release the ball
    # at the wrist, and keep following through after it leaves the hand.
    wind = smooth((t - 0.11) / 0.53)
    throw = smooth((t - 0.63) / 0.55)
    settle = 1 - smooth((t - 1.22) / 0.72)
    a = 1.23 + (1.08 * wind - 2.58 * throw) * settle
    b = -0.39 + (1.86 * wind - 2.42 * throw) * settle
    shoulder = np.float32((1171 + 6 * throw * settle, 320))
    elbow = shoulder + 24 * np.float32((cos(a), sin(a)))
    wrist = elbow + 27 * np.float32((cos(b), sin(b)))
    return shoulder, elbow, wrist


def throw_ball(frame, t):
    sleeve, elbow, hand = _arm(t)
    release = 0.97
    if t < 1.94:
        # Use the colour and grain of the page's cloak for the lifted sleeve.
        patch = frame[250:391, 1120:1246]
        sleeve_art = patch.copy()

        def brush(a, b, pigment, width):
            def at(p):
                return tuple(np.rint((p - [1120, 250]) * 16).astype(int))

            cv.line(sleeve_art, at(a), at(b), pigment, width, cv.LINE_AA, 4)

        for a, b, width in [(sleeve, elbow, 13), (elbow, hand, 10)]:
            brush(a, b, (20, 22, 24), width + 2)
            brush(a, b, (40, 53, 72), width - 1)
            brush(a - [0, 2], b - [0, 2], (62, 86, 110), width - 6)
            brush(a - [0, 4], b - [0, 4], (110, 144, 167), 1)
        brush(0.74 * hand + 0.26 * elbow, 0.82 * hand + 0.18 * elbow, (111, 137, 158), 9)
        brush(hand - [2, 0], hand + [2, 0], (114, 145, 172), 6)
        lit = cv.GaussianBlur(sleeve_art, (5, 5), 0.82)
        grain = patch.astype("f") - cv.GaussianBlur(patch, (5, 5), 1.36)
        cover = cv.GaussianBlur(np.float32(np.any(sleeve_art != patch, axis=2)), (5, 5), 0.74)
        factor = smooth(t / 0.25) * smooth((1.94 - t) / 0.35)
        patch[:] = np.clip(patch + (lit + grain * 0.42 - patch) * (factor * cover[:, :, None]), 0, 255)
    _chase(frame, t, release, hand if t < release else None)


def _chase(frame, t, release, hand):
    """The ball lands under the lifted boot, skips to the dog and rolls out."""
    if not 0 < t < 6.1:
        return
    rx, ry = _arm(release)[2]
    hops = [
        (release, rx, 437, 0),
        (2.14, 1566, 462, 108),
        (2.88, 1764, 450, 71),
        (3.41, 1870, 441, 30),
        (3.73, 1916, 438, 11),
        (4.14, 1950, 436, 4),
        (4.32, 1953, 436, 0),
        (6.1, 2178, 547, 0),
    ]
    for (start, x0, y0, _), (end, x1, y1, height) in itertools.pairwise(hops):
        if t <= end:
            break
    u = (t - start) / (end - start)
    u = max(0, u)
    altitude = 4 * height * u * (1 - u)
    if start == release:
        altitude += (437 - ry - 1) * (1 - u)
    if start == 4.32:
        u *= smooth(u * 7)
    x = x0 + (x1 - x0) * u
    ground = y0 + (y1 - y0) * u
    radius = 11 + (ground - 438) * 0.039
    y = ground - altitude - radius
    if hand is not None:
        x, y = hand - [0, 10]
        altitude = ground - y - radius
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
    composite(frame, x, y, cv.GaussianBlur(dye, (3, 3), 0.58), alpha * smooth(t / 0.24))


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
