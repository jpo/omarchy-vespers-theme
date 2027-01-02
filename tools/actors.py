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


def leaf(art):
    """An invitation to vespers in brown ink on the pier's warm ivory."""
    paper = cv.resize(art[54:154, 634:704], (320, 448)).astype("f")
    paper += np.random.default_rng(8).normal(0, 5, (448, 320, 1))
    umber, red, gold = (43, 51, 74), (30, 47, 130), (78, 155, 218)
    for border, dye in [(15, gold), (19, umber)]:
        cv.rectangle(paper, (border, border), (319 - border, 447 - border), dye, 1)
    for x, y in [(19, 19), (300, 19), (19, 428), (300, 428)]:
        cv.fillPoly(paper, [np.int32([(x - 6, y), (x, y + 6), (x + 6, y), (x, y - 6)])], red)
    # A small lettered front and an unmarked reverse. Let the writing
    # show through slightly on the thin side when lit from behind.
    paper = np.clip(paper, 0, 255).astype("uint8")
    back = paper.copy()
    import quill

    lines = [
        (43, 88, "Ad vesperas", 232),
        (38, 161, "Amica carissima,", 237),
        (49, 211, "Veni ad templum", 223),
        (41, 250, "sub vesperum.", 201),
        (44, 291, "Te exspectabo.", 210),
        (144, 368, "Vale", 76),
    ]
    for x, y, text, width in lines:
        quill.write(paper, text, x, y, width, red if y == 88 else umber)
    # Quill flourish beneath the salutation and wax seal at the foot.
    for k in [-1, 1]:
        cv.ellipse(paper, (160 + 37 * k, 110), (38, 4), k * 4, 0, 360, red, 1)
    for radius, dye in [(30, umber), (28, red), (23, (42, 69, 181)), (20, red)]:
        cv.circle(paper, (84, 359), radius, dye, -1)
    quill.write(paper, "V", 75, 370, 19, gold)
    back = cv.addWeighted(back, 0.89, paper, 0.11, 0)
    return cv.GaussianBlur(paper, (5, 5), 0.89).astype("f"), back.astype("f")


def catch(t):
    """Shared shoulder angle and wrist displacement at the catch."""
    reach = smooth((t - 3.47) / 0.84)
    pull = smooth((t - 4.48) / 0.87)
    tuck = smooth((t - 5.78) / 0.69)
    return 0.64 * reach - 0.83 * pull - 0.62 * tuck + smooth((t - 6.1) / 0.56) * 0.81


def parchment(frame, paper, t, weight):
    """Turn the letter in the light, curl its free edge, then take hold."""
    if not 1.11 < t < 6.44:
        return
    # Coordinates at the corners of the flight. Scale and rotation change
    # continuously with the projected depth on the way past the viewer.
    keys = np.float32(
        [
            # time, x, y from lower 500 rows, half height, roll, pitch
            (1.11, 814, 293, 6, -0.18, 1.22),
            (1.49, 803, 273, 26, -0.55, 0.85),
            (1.74, 788, 245, 32, -0.32, 0.4),
            (2.08, 756, 152, 40, 0.68, 1.94),
            (2.39, 717, 103, 51, 0.95, 3.23),
            (2.73, 802, 47, 68, 0.46, 4.54),
            (3.05, 927, -49, 119, -0.16, 5.71),
            (3.36, 1115, -121, 164, -0.21, 6.19),
            (3.59, 1289, -112, 148, 0.12, 6.5),
            (3.94, 1408, -27, 96, -0.42, 8.05),
            (4.22, 1304, 78, 51, -0.87, 9.32),
            (4.56, 1168, 207, 31, -0.19, 11.74),
            (4.84, 1166, 213, 28, 0.12, 12.6),
        ]
    )
    index = np.clip(np.searchsorted(keys[:, 0], t) - 1, 0, len(keys) - 2)
    a, b = keys[index : index + 2]
    u = np.clip((t - a[0]) / (b[0] - a[0]), 0, 1)
    # Cubic interpolation through each timed mark, with tangent vectors
    # in seconds so the sheet does not halt at the top of its arc.
    lo, hi = keys[max(0, index - 1)], keys[min(len(keys) - 1, index + 2)]
    m = (b - lo) / (b[0] - lo[0]) * (b[0] - a[0])
    n = (hi - a) / (hi[0] - a[0]) * (b[0] - a[0])
    _, x, y, r, angle, pitch = a + (b - a) * smooth(u) + u * (1 - u) * ((1 - u) * m - u * n)
    caught = smooth((t - 4.33) / 0.31)
    tuck = smooth((t - 5.78) / 0.66)
    arm = catch(t)
    # Keep the upper right corner in the outstretched hand as she
    # draws it down, reads and puts it away.
    angle = angle * (1 - caught) + caught * (arm * 0.74 - 0.24)
    pitch = pitch * (1 - caught) + caught * (4 * pi - 0.62 - 0.6 * tuck)
    r *= 1 - 0.84 * tuck
    hand_x = 1246 - 66 * cos(arm) - 11 * sin(arm)
    hand_y = 256 - 66 * sin(arm) + 11 * cos(arm)
    x += (hand_x - r * (0.64 * cos(angle) + 0.44 * sin(angle)) - x) * caught
    y += (hand_y + r * (0.44 * cos(angle) - 0.64 * sin(angle)) - y) * caught
    y += 940
    shade(frame, x + 22, 1359 + min(46, r * 0.46), min(55, 18 + 0.27 * r), 0.15 * weight)
    # Invert the projected flexible page. Its two edges carry different
    # curl and the turn through edge-on exposes the back of the sheet.
    span = int(1.65 * r) + 4
    j, i = np.mgrid[-span : span + 1, -span : span + 1].astype(np.float32)
    p, q = i + round(x) - x, j + round(y) - y
    u = (p * cos(angle) + q * sin(angle)) / (r * 0.714)
    v = (-p * sin(angle) + q * cos(angle)) / r
    curl = sin(t * 5) * u + np.cos(u * 3.4 - t * 6) * 0.3
    facing = cos(pitch)
    v = (v - 0.115 * curl) / max(0.045, abs(facing))
    u += 0.08 * np.sin(v * 3 + 4 * t) * sin(pitch)
    side = 0 if facing > 0 else 1
    # Prefilter the ink and seal as the paper recedes toward her hand.
    size = max(12, round(1.67 * r)), max(8, round(2.37 * r * abs(facing)))
    texture = cv.remap(
        cv.resize(paper[side], size, interpolation=cv.INTER_AREA),
        (size[0] - 1) * 0.5 * (1 + u),
        (size[1] - 1) * 0.5 * (1 + (1 - 2 * side) * v),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    texture *= ((0.78 + 0.21 * facing) + 0.095 * np.sin(3.4 * u - t * 6) - 0.07 * v)[:, :, None]
    opacity = np.clip((1 - abs(u)) * r, 0, 1) * np.clip((1 - abs(v)) * r * abs(facing), 0, 1)
    opacity *= smooth((t - 1.11) / 0.19) * (1 - tuck)
    composite(frame, x, y, texture, cv.GaussianBlur(opacity, (5, 5), 0.97))
