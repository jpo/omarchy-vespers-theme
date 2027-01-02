"""The passing shower in Vesper Cloister. Coordinates on a 960 × 540 study."""

from math import sin

import cv2 as cv
import numpy as np
from fire import ease

OPENINGS = [
    [
        (45, 108),
        (53, 104),
        (53, 97),
        (59, 93),
        (60, 80),
        (56, 75),
        (66, 72),
        (66, 67),
        (71, 66),
        (71, 59),
        (55, 47),
        (59, 38),
        (66, 30),
        (79, 38),
        (93, 56),
        (103, 73),
        (114, 102),
        (119, 132),
        (120, 150),
        (105, 150),
        (106, 155),
        (116, 168),
        (116, 171),
        (112, 173),
        (116, 187),
        (125, 194),
        (127, 212),
        (126, 424),
        (112, 449),
        (110, 460),
        (46, 470),
    ],
    [
        (171, 208),
        (174, 193),
        (183, 191),
        (184, 180),
        (180, 176),
        (190, 166),
        (190, 161),
        (179, 153),
        (181, 131),
        (185, 114),
        (190, 105),
        (198, 113),
        (204, 124),
        (211, 147),
        (215, 187),
        (208, 196),
        (218, 235),
        (219, 416),
        (210, 437),
        (182, 444),
        (171, 425),
    ],
    [
        (316, 254),
        (320, 241),
        (317, 233),
        (324, 211),
        (330, 239),
        (324, 246),
        (331, 279),
        (331, 404),
        (323, 417),
        (316, 406),
    ],
    [(357, 288), (360, 268), (365, 275), (367, 398), (358, 405)],
    [(385, 302), (389, 286), (392, 394), (386, 398)],
    [(406, 321), (410, 314), (411, 387), (407, 393)],
]
AISLE = [(245, 539), (452, 406), (546, 406), (773, 539)]


def mask(shape, polys, soft):
    m = np.zeros(shape, "f")
    cv.fillPoly(m, [np.int32(p) for p in polys], 1)
    return cv.GaussianBlur(m, (0, 0), soft)


def rain(rng):
    # Each sheet has its own terminal velocity and shutter streak.
    # Wrapping both axes keeps a droplet coherent until it reaches a sill.
    sheets = []
    for n, length, travel, wind in [(3500, 11, 552, 104), (1320, 24, 1056, 244), (350, 42, 1590, 418)]:
        tile = np.zeros((1600, 1024), "uint8")
        for x, y, alpha in rng.integers([0, 0, 30], [1024, 1600, 181], size=(n, 3)):
            cv.line(
                tile, (x, y), (x + round(length * wind / travel), y + length), int(alpha), 1, cv.LINE_AA
            )
        sheets.append((cv.GaussianBlur(tile, (5, 5), length / 47), travel, wind))
    area = np.s_[:1280, :1120]
    air = mask((540, 960), OPENINGS, 0.68)
    yard = cv.resize(air[:480, :420], (1120, 1280))
    # Drop impacts on the two nearest coping stones.
    hits = rng.uniform([0, 0, 0], [1, 4.4, 1], size=(180, 3))

    def draw(frame, t, power):
        if power <= 0:
            return
        field = np.zeros(yard.shape, "f")
        for tile, speed, wind in sheets:
            drift = t + 0.09 * sin(t * 2.7)
            mat = np.float32([[1, 0, drift * wind], [0, 1, t * speed]])
            field += cv.warpAffine(tile, mat, (1120, 1280), borderMode=cv.BORDER_WRAP)
        field = (field * 0.74 + 20) * yard
        for p, start, depth in hits:
            age = (t - start) / 0.24
            if not 0 < age < 1:
                continue
            x = 56 + 52 * p if depth < 0.66 else 185 + 24 * p
            y = 482 - 0.21 * x + depth * 8
            point = (round(x * 8 / 3), round(y * 8 / 3))
            size = round(1 + age * 14)
            cv.ellipse(field, point, (size, max(1, size // 5)), -11, 0, 360, 135 * (1 - age), 1)
            for side in (-1, 1):
                pos = (point[0] + side * size, point[1] - round(46 * age * (1 - age)))
                cv.circle(field, pos, 1, 154 * (1 - age), -1)
        patch = frame[area]
        cv.addWeighted(
            patch,
            1,
            field[:, :, None] * np.float32([1, 0.93, 0.81]),
            power,
            0,
            dst=patch,
            dtype=cv.CV_8U,
        )

    return draw, air


def prepare(base):
    rng = np.random.default_rng(322)
    draw, air = rain(rng)
    y, x = np.indices(air.shape, "f")
    stone = cv.resize(base[:, :, 1], (960, 540), interpolation=cv.INTER_AREA).astype("f")
    floor = mask(air.shape, [AISLE], 1.35)
    grain = np.clip(0.74 + (stone - cv.GaussianBlur(stone, (0, 0), 3)) * 0.009, 0.24, 1.1)
    # The negative space between each pair of columns is projected first
    # into the mist, then in perspective across the floor.
    seed = rng.normal(0, 1, 750).astype("f")
    blur = cv.GaussianBlur(seed, (1, 33), 4).ravel()
    bands = np.interp(
        np.arange(750),
        [0, 82, 95, 146, 154, 202, 222, 261, 273, 285, 290, 315, 326, 348, 365, 749],
        [0, 0, 0.72, 0.97, 0, 0, 1, 1, 0.12, 0.14, 1, 0.93, 0.2, 0.8, 0, 0],
    ).astype("f") * (1 + 0.63 * blur)
    ground = np.s_[402:, 230:786]
    v = y[ground] - 402
    u = x[ground]
    # Roughness varies with the actual marble. Narrow broken highlights
    # elongate from the base of each lamp in the wet, low-angle view.
    rough = cv.GaussianBlur(rng.normal(0, 1, u.shape).astype("f"), (9, 3), 1.6, sigmaY=0.54)
    sheen = floor[ground] * np.clip(0.54 + rough + 0.005 * (stone[ground] - 88), 0.11, 1)
    reflections = []
    for cx, cy, width, at in [
        (561, 439, 3, 4.04),
        (578, 454, 4, 3.44),
        (602, 481, 7, 2.82),
        (650, 520, 10, 2.18),
        (717, 554, 19, 1.54),
    ]:
        z = (v + 402 - cy) / width
        dist = (u - cx + 3 * rough - 0.19 * z * width) / width
        reflections.append((at, np.exp(-0.55 * dist**2 - 0.029 * z**2) * sheen))

    def move(frame, t, weight):
        storm = ease(t / 0.86) * ease((4.54 - t) / 1.66)
        sun = ease((t - 2.89) / 1.88) * ease((6.78 - t) / 1.52)
        draw(frame, t, storm)
        if not (storm or sun):
            return
        field = air[:, :, None] * (np.float32([18, 10, 1]) * storm + np.float32([35, 56, 78]) * sun)
        if sun:
            # Light enters from the courtyard. The fronts of the nearer
            # piers eclipse it, with much softer shadows in distant haze.
            q = x - 0.94 * (y - 116) + 35 - 56 * ease((t - 3) / 2.8)
            sample = cv.remap(bands[None, :], np.clip(q, 0, 749), np.zeros_like(q), cv.INTER_LINEAR)
            rays = cv.GaussianBlur(sample, (0, 0), 2.5)
            rays *= (
                np.clip((x - 291) / 184, 0, 1)
                * np.clip((y - 116) / 163, 0, 1)
                * np.clip((792 - x) / 168, 0, 1)
            )
            rays *= np.clip((502 - y) / 98, 0, 1)
            footprint = (u - 408 - 0.87 * v) / (1 + v * 0.008) * 3.84 + 174 - 64 * ease((t - 3) / 2.8)
            pattern = cv.remap(bands[None, :], footprint, np.zeros_like(u), cv.INTER_LINEAR)
            rays[ground] += cv.GaussianBlur(pattern, (0, 0), 4.2) * sheen * 1.18
            field += (rays * grain * sun)[:, :, None] * np.float32([43, 74, 109])
        wet = ease(t / 1.6) * ease((6.8 - t) / 1.71)
        for at, light in reflections:
            field[ground] += light[:, :, None] * np.float32([62, 135, 211]) * wet * ease((t - at) / 0.43)
        cv.add(frame, cv.resize(field, (2560, 1440)), dst=frame, dtype=cv.CV_8U)

    return move
