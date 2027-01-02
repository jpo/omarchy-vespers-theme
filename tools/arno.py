"""Light reflected beneath the bridges and along the Lungarno."""

import cv2 as cv
import numpy as np
from city import river_time

# Native pixels in the lower 576 rows. Trace the arch openings and bank
# separately so piers, rooflines and trees remain in the foreground.
_WATER = [
    [
        (76, 78),
        (86, 72),
        (112, 68),
        (130, 69),
        (142, 75),
        (149, 85),
        (149, 94),
        (164, 101),
        (172, 93),
        (168, 81),
        (177, 74),
        (194, 67),
        (217, 65),
        (237, 69),
        (249, 80),
        (247, 91),
        (258, 101),
        (267, 91),
        (269, 79),
        (279, 72),
        (296, 66),
        (318, 67),
        (351, 79),
        (334, 96),
        (371, 119),
        (555, 161),
        (503, 172),
        (472, 164),
        (369, 166),
        (349, 161),
        (276, 179),
        (273, 142),
        (279, 138),
        (251, 124),
        (225, 137),
        (229, 153),
        (182, 156),
        (158, 163),
        (116, 154),
        (116, 141),
        (79, 127),
    ],
    [(511, 194), (544, 181), (544, 187), (525, 196)],
    [(550, 175), (619, 185), (619, 200), (572, 192), (568, 185), (564, 191), (549, 183)],
    [(614, 209), (646, 216), (651, 271), (610, 272)],
    [
        (655, 191),
        (677, 181),
        (703, 180),
        (736, 188),
        (736, 205),
        (770, 215),
        (864, 232),
        (1067, 261),
        (1309, 290),
        (1613, 332),
        (1904, 384),
        (2228, 434),
        (2560, 482),
        (2560, 576),
        (2148, 576),
        (2027, 512),
        (1952, 513),
        (1885, 504),
        (1885, 491),
        (1823, 475),
        (1802, 459),
        (1802, 436),
        (1783, 435),
        (1783, 412),
        (1727, 404),
        (1727, 428),
        (1707, 432),
        (1684, 428),
        (1684, 406),
        (1632, 398),
        (1630, 417),
        (1599, 411),
        (1599, 384),
        (1538, 369),
        (1482, 403),
        (1482, 379),
        (1476, 374),
        (1471, 380),
        (1472, 403),
        (1441, 396),
        (1373, 406),
        (1341, 402),
        (1341, 356),
        (1170, 326),
        (1162, 314),
        (1156, 321),
        (1121, 318),
        (1094, 303),
        (1081, 245),
        (1066, 307),
        (1035, 302),
        (978, 296),
        (941, 316),
        (903, 310),
        (884, 276),
        (806, 267),
        (768, 275),
        (742, 254),
        (720, 250),
        (698, 190),
        (674, 244),
        (653, 233),
    ],
]


def prepare(base):
    top = 864
    mask = np.zeros(base[top:].shape[:2], np.uint8)
    for bank in _WATER:
        cv.fillPoly(mask, [np.asarray(bank, np.int32)], 255)
    # A soft key picks out water between the dark twigs of the near bank.
    # Keep this matte fixed so ripples never make the branches shimmer.
    luma = cv.cvtColor(base[top:], cv.COLOR_BGR2GRAY).astype(np.float32)
    edge = cv.GaussianBlur(mask, (7, 7), 1.2).astype(np.float32) / 255
    matte = edge * np.clip((luma - 24) / 35, 0, 1)
    y, x = np.nonzero(matte)
    alpha = matte[y, x, None]
    # Suppress the vertical reflections completely before the lamps come
    # on. Retain fine ripples from the painting in the unlit water.
    detail = luma - cv.GaussianBlur(luma, (1, 11), 2)
    ripples = cv.GaussianBlur(detail, (23, 1), 4)
    # Mix in the neighbouring strokes so no vertical ribbon remains.
    grain = (ripples + np.roll(ripples, 39, axis=1) + np.roll(ripples, -75, axis=1)) / 3
    shade = np.clip(0.022 * y[:, None] - 4, -3, 6).astype(np.float32)
    cool = np.array([28, 24, 21], np.float32) - shade + np.clip(grain[y, x, None] * 0.85, -7, 5)
    # Each reflected column lights as one with its lamp, including its
    # tail. Allow a short afterglow before settling to the painted gold.
    start = river_time(x.astype(np.float32) / 1.6)[:, None]
    warmth = np.array([0.035, 0.17, 0.26], np.float32)
    y += top

    def move(frame, t, weight):
        if weight <= 0:
            return
        age = t - start
        rise = np.clip(age / 0.52, 0, 1)
        rise *= rise * (3 - 2 * rise)
        fall = np.clip((age - 0.52) / 1.65, 0, 1)
        fall *= fall * (3 - 2 * fall)
        paint = frame[y, x].astype(np.float32)
        glow = paint * warmth * (1 - fall)
        change = (cool - paint) * (1 - rise) + glow * rise
        frame[y, x] = np.clip(paint + change * alpha * weight + 0.5, 0, 255)

    return move
