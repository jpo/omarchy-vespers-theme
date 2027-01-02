"""Light reflected beneath the bridges and along the Lungarno."""

from math import cos, sin, tau

import cv2 as cv
import numpy as np
from city import river_time, smooth
from twilight import sun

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


def keel(t):
    """Shared barchetto pose for the oarsman and the disturbance astern."""
    beat = tau * 0.68 * t
    x = 2090 - 104 * t - 2 * sin(beat)
    y = 460 - 16 * t + 3.1 * max(0, t - 3.75) ** 3 + 0.7 * cos(beat)
    slope = 0.153 - 0.09 * max(0, t - 3.75) ** 2
    return x, y, beat, slope


def _current(x, y, alpha):
    # Long swell under shorter capillary waves. Advect the noise fields
    # with the current rather than oscillating the same reflection in place.
    rng = np.random.default_rng(5012)
    rows, cols = y.astype("f")[:, None], x.astype("f")[:, None]
    fields = []
    for scale, dx, dy, strength in [(1, 16, -1.2, 1.7), (2, -28, 2.6, 1.2), (4, 14, 3.5, 0.83)]:
        pattern = rng.normal(0, 1, (84 * scale, 64 * scale)).astype("f")
        fields.append((cv.resize(pattern, (2900, 668), interpolation=cv.INTER_CUBIC), dx, dy, strength))

    # Bound the dimensions of sparse coordinates for OpenCV's 16-bit maps.
    def sample(field, mx, my):
        def pack(a):
            return np.pad(a[:, 0], (0, -len(a) % 512)).reshape(-1, 512)

        value = cv.remap(field, pack(mx), pack(my), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        return value.reshape(-1, 1 if field.ndim == 2 else 3)[: len(x)]

    def displace(water, t, weight):
        w = sum(
            sample(field, cols + 195 + dx * t, rows + 45 + dy * t) * amp for field, dx, dy, amp in fields
        )
        bx, by, _, slope = keel(t)
        behind = cols - bx
        offset = np.abs(rows - by - slope * behind)
        crest = offset - 0.138 * (behind + 31)
        # Paired travelling wavefronts spread out and dissipate behind the boat.
        wash = smooth((behind + 31) / 28) * smooth((332 - behind) / 265)
        w += wash * np.exp(-((crest / 9) ** 2)) * np.sin(crest * 0.73 + t * 4.2) * 5
        colour = sample(
            water, cols + w * weight * alpha * 1.33, rows + np.sin(w * 0.54) * weight * alpha
        )
        # Tear the reflected disc into irregular pieces along the wave crests.
        cx, cy, reveal = sun(t)
        reach = 1 - smooth((cy - 425) / 29)
        stripe = np.exp(-(((cols - cx * 1.6 + 16 * w) / 101) ** 2))
        gilding = reveal * (0.27 + 0.73 * reach) * stripe * (0.44 + 0.63 * smooth((w + 1.4) / 3))
        return colour.astype("f"), gilding * np.float32([21, 71, 111])

    return displace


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
    # Reserve enough river around each displaced sample that a branch
    # or the black foot of a pier cannot bleed into the rolling highlights.
    safe = cv.distanceTransform(np.uint8((mask > 0) & (luma > 27)), cv.DIST_L2, 3)
    distort = _current(x, y, alpha * smooth(safe[y, x, None] / 10))
    y += top

    def move(frame, t, weight):
        if weight <= 0:
            return
        age = t - start
        rise = np.clip(age / 0.52, 0, 1)
        rise *= rise * (3 - 2 * rise)
        fall = np.clip((age - 0.52) / 1.65, 0, 1)
        fall *= fall * (3 - 2 * fall)
        paint, gold = distort(frame[top:], t, weight)
        glow = paint * warmth * (1 - fall)
        change = (cool - paint) * (1 - rise) + glow * rise + gold
        frame[y, x] = np.clip(paint + change * alpha * weight + 0.5, 0, 255)

    return move
