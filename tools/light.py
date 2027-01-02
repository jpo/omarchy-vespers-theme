"""Moving illumination, flame tips, swinging lamps and the cloister breeze."""

from math import exp, sin

import cv2 as cv
import fire
import numpy as np

# Centre, radii, horizontal drift per vertical pixel, peak, time, BGR tint.
GOLD = (0.45, 0.85, 1)
SKY = (1, 0.89, 0.63)
RED = (0.28, 0.52, 1)
LIGHTS = {
    1: [(475, 305, 125, 207, 0, 0.32, 2.3, GOLD), (475, 498, 94, 55, 0, 0.28, 3, GOLD)],
    2: [
        (480, 285, 54, 98, 0, 0.88, 1.9, RED),
        (480, 240, 33, 46, 0, 0.5, 2.2, SKY),
        (592, 323, 57, 210, -0.76, 0.68, 2.8, GOLD),
        (437, 513, 112, 25, -0.8, 0.82, 3.4, GOLD),
    ],
    3: [
        (70, 282, 90, 247, 0, 0.27, 1.9, SKY),
        (390, 478, 120, 49, -2, 0.43, 2.4, SKY),
        (835, 300, 68, 110, 0, 0.23, 3.8, GOLD),
    ],
    4: [(480, 270, 60, 59, 0, 0.35, 2.8, GOLD), (480, 504, 93, 46, 0, 0.27, 3.3, GOLD)],
    5: [(396, 231, 47, 232, -0.54, 0.6, 2.2, GOLD), (277, 481, 143, 46, -1, 0.42, 2.7, GOLD)],
    7: [(586, 211, 54, 201, -0.61, 0.46, 2.6, GOLD), (438, 482, 164, 40, 0, 0.39, 3.1, GOLD)],
    8: [(264, 200, 48, 224, 0, 0.36, 2, GOLD), (156, 502, 177, 54, -2, 0.55, 2.6, GOLD)],
    9: [
        (84, 230, 63, 150, 0, 0.75, 1.5, SKY),
        (866, 239, 61, 143, 0, 0.66, 3, RED),
        (378, 509, 72, 42, 1, 0.56, 2.4, SKY),
        (566, 514, 61, 44, -1, 0.5, 3.7, RED),
        (480, 329, 68, 180, 0, 0.29, 3.3, GOLD),
    ],
}
# Each entry is a fixture centre and the second it catches. Mirrored
# fixtures share the same time. The sanctuary lamps remain lit throughout.
WICKS = {
    1: [
        (370, 341, 1.43),
        (69, 394, 2.52),
        (168, 413, 2.84),
        (201, 434, 3.03),
        (238, 428, 3.18),
        (330, 428, 3.48),
        (420, 413, 3.76),
        (445, 404, 3.92),
        (480, 388, 4.14),
        (480, 326, 4.88),
        (480, 297, 5.14),
        (480, 263, 5.58),
    ],
    2: [
        (146, 294, 1.77),
        (66, 395, 2.29),
        (168, 414, 2.69),
        (199, 436, 2.89),
        (243, 430, 3.07),
        (266, 449, 3.22),
        (330, 429, 3.55),
        (410, 445, 3.88),
    ],
    3: [
        (797, 379, 1),
        (644, 282, 1.75),
        (598, 378, 2.23),
        (596, 314, 2.62),
        (574, 375, 3.04),
        (571, 327, 3.42),
        (556, 337, 3.8),
    ],
    4: [
        (316, 380, 1),
        (322, 377, 1.18),
        (327, 371, 1.36),
        (332, 377, 1.54),
        (337, 380, 1.72),
        (360, 382, 2.02),
        (368, 376, 2.21),
        (376, 365, 2.4),
        (384, 376, 2.59),
        (392, 382, 2.78),
        (429, 357, 3.12),
        (442, 356, 3.36),
        (456, 356, 3.6),
    ],
    5: [(171, 424, 0.38), (135, 358, 1.48), (892, 359, 2.12), (475, 248, 3.16)],
    7: [
        (447, 372, 1.7),
        (416, 399, 2.05),
        (840, 373, 2.65),
        (586, 430, 3.15),
        (234, 432, 3.54),
        (678, 511, 3.89),
    ],
    8: [(775, 343, 1.05), (620, 331, 1.86), (588, 304, 2.46), (561, 304, 2.88), (534, 294, 3.3)],
    9: [
        (59, 397, 0.7),
        (161, 416, 1.35),
        (238, 437, 1.94),
        (326, 430, 2.54),
        (411, 429, 3.12),
        (462, 431, 3.66),
    ],
}


def illumination(scene, base):
    y, x = np.mgrid[0:540:270j, 0:960:480j].astype("f")
    lights = []
    for cx, cy, w, h, k, strength, peak, color in LIGHTS[scene]:
        u = x - cx - k * (y - cy)
        field = np.exp(-0.5 * ((u / w) ** 2 + ((y - cy) / h) ** 2))
        if k:
            field *= 0.76 + 0.17 * np.cos(u * 0.095) + 0.07 * np.sin(u * 0.21)
        lights.append((field[:, :, None] * np.float32(color) * strength, peak))
    groups = WICKS[scene]
    if scene in (1, 2, 4, 9):
        groups = groups + [(960 - cx, cy, at) for cx, cy, at in groups if cx < 480]
    # Suppress only the luminous pigment of a wick. Broad shadow masks
    # would leave dark circles on the gilding before the flame arrives.
    blue, _, red = cv.split(cv.resize(base, (480, 270), interpolation=cv.INTER_AREA).astype("f"))
    hot = np.clip((red - cv.GaussianBlur(red, (0, 0), 4) - 14) / 54, 0, 1)
    hot *= np.clip((red - blue - 15) / 40, 0, 1)
    fixtures = []
    for cx, cy, at in groups:
        radius = 6 if scene == 4 else 30 if (cx, cy) in ((447, 372), (840, 373), (475, 248)) else 17
        ix, iy = round(cx / 2), round(cy / 2)
        sl = np.s_[iy - radius : iy + radius, ix - radius : ix + radius]
        d = ((x[sl] - cx) ** 2 + (y[sl] - cy) ** 2) / radius**2
        pool = np.exp(-1.45 * d)
        core = np.exp(-11 * d)
        fixtures.append((sl, at, pool, core))

    def move(frame, t, weight):
        # One continuous dawn. Keep the painted highlights in shadow until
        # the arriving flame lights them, then let the daylight take over.
        dusk = (1 - fire.ease((t - 0.65) / 5.4)) * (1 if scene in (1, 2) else 0.76)
        gain = np.empty((270, 480, 3), "f")
        gain[:] = 1 - dusk * np.float32([0.61, 0.72, 0.78])
        for field, peak in lights:
            gain += field * (0.42 * weight * fire.ease((t - peak + 0.35) / 2))
        shade = np.zeros(gain.shape[:2], "f")
        warmth = np.zeros_like(shade)
        for sl, at, pool, core in fixtures:
            lit = fire.ease((t - at + 0.08) / 0.32)
            np.maximum(shade[sl], (1 - lit) * pool, out=shade[sl])
            np.maximum(warmth[sl], lit * (pool + 0.7 * core), out=warmth[sl])
        gain *= 1 - 0.69 * (hot * shade)[:, :, None]
        gain += warmth[:, :, None] * np.float32([0.39, 0.66, 0.79]) * weight
        cv.multiply(frame, cv.resize(gain, frame.shape[1::-1]), dst=frame, dtype=cv.CV_8U)
        # Soft amber scatter carries light beyond the painted tip.
        halo = (warmth[:, :, None] * np.float32([5, 21, 38]) * weight).astype("uint8")
        cv.add(frame, cv.resize(halo, frame.shape[1::-1]), dst=frame)

    return move


def lamp(scene, base):
    # Trace each chain separately to leave the masonry visible between them.
    if scene == 3:
        pivot = (760, 94)
        chains = [[(758, 100), (745, 185)], [(760, 100), (761, 167)], [(764, 100), (776, 186)]]
        body = [
            (740, 183),
            (753, 175),
            (756, 163),
            (766, 163),
            (769, 176),
            (781, 183),
            (780, 237),
            (766, 247),
            (764, 261),
            (758, 261),
            (755, 248),
            (741, 237),
        ]
    else:
        pivot = (480, 1)
        chains = [
            [(480, 0), (480, 112)],
            [(473, 116), (460, 206)],
            [(486, 116), (501, 207)],
            [(480, 114), (480, 182)],
        ]
        body = [(472, 107), (488, 107), (491, 121), (470, 121)]
    s = base.shape[1] / 960
    x0, y0 = round((pivot[0] - 48) * s), max(0, round((pivot[1] - 1) * s))
    sl = np.s_[y0 : round((pivot[1] + 255) * s), x0 : x0 + round(96 * s)]
    src = base[sl]
    points = lambda p: np.int32(np.rint(np.float32(p) * s - (x0, y0)))
    mask = np.zeros(src.shape[:2], "uint8")
    for c in chains:
        cv.polylines(mask, [points(c)], False, 255, 11)
    cv.fillPoly(mask, [points(body)], 255)
    if scene == 4:
        cv.fillPoly(
            mask,
            [
                points(
                    [
                        (470, 173),
                        (490, 173),
                        (488, 195),
                        (503, 204),
                        (501, 214),
                        (492, 219),
                        (484, 228),
                        (482, 240),
                        (477, 240),
                        (476, 228),
                        (466, 222),
                        (458, 214),
                        (458, 204),
                        (473, 195),
                    ]
                )
            ],
            255,
        )
    alpha = cv.GaussianBlur(mask, (7, 7), 1.3).astype("f") / 255
    wall = cv.inpaint(src, mask, 6, cv.INPAINT_NS)
    center = tuple(map(float, points(pivot)))

    def move(frame, t, weight):
        angle = (3.6 if scene == 3 else 1.55) * sin(3.17 * t + 1) * exp(-0.22 * t) * weight
        m = cv.getRotationMatrix2D(center, angle, 1)
        part = frame[sl]
        new = cv.warpAffine(part, m, part.shape[1::-1])
        a = cv.warpAffine(alpha, m, part.shape[1::-1])
        # Match the local exposure of the uncovered wall.
        under = cv.addWeighted(wall, 1, cv.subtract(part, src), 0.65, 0)
        under = cv.blendLinear(part, under, 1 - alpha, alpha)
        shifted = cv.blendLinear(under, new, 1 - a, a)
        cv.addWeighted(part, 1 - weight, shifted, weight, 0, dst=part)

    return move


def cypress(base):
    sl = np.s_[230:1020, 120:286]
    y, x = np.indices(base[sl].shape[:2], "f")
    u = np.clip(1 - y / 790, 0, 1) * np.clip(np.minimum(x, 166 - x) / 30, 0, 1)

    def move(frame, t, weight):
        bend = u * weight * (8 * np.sin(y * 0.008 + t * 3) + 3 * np.sin(y * 0.024 + t * 5))
        frame[sl] = cv.remap(frame[sl], x + bend, y, cv.INTER_CUBIC)

    return move
