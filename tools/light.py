"""Moving illumination, flame tips, swinging lamps and the cloister breeze."""

from math import cos, exp, sin

import cv2 as cv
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
WICKS = {
    1: [
        (69, 394),
        (168, 413),
        (201, 434),
        (238, 428),
        (330, 428),
        (370, 341),
        (420, 413),
        (445, 404),
        (478, 307),
    ],
    2: [(66, 395), (168, 414), (199, 436), (243, 430), (266, 449), (330, 429), (410, 445)],
    3: [(797, 379), (598, 378), (574, 375), (644, 282), (596, 314), (571, 327)],
    4: [(326, 378), (376, 375), (442, 356), (480, 181)],
    5: [(475, 248), (892, 359), (135, 358)],
    7: [(447, 372), (416, 399), (840, 373), (678, 511), (234, 432), (586, 430)],
    8: [(556, 298), (620, 331), (775, 343)],
    9: [(59, 397), (161, 416), (238, 437), (326, 430), (411, 429), (462, 431)],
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
        groups = groups + [(960 - x, y) for x, y in groups if x < 470]
    flames = []
    tips = []
    for i, (cx, cy) in enumerate(groups):
        r = 32 if cx in (797, 478, 447, 475, 840) else 19
        ix, iy = round(cx / 2), round(cy / 2)
        sl = np.s_[iy - r : iy + r, ix - r : ix + r]
        glow = np.exp(-4 * (((x[sl] - cx) / (2 * r)) ** 2 + ((y[sl] - cy) / (2 * r)) ** 2))
        # Find hot cores within the designated candle group.
        s = base.shape[1] / 960
        a, b = int((cx - r) * s), int((cy - 12) * s)
        area = base[b : b + int(24 * s), a : a + int(2 * r * s)]
        blue, green, red = cv.split(area)
        hot = ((red > 224) & (green > 150) & (blue < green)).astype("uint8")
        _, _, stats, centres = cv.connectedComponentsWithStats(hot)
        for (px, py), (_, _, w, h, n) in zip(centres[1:], stats[1:]):
            if 3 <= n <= 180 and h >= w * 0.75:
                tips.append((a + round(px), b + round(py), i + px * 0.1))
        flames.append((sl, glow[:, :, None] * np.float32(GOLD), i))

    def move(frame, t, weight):
        # Clouds soften the direct light, leaving ambient light in the shadows.
        gain = np.full((270, 480, 3), 1 - 0.12 * weight, "f")
        for field, peak in lights:
            gain += field * (weight * (1.16 * exp(-0.5 * ((t - peak) / 1.03) ** 2) - 0.32))
        for sl, glow, p in flames:
            gain[sl] += glow * (
                weight
                * (0.15 + 0.19 * sin(9 * t + p) + 0.11 * sin(14 * t + 3 * p) + 0.07 * sin(t * 26 + p))
            )
        cv.multiply(frame, cv.resize(gain, frame.shape[1::-1]), dst=frame, dtype=cv.CV_8U)
        for a, b, p in tips:
            roi = frame[b - 12 : b + 12, a - 7 : a + 7]
            lean = weight * (1.8 * sin(10 * t + p) + 0.9 * sin(18 * t + p))
            stretch = weight * (0.2 * sin(15 * t + p) + 0.14 * cos(8 * t - p))
            m = np.float32([[1, -lean / 12, lean], [0, 1 + stretch, -15 * stretch]])
            moved = cv.warpAffine(roi, m, (14, 24), borderMode=cv.BORDER_REPLICATE)
            cv.blendLinear(roi, moved, 1 - soft, soft, dst=roi)

    soft = cv.getGaussianKernel(24, 5) @ cv.getGaussianKernel(14, 2.7).T
    soft = (soft / soft.max()).astype("f")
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
