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
    5: [
        (396, 231, 47, 232, -0.54, 0.6, 2.2, GOLD),
        (277, 481, 143, 46, -1, 0.42, 2.7, GOLD),
    ],
    7: [
        (586, 211, 54, 201, -0.61, 0.46, 2.6, GOLD),
        (438, 482, 164, 40, 0, 0.39, 3.1, GOLD),
    ],
    8: [
        (264, 200, 48, 224, 0, 0.36, 2, GOLD),
        (156, 502, 177, 54, -2, 0.55, 2.6, GOLD),
    ],
    9: [
        (84, 230, 63, 150, 0, 0.75, 1.5, SKY),
        (866, 239, 61, 143, 0, 0.66, 3, RED),
        (378, 509, 72, 42, 1, 0.56, 2.4, SKY),
        (566, 514, 61, 44, -1, 0.5, 3.7, RED),
        (480, 329, 68, 180, 0, 0.29, 3.3, GOLD),
    ],
}


# Wick centres in the measured 960 x 540 study, with flame half-widths.
# Larger lanterns use the extent of the illuminated panes. The red vigil
# lamp in the chapel stays alight as the surrounding tapers kindle.
def fixtures(scene):
    result = []

    def row(at, radius, *points, delay=0.0):
        for i, (x, y) in enumerate(points):
            result.append((x, y, radius, at + i * delay))

    if scene in fire.ROUTES:
        # These wicks sit directly on the two moving branches. The other
        # tips on each holder catch in a short outward ripple from contact.
        for at, left, right in fire.ROUTES[scene]:
            radius = 4.8 if left[0] in (370, 338) else 2.7 if left[0] < 100 else 1.9
            row(at, radius, left, right)

        def arms(anchor, *pairs):
            at = next(t for t, left, _ in fire.ROUTES[scene] if left[0] == anchor)
            for i, pair in enumerate(pairs):
                row(at + 0.035 * (i + 1), 2.3 if anchor < 100 else 1.55, *pair)

    if scene == 1:
        arms(
            69,
            ((63, 394), (887, 394)),
            ((75, 395), (900, 394)),
            ((56, 396), (906, 396)),
            ((82, 397), (880, 397)),
        )
        arms(168, ((164, 413), (797, 414)), ((175, 414), (787, 413)))
        arms(201, ((197, 435), (757, 435)), ((205, 434), (766, 435)))
        arms(244, ((240, 430), (715, 430)), ((247, 430), (723, 430)))
        arms(268, ((265, 447), (690, 447)), ((271, 447), (698, 447)))
        arms(344, ((357, 406), (603, 406)), ((370, 406), (590, 406)))
        arms(
            414,
            ((410, 410), (552, 411)),
            ((420, 412), (543, 413)),
            ((426, 414), (537, 414)),
            ((432, 416), (531, 416)),
        )
        arms(444, ((439, 405), (522, 405)), ((448, 402), (514, 402)))
        arms(
            455,
            ((451, 386), (513, 387)),
            ((460, 385), (502, 383)),
            ((466, 383), (496, 383)),
        )
        for at, x, y in fire.TIERS[1:]:
            row(at, 2.4, (x, y))
        for i, points in [
            (1, ((459, 332), (464, 328), (474, 323))),
            (3, ((500, 328), (506, 330))),
            (5, ((489, 295), (485, 293))),
            (6, ((470, 295), (475, 294))),
            (7, ((474, 262), (477, 271))),
            (8, ((489, 267), (486, 263))),
        ]:
            row(fire.TIERS[i][0] + 0.035, 1.9, *points, delay=0.045)
    elif scene == 2:
        arms(
            66,
            ((60, 394), (903, 394)),
            ((73, 395), (890, 396)),
            ((53, 397), (909, 397)),
            ((79, 397), (883, 398)),
        )
        arms(
            168,
            ((164, 415), (798, 415)),
            ((171, 415), (790, 415)),
            ((161, 415), (801, 415)),
        )
        arms(199, ((194, 437), (769, 437)), ((204, 437), (759, 437)))
        arms(243, ((239, 432), (723, 432)), ((246, 432), (716, 431)))
        arms(266, ((263, 448), (699, 448)), ((269, 448), (693, 448)))
        arms(
            330,
            ((327, 430), (634, 428)),
            ((334, 430), (627, 430)),
            ((325, 431), (637, 430)),
            ((336, 431), (624, 430)),
        )
        arms(411, ((408, 446), (553, 446)), ((414, 446), (547, 446)))
    elif scene == 3:
        # From the foreground candelabrum into the arcade, the upper and
        # lower lights at each bay catch together before the next bay.
        row(
            0.58,
            2.8,
            (832, 376),
            (823, 361),
            (815, 369),
            (806, 374),
            (798, 354),
            (789, 373),
            (780, 362),
            (773, 377),
            (766, 379),
            delay=0.085,
        )
        row(1.54, 18, (762, 211))
        row(2.18, 11, (644, 279))
        row(2.82, 7, (598, 313))
        row(2.82, 2, (607, 377), (601, 374), (596, 374), (591, 378), delay=0.055)
        row(3.44, 5, (571, 328))
        row(3.44, 1.8, (577, 375), (572, 374), (567, 376), delay=0.055)
        row(4.04, 4, (556, 337))
    elif scene == 4:
        left = [
            (316, 380),
            (321, 377),
            (326, 372),
            (332, 376),
            (337, 378),
            (360, 381),
            (368, 376),
            (376, 367),
            (384, 375),
            (392, 380),
            (429, 355),
            (442, 355),
            (456, 355),
        ]
        right = [
            (646, 380),
            (641, 377),
            (635, 372),
            (630, 376),
            (624, 378),
            (601, 381),
            (593, 376),
            (585, 367),
            (577, 375),
            (569, 380),
            (532, 355),
            (518, 355),
            (505, 355),
        ]
        for i, pair in enumerate(zip(left, right)):
            row(0.64 + i * 0.215 + 0.16 * (i >= 5) + 0.2 * (i >= 10), 2.5, *pair)
    elif scene == 5:
        # The moving torch flames are separated in procession.py.
        row(0.38, 0, (167, 438), (176, 438))
        row(1.35, 2, (135, 358), (140, 361), delay=0.10)
        row(
            2.55,
            2.4,
            (454, 248),
            (459, 247),
            (467, 241),
            (485, 241),
            (493, 246),
            (498, 249),
            delay=0.105,
        )
        row(3.65, 3, (882, 356), (904, 357), delay=0.21)
    elif scene == 7:
        # Follow the lamplighter's raised rod up the centre chandelier
        # and send two waves outward to the side chapels.
        row(1.7, 2.6, (473, 386), (470, 383), (466, 387), (462, 387), delay=0.055)
        row(
            1.95,
            2.5,
            (468, 368),
            (464, 366),
            (461, 367),
            (460, 356),
            (434, 355),
            (433, 364),
            (429, 367),
            (425, 367),
            (429, 386),
            (425, 386),
            (421, 388),
            delay=0.086,
        )
        row(2.98, 2, (416, 398), (410, 401), (404, 399), delay=0.067)
        row(3.28, 2.3, (586, 431), (245, 434))
        row(3.67, 2, (694, 435), (215, 435))
        row(3.98, 4.7, (678, 514))
        row(4.16, 2, (781, 434))
        row(
            4.4,
            2.5,
            (816, 382),
            (823, 364),
            (827, 364),
            (831, 364),
            (850, 364),
            (855, 364),
            (859, 364),
            (864, 382),
            delay=0.077,
        )
    elif scene == 8:
        row(0.85, 2.2, (821, 342), (778, 343), (750, 326), (619, 327), delay=0.49)
        row(
            2.94,
            2,
            (586, 304),
            (582, 305),
            (578, 304),
            (553, 304),
            (549, 302),
            (540, 293),
            (534, 293),
            (529, 293),
            delay=0.158,
        )
    elif scene == 9:
        # Both sides advance together, including the recessed pair behind
        # the third piers and the two inner holders flanking the altar.
        for at, radius, left, right in [
            (
                0.62,
                2.7,
                [(46, 399), (54, 396), (60, 392), (67, 398), (74, 400)],
                [(915, 400), (909, 398), (903, 392), (896, 396), (888, 399)],
            ),
            (
                1.30,
                1.9,
                [(156, 417), (160, 415), (163, 415), (166, 417)],
                [(804, 417), (800, 415), (797, 415), (794, 417)],
            ),
            (
                1.92,
                1.9,
                [(234, 435), (237, 434), (240, 432), (243, 435)],
                [(726, 435), (723, 434), (720, 432), (717, 435)],
            ),
            (
                2.42,
                1.8,
                [(259, 451), (262, 450), (265, 451)],
                [(702, 451), (699, 450), (696, 451)],
            ),
            (
                2.94,
                2,
                [(321, 433), (324, 430), (327, 428), (330, 430), (333, 433)],
                [(639, 433), (636, 430), (633, 428), (630, 430), (627, 433)],
            ),
            (
                3.61,
                1.7,
                [(408, 430), (411, 429), (414, 430)],
                [(553, 430), (550, 429), (547, 430)],
            ),
            (
                4.04,
                1.7,
                [(435, 429), (438, 428), (441, 429)],
                [(526, 429), (523, 428), (520, 429)],
            ),
            (
                4.44,
                1.7,
                [(457, 419), (463, 418), (469, 420)],
                [(504, 419), (498, 418), (492, 420)],
            ),
        ]:
            row(at, radius, *left, delay=0.073)
            row(at, radius, *right, delay=0.073)
    return result


WICKS = {scene: fixtures(scene) for scene in LIGHTS}


def ignition(scene, x, y):
    """Contact time of the closest wick in the 960 x 540 study."""
    return min(WICKS[scene], key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)[3]


def illumination(scene, base):
    y, x = np.mgrid[0:540:270j, 0:960:480j].astype("f")
    lights = []
    for cx, cy, w, h, k, strength, peak, color in LIGHTS[scene]:
        u = x - cx - k * (y - cy)
        field = np.exp(-0.5 * ((u / w) ** 2 + ((y - cy) / h) ** 2))
        if k:
            field *= 0.76 + 0.17 * np.cos(u * 0.095) + 0.07 * np.sin(u * 0.21)
        lights.append((field[:, :, None] * np.float32(color) * strength, peak))
    # Work at study resolution for soft spill and at the native resolution
    # for the painted flame silhouettes. Deep shadows must survive even
    # when dawn falls on the stone before a late tier has caught.
    scale = base.shape[1] / 960
    # Preserve the value range of warm stone and avoid blowing out the
    # reflective marble when many nearby tapers have already caught.
    red = cv.resize(base[:, :, 2], (480, 270), interpolation=cv.INTER_AREA)
    stone = cv.GaussianBlur(red, (0, 0), 5).astype("f") / 255
    bounce = np.clip(1.22 - 1.33 * stone, 0.22, 1)
    sources = []
    for cx, cy, radius, at in WICKS[scene]:
        # The moving lamp is extinguished before it swings, in lamp().
        lantern = scene == 3 and radius >= 4
        swinging = lantern and cx == 762
        size = max(10, radius * 1.7) if lantern else max(7, radius * 3.8)
        if not radius:
            size = 11
        ix, iy = round(cx / 2), round(cy / 2)
        pad = round(size * 1.7)
        sl = np.s_[max(0, iy - pad) : iy + pad + 1, max(0, ix - pad) : ix + pad + 1]
        distance = (x[sl] * (479 / 480) - cx) ** 2 + (y[sl] * (269 / 270) - cy) ** 2
        pool = np.exp(-0.7 * distance / size**2)
        # The foreground torches move with their bearers. procession.py
        # handles the tips, while this layer supplies their reflected light.
        tip = None
        if radius and not swinging:
            pw = radius * (1.1 if lantern else 1.4)
            ph = radius * (1.34 if lantern else 1.87)
            rect = np.s_[
                round((cy - 2 * ph) * scale) : round((cy + 2 * ph) * scale),
                round((cx - 2 * pw) * scale) : round((cx + 2 * pw) * scale),
            ]
            yy, xx = np.indices(base[rect].shape[:2], "f")
            dx = (xx + rect[1].start - cx * scale) / (pw * scale)
            dy = (yy + rect[0].start - cy * scale) / (ph * scale)
            d = dx**2 + dy**2
            # A wick's light is painted into the canvas. Replace its bright
            # pigment with the colour of the neighbouring unlit material,
            # while leaving the shaft of the candle intact below it.
            cover = np.clip(1.75 - d, 0, 1)
            if not lantern:
                cover *= np.clip((0.85 - dy) * 3, 0, 1)
            local = base[rect]
            dark = cv.inpaint(local, (cover > 0.02).astype("uint8"), 3, cv.INPAINT_NS)
            if lantern:
                dark = cv.multiply(local, (0.32, 0.28, 0.24, 0))
            else:
                # Keep the etched outlines of the holder and never reveal
                # brighter pigment from an adjacent flame in the fill.
                dark = cv.min(local, dark)
            power = 0.4 if lantern else 0.87
            core = np.exp(-6.6 * d)[:, :, None] * np.float32([72, 132, 166]) * power
            tip = rect, cover, dark, core
        sources.append((sl, at, pool, tip, radius))

    def move(frame, t, weight):
        dusk = (1 - fire.ease((t - 0.65) / 5.4)) * (1 if scene in (1, 2) else 0.76)
        gain = np.empty((270, 480, 3), "f")
        gain[:] = 1 - dusk * np.float32([0.61, 0.72, 0.78])
        for field, peak in lights:
            gain += field * (0.42 * weight * fire.ease((t - peak + 0.35) / 2))
        shade = np.zeros(gain.shape[:2], "f")
        warmth = np.zeros_like(shade)
        # Never pre-light a fixture. Hold the last chandelier tier long
        # enough to register before returning to the original painting.
        finish = 1 - fire.ease((t - 6.12) / 0.68) if scene == 1 else weight
        for sl, at, pool, tip, radius in sources:
            lit = fire.ease((t - at) / (0.32 if radius >= 4 else 0.21))
            np.maximum(shade[sl], (1 - lit) * pool, out=shade[sl])
            np.maximum(warmth[sl], lit * pool, out=warmth[sl])
            if tip is not None:
                rect, cover, dark, core = tip
                area = frame[rect]
                if lit < 1:
                    a = cover * (1 - lit)
                    area[:] = cv.blendLinear(area, dark, 1 - a, a)
                if lit:
                    cv.addWeighted(area, 1, core, lit * finish, 0, dst=area, dtype=cv.CV_8U)
        gain *= 1 - (0.42 * shade * (1 - warmth) * bounce)[:, :, None]
        warmth *= bounce
        gain += warmth[:, :, None] * np.float32([0.38, 0.59, 0.72]) * finish
        cv.multiply(frame, cv.resize(gain, frame.shape[1::-1]), dst=frame, dtype=cv.CV_8U)
        halo = (warmth[:, :, None] * np.float32([6, 25, 45]) * finish).astype("uint8")
        cv.add(frame, cv.resize(halo, frame.shape[1::-1]), dst=frame)

    return move


def lamp(scene, base):
    # Trace each chain separately to leave the masonry visible between them.
    if scene == 3:
        pivot = (760, 94)
        chains = [
            [(758, 100), (745, 185)],
            [(760, 100), (761, 167)],
            [(764, 100), (776, 186)],
        ]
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
    if scene == 3:
        yy, xx = np.indices(src.shape[:2], "f")
        panes = np.exp(-((((xx + x0) / s - 761) / 20) ** 6) - (((yy + y0) / s - 210) / 23) ** 6)
        panes = panes[:, :, None] * np.float32([0.73, 0.81, 0.84])

    def move(frame, t, weight):
        angle = (3.6 if scene == 3 else 1.55) * sin(3.17 * t + 1) * exp(-0.22 * t) * weight
        m = cv.getRotationMatrix2D(center, angle, 1)
        part = frame[sl]
        if scene == 3:
            # Keep the panes with the lamp as it swings. Do not extinguish
            # the stone behind the lamp or leave the light behind on it.
            lit = fire.ease((t - ignition(3, 762, 211)) / 0.32)
            if lit < 1:
                cv.multiply(part, 1 - (1 - lit) * panes, dst=part, dtype=cv.CV_8U)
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
        gust = fire.ease(t / 1.2) * fire.ease((4.7 - t) / 2.1)
        bend = (
            u
            * weight
            * ((5 + 3 * gust) * np.sin(y * 0.008 + t * 3) + 3 * np.sin(y * 0.024 + t * 5) - 12 * gust)
        )
        frame[sl] = cv.remap(frame[sl], x + bend, y, cv.INTER_CUBIC)

    return move
