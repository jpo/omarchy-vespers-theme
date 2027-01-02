"""The Arno at dusk. Coordinates are measured on a 1600 × 900 study."""

from math import cos, sin, tau

import cv2
import numpy as np


def _swift(frame, x, y, span, phase, bank, pitch):
    # Local coordinates use one half-span as the unit. The wrist leads
    # the primaries on the downstroke, then folds on the recovery stroke.
    c, s = cos(pitch) * span, sin(pitch) * span

    def paint(points, color):
        path = np.array(
            [(round((x + u * c - v * s) * 16), round((y + u * s + v * c) * 16)) for u, v in points],
            np.int32,
        )
        cv2.fillPoly(frame, [path], color, cv2.LINE_AA, shift=4)

    for side, ink in [(-1, (48, 53, 54)), (1, (32, 37, 39))]:
        reach = side * cos(bank)
        lift = side * sin(bank)
        wrist = 0.38 * sin(phase) + 0.34 * lift
        tip = 0.82 * sin(phase - 0.68) + 0.7 * lift
        sweep = -0.41 - 0.14 * cos(phase)
        # Oblique viewpoint separates the two wings even in level flight.
        u = 0.06 + 0.16 * reach
        v = sweep + 0.49 * reach
        paint(
            [
                (0.17, 0),
                (u, wrist),
                ((v + u) * 0.5 + 0.07, wrist * 0.55 + tip * 0.45),
                (v, tip),
                (v + 0.02, tip * 0.93),
                (u - 0.19, wrist * 0.90),
                (-0.12, 0.04),
            ],
            ink,
        )
    paint(
        [
            (0.36, -0.01),
            (0.25, -0.06),
            (0.16, -0.08),
            (-0.17, -0.05),
            (-0.49, -0.12),
            (-0.32, 0),
            (-0.48, 0.12),
            (-0.14, 0.06),
            (0.15, 0.08),
            (0.27, 0.035),
        ],
        (28, 32, 34),
    )
    if span > 16:
        paint([(0.18, 0.04), (0.27, 0.018), (0.14, 0.075), (0.06, 0.069)], (92, 111, 127))


def _flock(frame, t, scale):
    # Two loosely staggered groups bank away from the bell tower. They
    # leave the frame before the final handoff, without fading in flight.
    for i, (delay, duration, height, size) in enumerate(
        [
            (-0.72, 5.15, 341, 12),
            (-0.43, 5.2, 325, 10),
            (-0.12, 5.1, 355, 14),
            (0.08, 5.32, 311, 11),
            (0.26, 5.26, 367, 12),
            (0.61, 5.21, 323, 14),
            (1.03, 3.72, 267, 34),
            (1.38, 3.83, 202, 28),
            (1.48, 3.87, 296, 32),
            (1.91, 3.69, 238, 38),
            (2.38, 3.75, 262, 28),
        ]
    ):
        p = (t - delay) / duration
        if not 0 < p < 1:
            continue
        angle = tau * p + 0.25 * i
        phase = tau * (4.5 + 0.32 * sin(2 * i)) * (t - delay) + i
        x = -90 + 1780 * p
        y = height + size * (1.65 * sin(angle) + 0.45 * cos(2 * angle) - 0.075 * sin(phase))
        _swift(
            frame,
            scale * x,
            scale * y,
            scale * size * (1 + 0.21 * sin(4 * p)),
            phase,
            0.53 + 0.42 * cos(angle),
            size * 0.005 * cos(angle),
        )


def prepare(base):
    scale = base.shape[1] / 1600
    # Advect only the painted cloud shapes. The weave of the canvas
    # stays registered to the original, including at the horizon.
    sky = cv2.resize(base[: round(400 * scale)], (800, 200), interpolation=cv2.INTER_AREA)
    sky = cv2.GaussianBlur(sky, (9, 9), 1.65)
    sy, sx = np.indices(sky.shape[:2], dtype=np.float32)
    wind = np.clip((200 - sy) / 45, 0, 1) * (0.7 + 0.26 * np.cos(sx / 111 + sy / 58))
    wind *= np.minimum(1, (799 - sx) / 76)

    # Trace the embankment, roofs, bridge piers and the cypress crowns.
    top = round(575 * scale)
    lower = base[top:]
    water = np.zeros(lower.shape[:2], np.uint8)
    for bank in [
        [
            (52, 599),
            (211, 599),
            (238, 616),
            (326, 639),
            (177, 645),
            (172, 620),
            (143, 616),
            (138, 632),
            (78, 629),
            (54, 615),
        ],
        [(413, 675), (418, 675), (417, 682), (414, 682)],
        [(459, 678), (661, 708), (660, 719), (600, 714), (566, 719), (539, 691), (467, 692)],
        [
            (687, 709),
            (1234, 791),
            (1211, 834),
            (1181, 833),
            (1172, 827),
            (1143, 822),
            (1130, 803),
            (1118, 803),
            (1118, 790),
            (1074, 786),
            (1070, 801),
            (1061, 797),
            (1049, 785),
            (1005, 788),
            (998, 772),
            (965, 763),
            (926, 768),
            (846, 780),
            (836, 761),
            (690, 735),
        ],
    ]:
        pts = np.rint(np.array(bank) * scale).astype(np.int32)
        pts[:, 1] -= top
        cv2.fillPoly(water, [pts], 255)
    water = cv2.GaussianBlur(water, (15, 15), 3).astype(np.float32) / 255
    y, x = np.indices(water.shape, dtype=np.float32)
    u, v = x / scale, (y + top) / scale
    # Out-of-phase capillary ripples break the vertical ribbons of gold.
    a = 0.046 * u + 1.23 * v + 0.82 * np.sin(0.073 * u + 0.22 * v)
    b = 0.093 * u - 0.66 * v + 1.24 * np.cos(0.62 * v - 0.014 * u)
    d = 0.012 * u + 0.32 * v
    water *= 0.60 * scale * np.clip((v - 540) / 200, 0.44, 1)
    crowns = []
    for cx, cy, width, height in [
        (436, 658, 13, 69),
        (550, 710, 13, 92),
        (676, 692, 11, 101),
        (184, 722, 35, 104),
        (342, 751, 42, 110),
    ]:
        h = np.clip((v - cy) / height, 0, 1)
        profile = np.clip(2.0 - np.abs(u - cx) / (width * (0.33 + h)), 0, 1)
        influence = profile * (1 - h) ** 2 * np.clip((v - cy + 8) / 7, 0, 1)
        crowns.append((cx, influence * scale))
    lights = np.zeros((900, 1600), np.float32)
    for cx, cy in [
        (496, 494),
        (528, 493),
        (840, 504),
        (1145, 493),
        (1222, 505),
        (568, 506),
        (1050, 496),
        (946, 518),
        (1065, 705),
        (195, 545),
    ]:
        cv2.circle(lights, (cx, cy), 15, 1, -1)
    lights = cv2.GaussianBlur(lights[450:750], (0, 0), 13)
    lights = cv2.resize(lights, (base.shape[1], round(300 * scale)))
    glow = lights[:, :, None] * np.array([16, 37, 54], np.float32)

    def animate(frame, t, weight):
        if weight <= 0:
            return
        # Ease the remaining travel to zero without reversing the wind.
        travel = max(0, 6.78 - t)
        travel *= min(1, travel / 1.6)
        moved = cv2.remap(
            sky,
            sx + wind * (7.6 * travel),
            sy + wind * (0.83 * travel) * np.cos(sx * 0.012 + t * 0.35),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        change = cv2.subtract(moved, sky, dtype=cv2.CV_16S)
        change = cv2.resize(change, (base.shape[1], round(400 * scale)))
        cv2.add(frame[: len(change)], change, dst=frame[: len(change)], dtype=cv2.CV_8U)
        dx = water * (2.6 * np.sin(a + 3.7 * t) + 1.6 * np.sin(b - 4.6 * t) + 2.1 * np.cos(d + 2.6 * t))
        dy = water * (0.77 * np.sin(b + 2.1 * t) + 0.62 * np.cos(a - 3.4 * t))
        for cx, influence in crowns:
            dx += influence * (2.9 * sin(t * 2.4 - cx * 0.013) + 1.4 * sin(4.1 * t - cx * 0.011))
        cv2.remap(
            lower,
            x + weight * dx,
            y + weight * dy,
            cv2.INTER_LINEAR,
            dst=frame[top:],
            borderMode=cv2.BORDER_REPLICATE,
        )
        city = frame[round(450 * scale) : round(450 * scale) + len(glow)]
        cv2.addWeighted(
            city, 1.0, glow, weight * (0.36 + 0.52 * sin(t * 1.6)), 0, dst=city, dtype=cv2.CV_8U
        )
        _flock(frame, t, scale)

    return animate
