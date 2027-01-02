"""A trio of painted butterflies leaves the rose window."""

from math import cos, pi, sin

import cv2 as cv
import numpy as np


def wing(texture, pigments):
    # Lead veins divide a forewing and a scalloped hindwing. Use a fragment
    # of the window in each cell, mirrored across the thorax in flight.
    outline = np.int32(
        [
            (2, 63),
            (31, 32),
            (70, 8),
            (89, 5),
            (95, 10),
            (91, 32),
            (83, 45),
            (72, 51),
            (58, 53),
            (67, 60),
            (70, 74),
            (63, 82),
            (61, 91),
            (53, 93),
            (46, 100),
            (36, 98),
            (28, 94),
            (22, 97),
            (18, 85),
            (4, 70),
        ]
    )
    plate = np.zeros((108, 100, 4), np.uint8)
    lead = (31, 36, 53, 255)
    cv.fillPoly(plate, [outline], lead)
    for i, line in enumerate(
        [
            [(8, 62), (37, 32), (81, 10), (60, 32)],
            [(15, 60), (61, 34), (88, 15), (77, 36)],
            [(20, 60), (75, 39), (64, 49)],
            [(9, 67), (56, 54), (65, 69), (43, 65)],
            [(7, 68), (39, 68), (59, 76), (49, 86)],
            [(8, 71), (42, 85), (36, 93), (23, 90)],
        ]
    ):
        cv.fillPoly(plate, [np.int32(line)], (*pigments[i % 3], 255))
    for pt in [(81, 34), (86, 25), (72, 44), (59, 80), (53, 89), (44, 94), (26, 91)]:
        cv.circle(plate, pt, 2, (174, 218, 255, 255), -1)
    grain = cv.resize(texture, (100, 108)).astype("f")
    plate[:, :, :3] = np.clip(plate[:, :, :3] * (0.62 + grain[:, :, None] * 0.0044), 0, 255)
    return plate


def fly(frame, tile, x, y, radius, angle, phase):
    # Project each hinged wing from a tilted body plane. The far wing
    # shortens as the near one opens during a turn.
    k = round(radius * 1.55)
    x, y = round(x), round(y)
    if x + k <= 0 or y + k <= 0 or x - k >= frame.shape[1] or y - k >= frame.shape[0]:
        return
    roll = 0.32 * sin(angle * 2 + 0.3)

    def point(a, b):
        return np.float32(
            (
                k + radius * (a * cos(angle) - b * sin(angle)),
                k + radius * (a * sin(angle) + b * cos(angle)),
            )
        )

    paint = np.zeros((2 * k, 2 * k, 4), np.uint8)
    for side in (-1, 1):
        flap = 0.44 + 0.82 * sin(phase) + side * roll
        span = point(side * cos(flap), -0.46 * sin(flap))
        mat = cv.getAffineTransform(
            np.float32([[0, 62], [100, 62], [0, 0]]), np.float32([point(0, 0), span, point(0, -0.56)])
        )
        panel = cv.warpAffine(tile, mat, (2 * k, 2 * k))
        panel[:, :, :3] = cv.convertScaleAbs(panel[:, :, :3], alpha=0.84 + 0.19 * cos(flap + 0.6 * side))
        paint[panel[:, :, 3] > 25] = panel[panel[:, :, 3] > 25]
    for side in (-1, 1):
        cv.line(
            paint,
            tuple(point(0, -0.14).astype(int)),
            tuple(point(side * 0.11, -0.34).astype(int)),
            (46, 58, 82, 255),
            max(1, k // 90),
        )
    cv.line(
        paint,
        tuple(point(0, -0.15).astype(int)),
        tuple(point(0, 0.23).astype(int)),
        (32, 37, 47, 255),
        max(1, k // 16),
    )
    paint = cv.GaussianBlur(paint, (5, 5), 0.91)
    left, top = max(0, x - k), max(0, y - k)
    patch = frame[top : y + k, left : x + k]
    ink = paint[top - y + k : top - y + k + patch.shape[0], left - x + k : left - x + k + patch.shape[1]]
    alpha = ink[:, :, 3].astype("f") / 265
    cv.blendLinear(patch, ink[:, :, :3], 1 - alpha, alpha, dst=patch)


def prepare(base):
    glass = cv.cvtColor(base[575:639, 1263:1308], cv.COLOR_BGR2GRAY)
    flights = [
        (2.28, 3.56, 1, [(52, 102, 229), (79, 181, 255), (49, 77, 185)]),
        (2.74, 3.69, -1, [(217, 143, 72), (242, 202, 117), (180, 93, 51)]),
        (3.27, 3.16, 1, [(61, 165, 248), (92, 207, 253), (54, 79, 189)]),
    ]
    wings = [wing(glass, row[-1]) for row in flights]

    def move(frame, t, weight):
        for i, (start, duration, side, _) in enumerate(flights):
            p = (t - start) / duration
            if not 0 < p < 1:
                continue
            phase = 2 * pi * ((4.2 - i * 0.22) * p * duration - 0.85 * p * p)
            # A shallow swoop out of the window, then lift past the camera.
            x = 480 + side * (15 + 146 * p + 415 * p**3 + 36 * sin(8 * p + i))
            y = 233 + (31 if i == 2 else -22) + sin(p * 10 + i) * 43 * p + sin(phase) * 3
            y += (185 if i == 2 else -153) * p**1.6
            r = (5 + (32 if i == 1 else 26) * p * p) * min(1, p * 16)
            fly(
                frame,
                wings[i],
                x * 8 / 3,
                y * 8 / 3,
                r * 8 / 3,
                side * (0.88 + 0.42 * sin(8 * p + i) + i * 0.26),
                phase,
            )

    return move
