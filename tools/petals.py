"""A trio of painted butterflies leaves the rose window."""

from math import cos, pi, sin

import cv2 as cv
import numpy as np
import rosette
from fire import ease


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


def fly(frame, tile, x, y, radius, angle, phase, birth, shadow):
    # Project each hinged wing from a tilted body plane. The far wing
    # shortens as the near one opens during a turn.
    k = round(radius * 1.55)
    x, y = round(x), round(y)
    if x + k <= 0 or y + k <= 0 or x - k >= frame.shape[1] or y - k >= frame.shape[0]:
        return
    roll = 0.38 * sin(angle * 2 + phase * 0.22) * birth

    def point(a, b):
        return np.float32(
            (
                k + radius * (a * cos(angle) - b * sin(angle)),
                k + radius * (a * sin(angle) + b * cos(angle)),
            )
        )

    paint = np.zeros((2 * k, 2 * k, 4), np.uint8)
    for side in (-1, 1):
        flap = (0.39 + 0.78 * sin(phase) + side * roll) * birth + 1.43 * (1 - birth)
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
    alpha = ink[:, :, 3].astype("f") * (birth / 266)
    if shadow:
        # As a butterfly crosses the sandstone piers it first casts a
        # cool, offset wing shadow, then a small coloured glint.
        silhouette = cv.GaussianBlur(alpha, (0, 0), max(2, radius * 0.09))
        dx = (1 if x > 1280 else -1) * 0.31 * radius
        mask = cv.warpAffine(
            silhouette, np.float32([[1, 0, dx], [0, 1, radius * 0.26]]), patch.shape[1::-1]
        )
        patch[:] = np.clip(
            patch * (1 - shadow * 0.61 * mask[:, :, None])
            + shadow * cv.GaussianBlur(ink[:, :, :3].astype("f"), (0, 0), radius * 0.18) * 0.32,
            0,
            255,
        )
    cv.blendLinear(patch, ink[:, :, :3], 1 - alpha, alpha, dst=patch)


def prepare(base):
    unfold, panes = rosette.paint(base)
    # Pigments echo the three donor panes as the shards unfold into wings.
    flights = [
        (14, 3.27, 1, [(59, 79, 241), (112, 148, 254), (54, 64, 187)]),
        (9, 3.05, -1, [(239, 155, 66), (249, 220, 144), (193, 106, 43)]),
        (1, 2.81, 1, [(61, 165, 248), (92, 207, 253), (54, 79, 189)]),
    ]
    wings = [wing(panes[i], palette) for i, _, _, palette in flights]

    def move(frame, t, weight):
        unfold(frame, t)
        for j, (i, duration, side, _) in enumerate(flights):
            age = t - rosette.RELEASE[i]
            p = age / duration
            if not 0 < p < 1:
                continue
            birth = ease(age / 0.39)
            angle = (i + 0.5) * pi / 8
            # Preserve the source petal's location while it folds up.
            cx, cy = rosette.project(i, t, 1).mean(axis=0) * 0.375
            phase = 2 * pi * ((4.35 - j * 0.29) * age - 1.07 * p * p) + 1.31
            drift = (205 * p + 389 * p**3 + 47 * sin(10 * p) * p) * birth
            x = 480 + cx + side * drift
            swoop = [-91 * sin(p * 4.32), 172 * p**1.31 + 54 * p * sin(9 * p), 148 * sin(2.58 * p)][j]
            y = 237 + cy + birth * (swoop + 3.7 * sin(phase) + 19 * sin(10 * p + j) * p)
            r = (16 + 44 * p * p) * (1 - 0.16 * j)
            bank = side * (1.29 + 0.6 * sin(7 * p + j) + 0.27 * j)
            heading = (angle + pi * 0.5 - (2 * pi if i > 8 else 0)) * (1 - birth) + bank * birth
            dx = abs(x - 480)
            shadow = max(max(0, 1 - abs(dx - pier) / 35) for pier in [115, 181, 275, 379])
            fly(frame, wings[j], x * 8 / 3, y * 8 / 3, r * 8 / 3, heading, phase, birth, shadow)

    return move
