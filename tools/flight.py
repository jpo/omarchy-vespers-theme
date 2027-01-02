"""Doves crossing the open bays in Rose Window and Sagrada Família."""

from math import cos, exp, sin, tau

import cv2 as cv
import numpy as np


def dove(frame, x, y, r, phase, bank, heading, pitch, brightness):
    # Work in half-spans. Project the near and far wings separately, with
    # delayed folding of the primaries behind the wrist on each upstroke.
    left, top = round(x - 1.4 * r), round(y - 1.4 * r)
    patch = frame[top : round(y + 1.4 * r), left : round(x + 1.4 * r)]
    layer = patch.copy()

    def project(u, v, z):
        a = heading * (u * 0.91 + v * 0.415)
        b = z * 0.96 + 0.19 * v - 0.07 * u
        return (
            round(16 * (x - left + r * (a * cos(pitch) - b * sin(pitch)))),
            round(16 * (y - top + r * (b * cos(pitch) + a * sin(pitch)))),
        )

    def paint(points, value):
        ink = brightness * value
        cv.fillPoly(
            layer,
            [np.int32([project(*p) for p in points])],
            (ink * 0.83, ink * 0.96, ink),
            cv.LINE_AA,
            shift=4,
        )

    def wing(side, light):
        elbow = 1.03 * sin(phase) - 0.19 + side * bank
        tip = 1.24 * sin(phase - 0.67) - 0.1 + side * bank
        wrist = 0.12 + 0.1 * cos(phase)
        dy, dz = side * 0.44 * cos(elbow), 0.44 * sin(elbow)
        # Secondary feathers at the rear edge of the arm.
        paint(
            [(0.18, 0, 0), (wrist, dy, dz), (wrist - 0.35, dy, dz + 0.06), (-0.32, 0, 0.04)],
            light * 0.87,
        )
        for j in range(9):
            f = j / 8
            length = 0.46 + 0.13 * sin(f * 4) - 0.26 * f
            sweep = -0.09 - 0.29 * f - 0.13 * cos(phase)
            vy, vz = side * length * cos(tip), length * sin(tip)
            u = wrist - 0.30 * f
            paint(
                [
                    (u, dy * 0.84, dz * 0.84),
                    (u + sweep * 0.8, dy + vy * 0.82, dz + vz * 0.82),
                    (u + sweep, dy + vy, dz + vz),
                    (u + sweep - 0.055, dy + vy * 0.88, dz + vz * 0.92),
                    (u - 0.12, dy * 0.87, dz * 0.87),
                ],
                light * (0.95 - 0.26 * f + 0.085 * sin(j * 8)),
            )
            paint(
                [(u - 0.04, dy, dz), (u + sweep, dy + vy * 0.95, dz + vz * 0.95), (u - 0.06, dy, dz)],
                light * (0.59 + 0.11 * sin(j)),
            )
        for i in range(8):
            u = 0.1 - i * 0.045
            paint(
                [
                    (u, 0, 0),
                    (u + 0.04, dy * 0.95, dz * 0.95),
                    (u - 0.02, dy * 1.12, dz * 1.12),
                    (u - 0.045, dy * 0.98, dz * 0.98),
                    (u - 0.09, 0, 0.04),
                ],
                light * (0.78 + 0.09 * cos(3 * i)),
            )
        paint(
            [(0.19, 0, 0), (wrist, dy, dz), (wrist - 0.17, dy * 1.1, dz * 1.07), (-0.12, 0, -0.02)],
            light,
        )

    wing(-1, 0.73)
    for j in range(6):
        v = (j - 2.5) * 0.064
        paint(
            [(-0.16, 0, 0.05), (-0.6, v, -0.03), (-0.57, v + 0.08, 0.01), (-0.21, 0, 0.09)],
            0.69 + 0.04 * j,
        )
    paint(
        [
            (0.47, 0, -0.065),
            (0.34, 0, -0.135),
            (0.27, 0, -0.14),
            (0.15, 0, -0.08),
            (0, 0, -0.09),
            (-0.38, 0, 0.025),
            (-0.24, 0, 0.08),
            (0.02, 0, 0.14),
            (0.19, 0, 0.115),
            (0.26, 0, 0.05),
            (0.34, 0, -0.045),
        ],
        0.88,
    )
    paint([(0.34, 0, -0.13), (0.26, 0, -0.145), (0.12, 0, -0.073), (0.23, 0, 0), (0.37, 0, -0.07)], 1.02)
    paint([(0.46, 0, -0.063), (0.36, 0, -0.086), (0.35, 0, -0.04)], 0.52)

    def dab(u, z, radius, value):
        ink = value * brightness
        cv.circle(
            layer,
            project(u, 0, z),
            round(16 * r * radius),
            (ink * 0.81, ink * 0.94, ink),
            -1,
            cv.LINE_AA,
            4,
        )

    dab(0.29, -0.086, 0.087, 0.93)
    dab(0.31, -0.104, 0.022, 0.17)
    dab(0.317, -0.11, 0.007, 1.1)
    for i in range(11):
        u = 0.21 - 0.027 * i
        dab(u, 0.062 + 0.016 * sin(i * 0.5), 0.05, 0.7 + 0.065 * sin(i))
    wing(1, 0.98 - 0.14 * sin(phase))
    # Scumble the feather colours with the canvas grain, then soften edges.
    grain = patch.astype("f") - cv.GaussianBlur(patch, (5, 5), 1.25)
    changed = np.any(layer != patch, axis=2)
    painted = cv.addWeighted(layer, 0.965, patch, 0.035, 0)
    painted = cv.addWeighted(painted, 1, grain, 0.42, 0, dtype=cv.CV_8U)
    soft = cv.GaussianBlur(painted, (5, 5), 0.85)
    patch[changed] = soft[changed]


def prepare(scene, base):
    scale = base.shape[1] / 960
    if scene == 2:
        # The birds dip below the rose in silhouette, then catch the light.
        flights = [(0.35, 3.65, 213, 22), (1.12, 3.48, 248, 17), (1.58, 3.95, 189, 14)]
        lo, hi = 321, 640
        direction = -1
    else:
        flights = [(0.48, 4.5, 295, 29), (1.16, 4.81, 322, 21)]
        lo, hi = 219, 741
        direction = 1

    def animate(frame, t, weight):
        for i, (start, duration, height, size) in enumerate(flights):
            p = (t - start) / duration
            if not 0 < p < 1:
                continue
            phase = tau * (3.45 + 0.2 * i) * t + i
            u = p if direction > 0 else 1 - p
            x = (lo - 45) + (hi - lo + 90) * u
            if scene == 2:
                y = height + 94 * sin(3.5 * p)
                radius = size * (0.86 + 0.2 * cos(tau * p))
                value = 74 + 101 * exp(-(((p - 0.24) / 0.14) ** 2)) + 55 * p
                pitch = -0.68 * cos(3.5 * p)
                # The leader climbs away and the last dove ducks beneath
                # the opening glass, banking out of its path to the left.
                surge = (t - (2.33 + i * .31)) / .69
                bend = (-48,22,82)[i] * exp(-surge**2)
                y += bend
                pitch += .016 * bend * surge
                value += 48 * exp(-((t-3.04)/.72)**2)
            else:
                y = height - 174 * p + 26 * sin(tau * p)
                radius = size * (1.32 - 0.84 * p)
                value = 118 + 91 * sin(p * 3.14)
                pitch = -0.29 + 0.22 * cos(tau * p)
            # Clip against the inner edges of the foreground piers.
            a, b = round(lo * scale), round(hi * scale)
            if not lo + 1.4 * radius < x < hi - 1.4 * radius:
                before = frame.copy()
            dove(
                frame,
                x * scale,
                (y - 1.6 * sin(phase)) * scale,
                radius * scale,
                phase,
                0.36 * sin(tau * p + i),
                direction,
                pitch,
                value,
            )
            if not lo + 1.4 * radius < x < hi - 1.4 * radius:
                frame[:, :a] = before[:, :a]
                frame[:, b:] = before[:, b:]

    return animate


def feather(frame, t, weight):
    """A primary shed by the leading dove drifts out past the viewer."""
    # The leading bird passes (429, 235) at 2.36 seconds.
    age = t - 2.36
    if not 0 < age < 4.3:
        return
    p = age / 4.3
    a = age * 3.45
    fall = 231 + 390 * p**1.62 - 5 * sin(2 * a)
    sway = 418 + 86 * p + (22 + 51 * p) * sin(a)
    span = 7 + 32 * p * p
    tilt = 0.16 + 0.93 * cos(a) + p * 0.32
    roll = sin(a + 0.6)
    k = round(span * 3.5)
    x, y = round(sway * 8 / 3), round(fall * 8 / 3)
    if y - k >= len(frame):
        return
    patch = frame[y - k : y + k, x - k : x + k]
    layer = patch.copy()

    def pt(u, v):
        v = v * (0.52 + 0.48 * roll) + 0.23 * u * u
        return (
            round(16 * (k + span * 8 / 3 * (u * cos(tilt) - v * sin(tilt)))),
            round(16 * (k + span * 8 / 3 * (u * sin(tilt) + v * cos(tilt)))),
        )

    def stroke(a, b, rgb):
        cv.line(layer, pt(*a), pt(*b), rgb, 1, cv.LINE_AA, 4)

    # Separate barbs along a bowed rachis. The underside takes on the
    # cooler reflected colour when the feather rolls away from the light.
    for side in [-1, 1]:
        for j in range(94):
            u = j / 94
            length = sin(u * 3.14159) ** 0.72 * (0.18 + 0.025 * side)
            if j in (22, 23, 62, 78):
                length *= 0.58
            tone = 0.79 + 0.1 * roll + 0.08 * side + 0.04 * sin(j * 2.4)
            stroke(
                (u * 1.52 - 0.6, 0),
                (u * 1.52 - 0.6 + 0.24 * length / 0.2, side * length),
                (209 * tone, 239 * tone, 255 * tone),
            )
    for j in range(20):
        stroke((j * 0.1 - 1, 0), (j * 0.1 - 0.9, 0), (192, 222, 242))
    opacity = min(age * 5, 1) * 0.93
    cv.addWeighted(layer, opacity, patch, 1 - opacity, 0, dst=patch)
