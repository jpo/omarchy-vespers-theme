"""The Arno at dusk. Coordinates are measured on a 1600 × 900 study."""

from math import cos, sin, tau

import arno
import city
import cv2
import numpy as np
import twilight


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


def _murmuration(scale):
    """Advect a loose flock through a descending turn behind the Duomo."""
    # Equal time stations on the centreline of the flock. A cardinal
    # spline gives a continuous tangent for every bank and turn.
    track = np.float32(
        [
            (-500, 368),
            (-274, 418),
            (-41, 410),
            (206, 324),
            (432, 332),
            (664, 394),
            (848, 353),
            (992, 410),
            (1129, 448),
            (1216, 404),
            (1167, 348),
            (1010, 340),
            (940, 298),
            (1021, 229),
            (1192, 212),
            (1443, 235),
            (1738, 302),
            (2145, 228),
        ]
    )
    rng = np.random.default_rng(3219)
    count = 144
    offset = rng.uniform(-0.6, 0.6, count)
    phase = rng.uniform(0, tau, count)
    freq = rng.uniform(4.3, 6.3, count)
    # Several streamlines wind around the leader. Birds trail into
    # the turn so the apparent density builds as the flock banks.
    spread = 1 - 0.62 * (offset / 0.6) ** 2
    dx, dy = rng.normal(0, 1, (2, count)) * spread
    span = rng.uniform(2.2, 4.65, count) * scale
    tower = np.zeros((260, 414), np.uint8)
    for _, points in city.MONUMENTS[-3:]:
        cv2.fillPoly(tower, [np.rint(np.asarray(points) * scale - (1384, 614)).astype("i")], 255)

    def fly(frame, t):
        u = (t + offset) / 0.39 + 1
        k = np.clip(np.floor(u).astype(int), 1, len(track) - 3)
        a, b, c, d = (track[k + i] for i in (-1, 0, 1, 2))
        p = (u - k)[:, None]
        A = -a + 3 * b - 3 * c + d
        B = 2 * a - 5 * b + 4 * c - d
        C = -a + c
        xy = b + 0.5 * p * (C + p * (B + p * A))
        tangent = C + p * (2 * B + p * 3 * A)
        heading = np.arctan2(tangent[:, 1], tangent[:, 0])
        roll = 2.13 * u + 1.64 * offset
        wing = tau * t * freq + phase
        x = xy[:, 0] + dx * 22 + 11 * np.sin(roll + phase)
        y = xy[:, 1] + dy * (22 + 11 * np.sin(roll)) + 9 * np.cos(roll + phase) - 0.46 * np.sin(wing)
        ridge = frame[614:874, 1384:1798]
        old = ridge.copy()
        for i in np.flatnonzero((x > -10) & (x < 1610)):
            _swift(
                frame,
                scale * x[i],
                scale * y[i],
                span[i],
                wing[i],
                0.44 + 0.5 * cos(roll[i]),
                heading[i],
            )
        cv2.copyTo(old, tower, ridge)

    return fly


def prepare(base):
    scale = base.shape[1] / 1600
    sunset = twilight.prepare(base)
    murmur = _murmuration(scale)
    # Sway only the foremost cypresses. The river uses the same matte
    # as the boat and lights in arno.py to keep the banks registered.
    top = round(575 * scale)
    lower = base[top:]
    y, x = np.indices(lower.shape[:2], dtype=np.float32)
    u, v = x / scale, (y + top) / scale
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
    illuminate = city.prepare(base)
    illuminate_water = arno.prepare(base)

    def animate(frame, t, weight):
        if weight <= 0:
            return
        dx = np.zeros_like(x)
        for cx, influence in crowns:
            dx += influence * (2.9 * sin(t * 2.4 - cx * 0.013) + 1.4 * sin(4.1 * t - cx * 0.011))
        cv2.remap(
            lower,
            x + weight * dx,
            y,
            cv2.INTER_LINEAR,
            dst=frame[top:],
            borderMode=cv2.BORDER_REPLICATE,
        )
        illuminate(frame, t, weight)
        illuminate_water(frame, t, weight)
        sunset(frame, t, weight)
        murmur(frame, t)
        _flock(frame, t, scale)

    return animate
