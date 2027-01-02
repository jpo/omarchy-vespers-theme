"""A single ember branches at the sanctuary and carries fire to the wicks."""

from math import cos, sin

import cv2 as cv
import numpy as np

# Seconds and positions in the same 960 x 540 study as the candle groups.
RISE = [(0.25, 480, 445), (0.57, 465, 406), (0.93, 480, 370)]
ROUTES = {
    1: [
        (0.93, 480, 370),
        (1.18, 429, 333),
        (1.43, 370, 341),
        (1.71, 321, 317),
        (1.95, 237, 332),
        (2.26, 128, 333),
        (2.52, 69, 394),
        (2.84, 168, 413),
        (3.03, 201, 434),
        (3.18, 238, 428),
        (3.48, 330, 428),
        (3.76, 420, 413),
        (3.92, 445, 404),
        (4.14, 480, 388),
    ],
    2: [
        (0.93, 480, 370),
        (1.18, 389, 308),
        (1.48, 244, 271),
        (1.77, 146, 294),
        (2.05, 81, 337),
        (2.29, 66, 395),
        (2.69, 168, 414),
        (2.89, 199, 436),
        (3.07, 243, 430),
        (3.22, 266, 449),
        (3.55, 330, 429),
        (3.88, 410, 445),
    ],
}
# Rise through the brass tiers, looping around alternating sides.
TIERS = [
    (4.14, 480, 388),
    (4.39, 515, 372),
    (4.63, 480, 350),
    (4.89, 450, 326),
    (5.14, 480, 310),
    (5.35, 500, 293),
    (5.58, 480, 263),
]


def ease(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def curve(points):
    times, x, y = np.float64(points).T
    coords = np.column_stack((x, y))
    velocities = np.gradient(coords, times, axis=0)

    def sample(t):
        i = min(len(times) - 2, max(0, times.searchsorted(t) - 1))
        dt = times[i + 1] - times[i]
        u = min(1.0, max(0.0, (t - times[i]) / dt))
        return (
            coords[i]
            + (coords[i + 1] - coords[i]) * ease(u)
            + dt * u * (1 - u) * ((1 - u) * velocities[i] - u * velocities[i + 1])
        )

    return sample


def prepare(scene, scale):
    branch = ROUTES[scene]
    paths = [RISE, branch, [(t, 960 - x, y) for t, x, y in branch]]
    if scene == 1:
        paths.append(TIERS)
    trails = [(path[0][0], path[-1][0], curve(path)) for path in paths]

    def draw(frame, t, weight):
        for start, end, sample in trails:
            if not start < t < end + 0.28:
                continue
            # Paint a tapered core along the recent trajectory and diffuse
            # its light in two passes. Contain the work to the moving region.
            pos = sample(t)
            x0, y0 = np.int32(pos * scale) - round(120 * scale)
            size = round(240 * scale)
            x0, y0 = np.clip((x0, y0), 0, np.array(frame.shape[1::-1]) - size)
            area = frame[y0 : y0 + size, x0 : x0 + size]
            core = np.zeros(area.shape[:2], np.uint8)

            def point(at, sample=sample, origin=(x0, y0)):
                return tuple(np.int32(np.rint(sample(at) * scale - origin)))

            fade = ease((t - start) / 0.09) * (1 - ease((t - end) / 0.22))
            for j in range(24):
                at = t - 0.18 + j * 0.0075
                if at < start or at > end:
                    continue
                u = (j + 1) / 24
                cv.line(
                    core,
                    point(at),
                    point(at + 0.0075),
                    round(255 * u**0.72),
                    max(1, round(scale * 3.6 * u)),
                    cv.LINE_AA,
                )
            cv.circle(core, point(t), round(2.55 * scale), 255, -1, cv.LINE_AA)
            # Sparks detach from the tail, slow in the air and float upwards.
            for j in range(int(t * 60) - 25, int(t * 60) + 1):
                at = j / 60
                if start <= at <= end and t - at > 0.06:
                    dt = t - at
                    drift = np.int32([sin(j * 17) * dt * 63, dt * (39 * cos(j * 7) - 61)])
                    cv.circle(
                        core, tuple(point(at) + drift), 1, round(189 * ease(1 - dt / 0.43)), -1, cv.LINE_AA
                    )
            small = cv.resize(core, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA).astype("f")
            haze = cv.GaussianBlur(small, (0, 0), 2.4) * 2.5 + cv.GaussianBlur(small, (0, 0), 8) * 7
            glow = 0.68 * cv.resize(haze, area.shape[1::-1])
            color = glow[:, :, None] * np.float32([0.16, 0.68, 1.3]) + core[:, :, None] * np.float32(
                [0.68, 1, 1.1]
            )
            cv.addWeighted(area, 1, color, weight * fade, 0, dst=area, dtype=cv.CV_8U)

    return draw
