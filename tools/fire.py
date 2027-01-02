"""A single ember branches at the sanctuary and carries fire to the wicks."""

from math import cos, sin

import cv2 as cv
import numpy as np

# Aisle stops use the exact left and right coordinates in each painting.
# The buildings are almost symmetric, but their lights are not.
RISE = [(0.25, 480, 445), (0.57, 465, 406), (0.93, 480, 370)]
ROUTES = {
    1: [
        (1.33, (370, 342), (592, 342)),
        (1.50, (338, 339), (626, 338)),
        (1.82, (238, 320), (723, 320)),
        (2.12, (148, 280), (813, 281)),
        (2.57, (69, 389), (893, 388)),
        (2.88, (168, 411), (793, 410)),
        (3.06, (201, 431), (762, 431)),
        (3.24, (244, 427), (719, 427)),
        (3.39, (268, 444), (694, 444)),
        (3.70, (344, 406), (615, 406)),
        (3.92, (386, 406), (575, 406)),
        (4.08, (414, 411), (549, 411)),
        (4.24, (444, 402), (518, 402)),
        (4.38, (455, 382), (506, 382)),
    ],
    2: [
        (1.84, (146, 281), (815, 281)),
        (2.32, (66, 389), (896, 390)),
        (2.72, (168, 412), (795, 412)),
        (2.93, (199, 433), (764, 433)),
        (3.16, (243, 430), (720, 430)),
        (3.36, (266, 447), (696, 446)),
        (3.68, (330, 426), (630, 426)),
        (4.07, (411, 445), (551, 445)),
    ],
}
# The two trails merge and follow the lower, middle and upper brass arms.
TIERS = [
    (4.50, 481, 372),
    (4.76, 454, 333),
    (4.88, 461, 316),
    (5.14, 505, 316),
    (5.23, 510, 333),
    (5.42, 494, 301),
    (5.58, 465, 301),
    (5.76, 471, 271),
    (5.91, 492, 271),
    (6.05, 481, 260),
]


# Finish lighting the chandelier before the sanctuary opens at 4.79 s.
# Scale both the moving paths and their corresponding wick cues together.
VESPERS_TEMPO = 0.78
ROUTES[1] = [(t * VESPERS_TEMPO, left, right) for t, left, right in ROUTES[1]]
TIERS = [(t * VESPERS_TEMPO, x, y) for t, x, y in TIERS]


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
    rise = [(t * VESPERS_TEMPO, x, y) for t, x, y in RISE] if scene == 1 else RISE
    paths = [rise]
    for side in (1, 2):
        path = [rise[-1]]
        if scene == 2:
            # Clear the rose window and turn toward the hanging lamps.
            direction = -1 if side == 1 else 1
            path.extend([(1.22, 480 + direction * 91, 308), (1.56, 480 + direction * 236, 266)])
        path.extend((stop[0], *stop[side]) for stop in ROUTES[scene])
        if scene == 1:
            path.append(TIERS[0])
        paths.append(path)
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
                        core,
                        tuple(point(at) + drift),
                        1,
                        round(189 * ease(1 - dt / 0.43)),
                        -1,
                        cv.LINE_AA,
                    )
            small = cv.resize(core, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA).astype("f")
            haze = cv.GaussianBlur(small, (0, 0), 2.4) * 2.5 + cv.GaussianBlur(small, (0, 0), 8) * 7
            glow = 0.68 * cv.resize(haze, area.shape[1::-1])
            color = glow[:, :, None] * np.float32([0.16, 0.68, 1.3]) + core[:, :, None] * np.float32(
                [0.68, 1, 1.1]
            )
            cv.addWeighted(area, 1, color, weight * fade, 0, dst=area, dtype=cv.CV_8U)

    return draw
