"""Gaudí's branching piers, apertures and the air of the nave.

Architectural coordinates are measured on a 960 by 540 study, with the
left and right sides folded onto their common axis at the crucifix.
"""

from math import cos, pi, sin

import cv2 as cv
import numpy as np
from fire import ease


def ramp(a):
    a = np.clip(a, 0, 1)
    return a * a * (3 - 2 * a)


def foliage():
    """A cut-paper gobo, reprojected in the vault and on the marble."""
    rng = np.random.default_rng(931)
    gobo = np.ones((640, 768), "f")

    def twig(x, y, angle, length, n):
        start = np.float32((x, y))
        end = start + length * np.float32((cos(angle), sin(angle)))
        cv.line(gobo, np.int32(start), np.int32(end), 0.02, 1 + n)
        if n:
            for sign in (-1, 1):
                u = rng.uniform(0.44, 0.8)
                twig(
                    *(start + u * (end - start)),
                    angle + sign * rng.uniform(0.41, 1.03),
                    length * 0.66,
                    n - 1,
                )
            twig(*end, angle + rng.uniform(-0.32, 0.32), length * 0.63, n - 1)
        else:
            for sign in (-1, 1):
                center = start + (end - start) * rng.uniform(0.4, 0.9)
                a = angle + sign * rng.uniform(0.49, 1.1)
                axis = np.float32((cos(a), sin(a))) * rng.uniform(12, 32)
                across = np.array([-axis[1], axis[0]]) * rng.uniform(0.12, 0.26)
                # Each leaf has its own tilt, pointed tip and belly.
                cv.fillConvexPoly(
                    gobo,
                    np.int32(
                        [
                            center,
                            center + 0.26 * axis - across,
                            center + 0.55 * axis - across,
                            center + axis,
                            center + 0.48 * axis + across,
                            center + 0.24 * axis + across,
                        ]
                    ),
                    rng.uniform(0.02, 0.19),
                )

    for i in range(6):
        twig(384, 320, i * pi / 3 + 0.37, 151, 3)
    return cv.GaussianBlur(gobo, (0, 0), 1.48)


def piers(x, y, stone, glass, gobo):
    """Lift the window colours up the fluting and separate at each fork."""
    u = abs(x - 480)
    normal = np.zeros_like(x)
    index = np.zeros_like(x)
    cover = np.zeros_like(x)
    medal = np.zeros_like(x)
    # Distances from centre, half widths, height of capital, and the
    # actual forks of each shaft above the swollen knots of the piers.
    columns = [
        (286, 23, 117, 478, [(307, 321, 0, 11), (292, 294, 0, 7), (273, 255, 0, 17)]),
        (190, 17, 207, 472, [(205, 226, 15, 11), (194, 194, 35, 6), (179, 154, 0, 11)]),
        (143, 12, 264, 467, [(151, 160, 117, 5), (143, 139, 111, 5), (135, 119, 78, 9)]),
        (87, 11, 260, 470, [(95, 107, 138, 6), (87, 89, 94, 6), (79, 57, 0, 8)]),
    ]
    for i, (cx, r, h, bottom, forks) in enumerate(columns):
        # The trunks converge slightly at the top in perspective.
        s = (u - cx + (y - h) * 0.004) / r
        shaft = ramp((1 - abs(s)) * 10) * ramp((bottom - y) / 5) * ramp((y - h) / 10)
        knot = np.hypot((u - cx) / (1.65 * r), (y - h) / (1.55 * r))
        face = np.maximum(shaft, ramp((1 - knot) * 10))
        side = np.clip(s, -1, 1)
        for origin, end, top, width in forks:
            v = (h - y) / (h - top)
            n = (u - origin - (end - origin) * v) / width
            strip = ramp((1 - abs(n)) * 4) * ramp((v + 0.04) * 12) * ramp((1.03 - v) * 12)
            side = np.where(strip > face, n, side)
            face = np.maximum(face, strip)
        index = np.where(face > cover, i, index)
        normal = np.where(face > cover, side, normal)
        cover = np.maximum(cover, face)
        for a in [-1, 1]:
            cx0 = cx + a * r * 0.98
            medal += np.exp(-(((u - cx0) / (0.54 * r)) ** 2) - ((y - h + 5 * a) / (0.86 * r)) ** 2)
    # Keep the carved flutes and painted shadows visible through the wash.
    relief = stone - cv.GaussianBlur(stone, (0, 0), 3.8)
    relief = ramp((stone + 1.35 * relief - 21) / 87)
    facets = cover * (0.15 + 0.82 * relief) * (0.84 + 0.16 * normal)
    # Sample the original stained glass following the cylindrical surface.
    pane = cv.GaussianBlur(glass, (0, 0), 0.64)
    bend = np.arcsin(normal.clip(-1, 1))
    gx = np.where(x < 480, 133.0, 827.0).astype("f") + 9 * bend
    gy = 179 + 0.36 * y + 4 * bend + index * 10
    dye = np.where((x < 480)[:, :, None], np.float32((195, 128, 38)), np.float32((42, 86, 212)))
    arrival = (
        1.84
        + 0.155 * index
        + (x > 480) * 0.23
        + 0.00364 * (472 - y)
        + 0.09 * np.sin(bend * 3 + index * 2.34)
    )
    shade_u = 384 + (x - 480) * 0.92 + 6 * bend
    shade_v = 70 + y * 0.96 - 14 * bend + index * 18

    def project(t):
        p = ease((t - 1.88) / 4.76)
        key = cv.remap(pane, gx + 2 * sin(3 * p), gy + 25 * p, cv.INTER_LINEAR)
        dapples = cv.remap(
            gobo, shade_u + 86 * p, shade_v + 57 * p, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT
        )
        shadow = 1 - (1 - dapples) * ease((t - 2.98) / 1.23) * 0.72
        age = t - arrival
        lit = ramp(age / 0.49)
        front = np.exp(-(((age - 0.37) / 0.23) ** 2))
        wash = facets * lit * (0.93 * shadow + 0.92 * front)
        field = (key * 0.86 + dye * 0.37) * wash[:, :, None]
        gold = medal * lit * (0.32 + 0.69 * ease((t - 3.12) / 1.17)) * (0.79 + 0.36 * relief)
        field += gold[:, :, None] * np.float32([112, 169, 207])
        return field

    return project


def crown(x, y, stone):
    """Branching tracery follows each rib from the capitals to the oculi."""
    # Traced paths over the sunlit edges and the pointed vault panels.
    paths = [
        [(221, 115), (228, 88), (242, 75), (253, 79), (268, 115), (280, 170)],
        [(311, 210), (321, 133), (331, 81), (343, 53), (354, 13), (363, 0)],
        [(340, 260), (347, 174), (360, 96), (379, 31), (391, 0)],
        [(350, 263), (359, 206), (368, 173), (382, 157), (394, 171), (399, 213)],
        [(392, 257), (395, 155), (407, 61), (418, 31), (436, 18), (456, 13), (471, 13)],
        [(402, 259), (408, 170), (419, 101), (429, 75), (449, 63), (468, 53), (480, 52)],
        [(409, 267), (413, 186), (420, 145), (432, 113), (449, 91), (465, 80), (477, 73)],
        [(423, 258), (425, 199), (429, 169), (439, 149), (455, 132), (472, 120)],
        [(456, 254), (456, 193), (462, 153), (478, 118)],
    ]
    ribs = np.zeros_like(x)
    for path in paths:
        cv.polylines(ribs, [np.int32(path)], False, 1, 3)
    ribs = np.maximum(ribs, ribs[:, ::-1])
    ribs = cv.GaussianBlur(ribs, (0, 0), 1.6) + cv.GaussianBlur(ribs, (0, 0), 7)
    u = abs(x - 480)
    relief = ramp((stone + 1.7 * (stone - cv.GaussianBlur(stone, (0, 0), 2)) - 21) / 105)
    ribs *= 0.28 + 0.84 * relief
    # The pointed pendants between forks pick up the colour at their bases.
    gold = relief * ramp((210 - u) / 50) * ramp((200 - y) / 75)
    arrival = 3.01 + (270 - u) * 0.0038 + (209 - y) * 0.0012

    def light(t):
        age = t - arrival
        energy = ramp(age / 0.49) * (0.66 + 0.74 * np.exp(-(((age - 0.42) / 0.26) ** 2)))
        return (ribs * energy + gold * ease((t - 3.46) / 0.97) * 0.91)[:, :, None] * np.float32(
            [111, 173, 218]
        )

    return light


def skylights(x, y, gobo):
    """Three foreshortened apertures cast light through the dusty air."""
    dx = x - 480
    u = abs(dx)
    cover = np.ones_like(x)
    for outline in [
        [(445, 347), (480, 324), (516, 347), (510, 373), (494, 379), (462, 379), (448, 369)],
        [
            (465, 392),
            (477, 392),
            (480, 386),
            (483, 392),
            (496, 392),
            (496, 397),
            (483, 397),
            (482, 424),
            (478, 424),
            (477, 397),
            (465, 397),
        ],
    ]:
        cv.fillPoly(cover, [np.int32(outline)], 0)
    cover = cv.GaussianBlur(cover, (0, 0), 0.78)
    # A penumbra widens beneath the canopy. Keep the cross in silhouette.
    cover *= 1 - 0.89 * ramp((y - 349) / 15) * ramp((30 + (y - 349) * 0.20 - u) / 12)
    cover *= ramp((476 - y) / 37)
    # Narrow shafts from the carved bosses meet the canopy along the
    # nave. The dappled shadows turn with the leaves in the skylight.
    medallions = []
    for i, (a, h) in enumerate([(78, 263), (171, 209), (261, 124)]):
        path = 1 - u / a
        width = 8 + 25 * path.clip(0, 1)
        v = (y - h - (389 - h) * path) / width
        shafts = np.exp(-(v**2)) * ramp((path + 0.04) / 0.19) * ramp(u / 37)
        medallions.append((shafts, 3.57 + i * 0.21 + path.clip(0, 1) * 0.58, v))
    shafts = []
    for i, (h, r) in enumerate([(118, 10), (79, 12), (16, 16)]):
        d = y - h
        s = d.clip(0)
        disc = np.hypot(dx, 2.04 * d) / r
        width = r + s * (0.17 + 0.08 * i)
        shafts.append((disc, d, width, ramp(d / 15), 3.73 + 0.198 * i + 0.00172 * s))

    def light(t):
        p = ease((t - 3.7) / 2.18)
        beam = np.zeros_like(x)
        for i, (disc, d, width, base, arrival) in enumerate(shafts):
            age = t - arrival
            radius = 0.05 + 1.1 * ramp(age / 0.51)
            window = ramp((radius - disc) * 6) + 0.72 * np.exp(-((disc / 1.7) ** 2))
            # Angular texture is sampled at progressively smaller scales
            # as each cone opens, like a negative projected from the oculus.
            z = (dx + 0.04 * (i - 1) * d) / width
            shade = cv.remap(
                gobo,
                324 + 172 * z + p * 73,
                102 + 0.49 * d + 108 * i - 49 * p,
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REFLECT,
            )
            shafts_in_air = np.exp(-z * z) * (0.16 + 0.84 * shade)
            beam += ramp(age / 0.58) * (window + 0.365 * shafts_in_air * base)
        for band, arrival, v in medallions:
            beam += band * (0.33 + 0.075 * np.cos(9 * v + p * 2)) * ramp((t - arrival) / 0.62)
        # Light catches in the open spaces between trunks. Keep detail
        # in the apse by compressing overlapping pools of warm light.
        body = 1.26 * (1 - np.exp(-beam * 1.06))
        return (body * cover)[:, :, None] * np.float32([116, 169, 185])

    return light


def aisle(x, y, stone, glass, gobo):
    """Opposite windows slide across the inlaid floor and meet in white."""
    depth = y - 480
    lens = 1 + depth * 0.021
    u = (x - 480) / lens
    v = depth / lens
    floor = ramp(depth / 4) * ramp((96 + depth * 1.71 - abs(x - 480)) / 9)
    floor *= 0.61 + 0.48 * ramp((stone + 1.4 * (stone - cv.GaussianBlur(stone, (0, 0), 2)) - 74) / 124)
    panes = cv.GaussianBlur(glass, (0, 0), 0.89)

    def light(t):
        p = ease((t - 2.41) / 2.78)
        projection = np.zeros((*x.shape, 3), "f")
        for side, cx in [(-1, 134), (1, 827)]:
            a = u * side - 89 * (1 - 0.72 * p)
            key = cv.remap(panes, cx + a / 3.52, 386 - 7.2 * v, cv.INTER_LINEAR)
            projection += key * ease((t - 2.5 - 0.28 * side) / 0.98) * 1.22
        dapple = cv.remap(
            gobo,
            308 + u * 2.78 + 98 * ease((t - 3.24) / 3),
            535 - v * 4.91 + 49 * ease((t - 4) / 2.84),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT,
        )
        white = ease((t - 4.36) / 0.91) * np.exp(-((u / 53) ** 2))
        projection += white[:, :, None] * np.float32([94, 93, 78])
        return projection * (floor * (0.08 + 0.92 * dapple))[:, :, None]

    return light


def forest(x, y, glass, stone):
    # Keep expensive projections inside their physical bounds.
    field = np.zeros_like(glass)
    gobo = foliage()
    passes = []
    for area, func, args in [
        (np.s_[:480, 134:826], piers, (stone, glass, gobo)),
        (np.s_[:284, :], crown, (stone,)),
        (np.s_[:477, 186:774], skylights, (gobo,)),
        (np.s_[480:, :], aisle, (stone, glass, gobo)),
    ]:
        inputs = [a[area] if a is stone else a for a in args]
        passes.append((area, func(x[area], y[area], *inputs)))

    def move(t):
        field.fill(0)
        for area, light in passes:
            field[area] += light(t)
        return field

    return move


def motes():
    """Three focal planes of motes, carried on the wakes of the two doves."""
    rng = np.random.default_rng(8132)
    layers = []
    for n, z, sigma in [(2200, 0.41, 0.73), (630, 0.78, 1.22), (116, 1.5, 2.89)]:
        x = rng.uniform(-214, 214, n)
        y = rng.uniform(-57, 493, n)
        phase = rng.uniform(0, 2 * pi, n)
        speed = rng.uniform(5, 18, n)
        # Time since a wing crossed each position, and its vertical distance
        # from the flight path. A weak pair of vortices trails each bird.
        wake = []
        p = (x + 306) / 612
        for start, duration, h in [(0.48, 4.5, 295), (1.16, 4.81, 322)]:
            height = h - 174 * p + 26 * np.sin(2 * pi * p)
            wake.append((start + p * duration, (y - height) / 41))
        layers.append((x, y, phase, speed, z, sigma, wake, rng.uniform(0.27, 1, n)))

    def drift(frame, t, fade):
        if t < 2.15:
            return
        patch = frame[:1296, 480:2080]
        h, w = patch.shape[:2]
        glow = np.zeros((h, w), "f")
        for x, y, phase, speed, z, sigma, wake, strength in layers:
            dt = t - 3
            xx = x + z * (7 * np.cos(phase + dt * 1.1) + dt * 3)
            yy = y + z * (dt * speed + 6 * np.sin(phase + dt * 1.47))
            for arrival, d in wake:
                a = (t - arrival).clip(0)
                curl = np.exp(-d * d) * a * np.exp(-a * 1.7) * z
                xx += curl * d * 145
                yy += curl * 83 * np.sin(a * 4 + phase)
            # Light scatters most strongly in the expanding cones.
            cone = np.exp(-((xx / (21 + 0.35 * yy)) ** 2))
            scatter = cone * ramp((t - 3.6 - 0.0017 * yy) / 0.73) + 0.39 * ramp(
                (t - 2.15) / 1.62
            ) * np.exp(-((xx / 213) ** 2))
            energy = scatter * strength * ramp((475 - yy) / 98) * ramp(yy / 51)
            # Subpixel splats prevent twinkling when the dots cross a pixel.
            sx = 800 + xx * 8 / 3
            sy = yy * 8 / 3
            cols = sx.astype(int).clip(0, w - 2)
            rows = sy.astype(int).clip(0, h - 2)
            spots = np.zeros_like(glow)
            for i in (0, 1):
                for j in (0, 1):
                    k = abs(1 - i - (sx - cols)) * abs(1 - j - (sy - rows))
                    np.add.at(spots, (rows + j, cols + i), k * energy)
            glow += cv.GaussianBlur(spots, (0, 0), sigma) * (sigma**2 * 6.28)
        cv.addWeighted(
            patch, 1, glow[:, :, None] * np.float32([81, 134, 168]), fade, 0, dst=patch, dtype=cv.CV_8U
        )

    return drift
