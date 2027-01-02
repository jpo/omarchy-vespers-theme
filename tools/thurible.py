"""Incense rising from the cloister thurible and the chapel brazier.

All coordinates are relative to the native-resolution patches below.
"""

import itertools

import cv2 as cv
import numpy as np

REGIONS = {3: np.s_[940:1320, 1600:2000], 4: np.s_[240:1160, 1360:2000]}


def feather(shape, points, sigma):
    mask = np.zeros(shape[:2], np.float32)
    cv.fillPoly(mask, [np.int32(points).reshape(-1, 2)], 1)
    return cv.GaussianBlur(mask, (0, 0), sigma)


def chapel(base):
    src = base[REGIONS[4]]
    # The other side of the apse is a good clean plate, but the perspective
    # shifts the center of the arch a few pixels to the right at the floor.
    mirrored = cv.flip(base, 1)[240:1160, 1354:1994]
    mask = feather(
        src.shape,
        [
            40,
            190,
            60,
            148,
            82,
            87,
            161,
            54,
            242,
            90,
            273,
            137,
            312,
            143,
            311,
            212,
            370,
            229,
            357,
            296,
            339,
            304,
            379,
            403,
            379,
            518,
            401,
            554,
            488,
            550,
            511,
            597,
            580,
            626,
            602,
            797,
            568,
            867,
            516,
            882,
            440,
            882,
            474,
            795,
            421,
            753,
            375,
            708,
            334,
            649,
            192,
            593,
            171,
            476,
            208,
            386,
            194,
            326,
            161,
            260,
            156,
            235,
            104,
            226,
            78,
            195,
            69,
            225,
        ],
        7,
    )
    # Faint detached whorl against the entablature.
    mask = np.maximum(
        mask, feather(src.shape, [396, 202, 565, 201, 586, 274, 399, 274], 8)
    )
    # Preserve the entire brass rim.
    mask[878:] = 0
    mask[850:878, 454:508] = 1
    mask[876:878] *= np.float32([[0.72], [0.34]])
    return mirrored, mask


def cloister(base):
    src = base[REGIONS[3]]
    y, x = np.indices(src.shape[:2], np.float32)
    u, v = x.copy(), y.copy()
    # Extend the rear pilaster's fluting and the front plinth from the
    # undisturbed stone above and below the intervening smoke.
    v[(x < 108) & (y < 126)] %= 32
    middle = (x >= 86) & (x < 108) & (y >= 126)
    u[middle] = 68 + x[middle] % 15
    wall = (x >= 108) & (x < 254) & (y < 270)
    # Follow the slope of each mortar course in perspective.
    height = np.interp(x, [108, 254], [116, 139])
    row = (y - 95 - 0.105 * (x - 108)) / height
    across = (
        (x - 127) / (49 + np.clip(np.floor(row * 3), 0, 2) * 3)
        - (np.floor(row * 3) % 2) * 0.5
    ) % 1
    u[wall] = 179 + np.minimum(across[wall] * 47, (1 - across[wall]) * 47)
    v[wall] = 103 - ((1 - row[wall] * 3) % 1) * 25 + 0.09 * (u[wall] - 179)
    bottom = wall & (row > 0.62)
    u[bottom] = 124 + (x[bottom] - 120) % 33
    v[bottom] = 191 + ((row[bottom] - 0.63) * 96) % 31 + 0.36 * (u[bottom] - 121)
    front = (x >= 236) & (x < 321) & (y >= 191)
    v[front] = 276 + np.abs((y[front] + 0.18 * x[front]) % 42 - 21)
    u[front] = 239 + np.abs((x[front] + 0.1 * y[front]) % 28 - 14)
    edge = front & (x < 240)
    u[edge] = x[edge]
    side = front & (x >= 283)
    u[side] = 68 + (x[side] - 284) % 15
    v[side] = 172 + y[side] % 43
    molding = front & (y < 206 + 0.26 * (np.minimum(x, 285) - 236))
    u[molding] = x[molding]
    v[molding] = y[molding] + 118 + 0.13 * (np.minimum(x[molding], 285) - 236)
    chain = x >= 321
    v[chain] = 227 + (y[chain] - 227) % 30
    plate = cv.remap(src, u, v, cv.INTER_LINEAR)
    # Soften the texture joins while retaining the plinth and cornice edges.
    seam = wall & (np.abs(row - 0.62) < 0.02)
    plate[seam] = cv.GaussianBlur(plate, (7, 7), 1.6)[seam]
    mask = feather(
        src.shape,
        [
            45,
            48,
            73,
            33,
            91,
            58,
            130,
            62,
            160,
            113,
            240,
            124,
            249,
            159,
            227,
            202,
            296,
            201,
            318,
            257,
            343,
            280,
            362,
            319,
            354,
            355,
            343,
            352,
            317,
            320,
            271,
            310,
            209,
            264,
            168,
            226,
            164,
            205,
            127,
            197,
            122,
            158,
            89,
            144,
            67,
            105,
            45,
            85,
        ],
        4,
    )
    return plate, mask


# Curves through the major eddies from the point of ignition to the last wisp.
CURVES = {
    3: [
        (350, 349),
        (330, 310),
        (289, 294),
        (272, 266),
        (281, 232),
        (221, 237),
        (194, 210),
        (221, 151),
        (155, 168),
        (122, 132),
        (100, 83),
        (58, 59),
    ],
    4: [
        (476, 878),
        (529, 826),
        (548, 770),
        (513, 718),
        (446, 679),
        (472, 602),
        (396, 634),
        (297, 574),
        (225, 531),
        (217, 478),
        (319, 370),
        (262, 294),
        (190, 202),
        (136, 140),
        (57, 184),
    ],
}


def smooth(v, radius):
    # Low frequency fields can be filtered at quarter resolution.
    size = v.shape[1::-1]
    small = cv.resize(v, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)
    return cv.resize(
        cv.GaussianBlur(small, (0, 0), radius / 4), size, interpolation=cv.INTER_CUBIC
    )


def transport(scene, x, y):
    nodes = np.float32(CURVES[scene])
    nearest = np.full_like(x, np.inf)
    arc = np.zeros_like(x)
    length = 0
    tx, ty = np.zeros_like(x), np.zeros_like(x)
    for start, end in itertools.pairwise(nodes):
        d = end - start
        size = np.linalg.norm(d)
        u, v = d / size
        a, b = x - start[0], y - start[1]
        s = np.clip(a * u + b * v, 0, size)
        r = (a - s * u) ** 2 + (b - s * v) ** 2
        selected = r < nearest
        arc[selected] = length + s[selected]
        tx[selected], ty[selected] = u, v
        nearest[selected] = r[selected]
        length += size
    radius = 14 if scene == 3 else 31
    arc = smooth(arc, radius * 0.77)
    tx, ty = smooth(tx, radius), smooth(ty, radius)
    # Horizontal curl in the upper smoke should not back-propagate below
    # the ember. Anchor it both by distance along the curve and by height.
    rise = np.maximum(0, nodes[0, 1] - y)
    anchor = np.minimum(1, rise / (radius * 2.6))
    return arc, length, tx, ty, anchor, radius


def ease(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def prepare(scene, base):
    roi = REGIONS[scene]
    src = base[roi].astype(np.float32)
    patch, mask = (cloister if scene == 3 else chapel)(base)
    plate = src + (patch - src) * mask[..., None]
    # Estimate the blue-grey pigment's optical depth, rejecting displaced
    # architecture. Keep the fine strands and texture of the original.
    b, _g, r = cv.split(src)
    blue = np.clip((b - r + 8) / 19, 0, 1)
    density = np.clip((b - plate[:, :, 0]) / np.maximum(205 - plate[:, :, 0], 80), 0, 1)
    chroma = np.clip((b - r + 6) / 30, 0, 1)
    opacity = cv.GaussianBlur(blue * density, (0, 0), 0.6)
    # The offset flutes in the mirror would otherwise travel with the smoke.
    if scene == 4:
        opacity = 0.59 * opacity + 0.41 * chroma * smooth(opacity, 5) * 1.55
    opacity = np.clip(opacity * 1.4 - 0.2 * smooth(opacity, 6), 0, 1)
    y, x = np.indices(mask.shape, np.float32)
    arc, length, tx, ty, anchor, radius = transport(scene, x, y)
    tip = CURVES[scene][0]
    glow = np.exp(-((x - tip[0]) ** 2 + (y - tip[1]) ** 2) / (radius * 0.58) ** 2)
    paper = np.float32([212, 209, 191]) - plate
    phase = arc / (radius * 1.12)
    sn, cs = np.sin(phase), np.cos(phase)
    # Randomize the leading edge across the plume without introducing
    # any frame-to-frame noise.
    delay = (arc + (smooth(opacity, 4) * -0.65 + 0.35) * radius) / length

    def move(frame, t, weight):
        elapsed = max(0, t - 0.15)
        # The nearer, shorter plume reaches the back of the arcade first.
        front = elapsed / (3.85 if scene == 3 else 4.8)
        growth = ease((front - delay + 0.034) / 0.107) * ease(elapsed / 0.27)
        # Settle the flow into its painted position before the crossfade
        # restores the last fine strokes and the original stonework.
        travel = float(weight * ease((5.55 - t) / 1.34))
        a = t * 3.45
        drift = (
            radius
            * anchor
            * travel
            * (
                0.43 * (sn * float(np.cos(a)) - cs * float(np.sin(a)))
                + 0.26 * float(np.sin(t * 1.97))
            )
        )
        mx, my = x + drift * ty, y - drift * tx
        if scene == 3:
            # A gust catches the upper curl. The ember stays in the bowl.
            mx -= anchor * travel * 35 * ease((t - .43) / 1.25) * ease((4.65 - t) / 1.66)
        # Cross-faded flow phases advect continuously away from the source.
        p = (t / 1.03) % 1

        def layer(u):
            shift = anchor * (radius * 1.8 * travel * u)
            return cv.remap(opacity, mx - tx * shift, my - ty * shift, cv.INTER_LINEAR)

        mix = float(ease((p - 0.23) / 0.54))
        alpha = cv.addWeighted(layer(p), 1 - mix, layer(p - 1), mix, 0) * growth
        active = plate + paper * alpha[..., None]
        warm = glow * float(ease(t / 0.16))
        active += warm[..., None] * np.float32([5, 43, 111])
        cv.addWeighted(
            frame[roi], 1, active - src, weight, 0, dst=frame[roi], dtype=cv.CV_8U
        )

    return [move]
