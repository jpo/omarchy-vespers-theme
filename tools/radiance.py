"""Glazing, projected light and sanctuary rays for the three cathedral interiors.

Masks are traced on the 960 x 540 studies. Use the native painting for the
lead, carving and floor texture. Only the scattered light is low frequency.
"""

from pathlib import Path

import cv2 as cv
import numpy as np
from fire import ease


def smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def polygon(points, blur=1):
    mask = np.zeros((540, 960), "f")
    cv.fillPoly(mask, [np.int32(points)], 1)
    return cv.GaussianBlur(mask, (0, 0), blur)


def color(mask, bgr):
    return mask[:, :, None] * np.float32(bgr)


GLASS = {
    2: [
        [
            (427, 375),
            (427, 268),
            (434, 230),
            (448, 205),
            (465, 192),
            (480, 185),
            (497, 192),
            (513, 206),
            (528, 233),
            (534, 267),
            (534, 375),
        ],
        [(226, 183), (227, 157), (241, 124), (241, 201)],
        [(324, 179), (325, 124), (332, 111), (335, 179)],
        [(626, 179), (626, 116), (637, 136), (638, 179)],
        [(719, 199), (719, 125), (732, 149), (736, 182)],
    ],
    9: [
        [(39, 395), (39, 84), (50, 96), (62, 132), (66, 179), (67, 391)],
        [(115, 423), (116, 195), (121, 165), (132, 149), (143, 168), (154, 203), (154, 426)],
        [(806, 424), (806, 200), (813, 171), (828, 147), (841, 167), (848, 218), (848, 423)],
        [(894, 395), (894, 192), (899, 134), (911, 103), (925, 82), (922, 393)],
    ],
}


def transmission(scene, base, x, y):
    """Colour the actual pieces of glass. Keep the painted lead and stone opaque."""
    dx = x - 480
    if scene == 2:
        r = np.hypot(dx, y - 237)
        sector = np.floor(np.arctan2(y - 237, dx) * 8 / np.pi + 8).astype(int)
        index = np.where(r < 45, sector, np.floor((dx + 53) / 15.3))
        palette = np.float32(
            [
                [0.27, 0.26, 1],
                [1, 0.54, 0.22],
                [0.29, 0.7, 1],
                [0.8, 0.97, 0.25],
                [0.42, 0.26, 1],
                [1, 0.53, 0.54],
                [0.23, 0.71, 1],
            ]
        )
        tint = palette[index.astype(int) % 7]
        tint[r < 8] = [0.76, 0.94, 1]
        # The centre opens like a flower. The answer travels down the
        # central lancet and out to its neighbours in mirrored pairs.
        start = np.where(y < 279, 1.32 + r * 0.024, 2.37 + (y - 279) * 0.006 + np.abs(index - 3) * 0.19)
        start = np.where(abs(dx) > 70, 3.12 + abs(dx) * 0.003, start)
    else:
        tint = np.where((dx < 0)[:, :, None], np.float32([1, 0.68, 0.18]), np.float32([0.2, 0.36, 1]))
        start = 1.06 + (abs(dx) - 340) * 0.007 + (y - 99) * 0.004 + (dx > 0) * 0.39
    repair = cv.imread(str(Path(__file__).with_name("plates") / f"{scene}.png"))
    clean = np.where(repair.any(axis=2)[:, :, None], repair, base)
    lights = []
    stained = np.zeros((540, 960, 3), "f")
    for outline in GLASS[scene]:
        x0, y0, w, h = cv.boundingRect(np.int32(outline))
        area = np.s_[y0 : y0 + h, x0 : x0 + w]
        native = np.s_[
            round(y0 * 8 / 3) : round((y0 + h) * 8 / 3), round(x0 * 8 / 3) : round((x0 + w) * 8 / 3)
        ]
        tile = clean[native].astype("f")
        size = tile.shape[1::-1]
        value = cv.cvtColor(tile, cv.COLOR_BGR2GRAY)
        # Local contrast separates small lead seams in the distant windows.
        key = smooth((value - 38 + 0.54 * (value - cv.GaussianBlur(value, (0, 0), 4))) / 72)
        key *= cv.resize(polygon(outline, 0.85)[area], size)
        dye = cv.resize(tint[area], size)
        glass = key[:, :, None] * (dye * 165 + tile * 0.29)
        lights.append((native, glass, cv.resize(start[area].astype("f"), size)))
        stained[area] = cv.resize(glass, (w, h), interpolation=cv.INTER_AREA)
    bloom = cv.GaussianBlur(stained, (0, 0), 12) * 0.68

    def light(frame, t, fade):
        for rect, glass, when in lights:
            tile = frame[rect]
            cv.add(
                tile, glass * (fade * smooth((t - when) / 0.66))[:, :, None], dst=tile, dtype=cv.CV_8U
            )
        return bloom * smooth((t - start) / 0.75)[:, :, None]

    return light, stained


def gilding(x, y, stone):
    """Gilded coffers catch from springline to keystone, back to front."""
    u = abs(x - 481)
    arrival = np.full_like(x, 10)
    ribs = np.zeros_like(x)
    for n, (height, radius, depth) in enumerate(
        [(273, 66, 50), (244, 78, 63), (223, 99, 95), (206, 135, 121), (162, 183, 163)]
    ):
        a = np.arctan2((height - y) / depth, u / radius)
        d = np.hypot((height - y) / depth, u / radius)
        band = smooth((a + 0.05) * 11) * smooth((0.24 - abs(1 - d)) * 14)
        ribs = np.maximum(ribs, band)
        pick = band > 0.002
        arrival[pick] = 3.03 + 0.33 * n + 0.53 * a[pick]
    leaf = smooth((stone - 60 + (stone - cv.GaussianBlur(stone, (0, 0), 2)) * 2) / 84)
    relief = ribs * (0.07 + 0.93 * leaf)
    # Leave room for the chandelier silhouette in the light pouring from above.
    screen = polygon(
        [
            (479, 0),
            (483, 0),
            (484, 250),
            (498, 268),
            (491, 281),
            (501, 301),
            (515, 331),
            (484, 356),
            (477, 356),
            (448, 331),
            (461, 303),
            (472, 279),
            (464, 267),
            (477, 248),
        ],
        1.5,
    )
    screen *= smooth((y - 221) / 24) * smooth((166 - stone) / 75)
    floor = smooth((y - 461) / 9) * smooth((35 + (y - 461) * 1.1 - u) / 13)
    marble = floor * (0.16 + 0.84 * smooth((stone - 63) / 94))

    def light(t):
        age = t - arrival
        burn = smooth(age / 0.38) * (0.6 + 0.76 * np.exp(-(((age - 0.32) / 0.28) ** 2)))
        spread = ease((t - 4.45) / 1.2)
        width = 14 + spread * (28 + y * 0.088)
        b = (x - 481 + (0.61 - 0.16 * spread) * (371 - y)) / width
        curtain = np.exp(-(b**2)) * (
            0.74
            + 0.23 * np.cos(8 * b + np.sin(4 * b))
            + 0.09 * np.cos(21 * b + 1.3)
            + 0.06 * np.cos(50 * b)
        )
        curtain *= (
            smooth((x - 315) / 34)
            * smooth((t - 4.69 - y * 0.00138) / 0.56)
            * smooth((471 - y) / 38)
            * (1 - screen)
            * (0.74 + 0.26 * leaf)
        )
        core = np.exp(-((u / 30) ** 2) - ((y - 371) / 31) ** 2) * ease((t - 5.05) / 0.43)
        foot = marble * smooth((t - 5.25 - (y - 461) * 0.003) / 0.36)
        return color(relief * burn, (80, 164, 232)) + color(curtain + core + foot, (168, 222, 255))

    return light


def rose(x, y, glass):
    import rosette

    # Project the rose onto the polished aisle. Invert it vertically and
    # widen the image towards the camera. Preserve the wheel's stone spokes.
    plane = np.s_[474:540, 202:758]
    f = y[plane] - 504
    dx = x[plane] - 480
    lens = 1 + 0.009 * f
    texture = cv.GaussianBlur(glass[191:284, 434:527], (0, 0), 0.63)

    def light(t):
        p = ease((t - 2.1) / 3.5)
        u = dx / (2.5 + p * 1.65) / lens + 19 * (1 - p)
        v = (f + 13 - 24 * p) / (0.55 + 0.26 * p) / lens
        cast = cv.remap(rosette.projected(texture, t), 80 + u, 80 - v, cv.INTER_LINEAR)
        cast *= smooth((78 - np.hypot(u, v)) / 4)[:, :, None]
        out = np.zeros_like(glass)
        out[plane] = cast * 1.04 + cv.GaussianBlur(cast, (0, 0), 8) * 0.31
        out[plane] *= smooth((147 + np.maximum(0, f + 2) * 3 - abs(dx)) / 8)[:, :, None]
        out[plane] *= smooth((f + 30) / 10)[:, :, None]
        return out * ease((t - 2.18) / 1.21)

    return light


def tree(x, y, glass, stone):
    from basilica import forest

    return forest(x, y, glass, stone)


def fringe():
    from basilica import motes

    drift = motes()

    # Pairs of pendant lights on the curved fringe kindle from the crown
    # towards the centre. They hang in front of the beams and above the cross.
    y, x = np.indices((150, 240), "f")
    bulbs = []
    for i in range(13):
        a = 1.47 - i * 1.47 / 12
        for sign in (-1, 1) if i < 12 else (1,):
            dx = x - 121 - sign * 82 * np.sin(a)
            dy = y - 59 - 36 * np.cos(a)
            r = dx * dx + 0.73 * dy * dy
            bulbs.append((4.12 + i * 0.072, np.exp(-r / 12) * 1.6 + np.exp(-r / 171) * 0.36))

    def illuminate(frame, t, fade):
        drift(frame, t, fade)
        tile = frame[920:1070, 1160:1400]
        power = sum(ease((t - at) / 0.24) * shape for at, shape in bulbs)
        cv.addWeighted(tile, 1, color(power, (87, 138, 165)), fade, 0, dst=tile, dtype=cv.CV_8U)

    return illuminate


def prepare(scene, base):
    y, x = np.indices((540, 960), "f")
    stone = cv.resize(base[:, :, 1], (960, 540), interpolation=cv.INTER_AREA).astype("f")
    if scene == 9:
        pendants = fringe()
    if scene == 1:
        bounce = gilding(x, y, stone)
    else:
        panes, glass = transmission(scene, base, x, y)
        bounce = rose(x, y, glass) if scene == 2 else tree(x, y, glass, stone)

    def move(frame, t, weight):
        if t < (3 if scene == 1 else 1):
            return
        fade = 1 - ease((t - (5.87 if scene == 1 else 5.22)) / (0.93 if scene == 1 else 1.58))
        field = bounce(t)
        if scene != 1:
            field += panes(frame, t, fade)
        flux = cv.resize(np.minimum(field, 235), base.shape[1::-1])
        headroom = cv.subtract((275, 275, 275, 0), frame, dtype=cv.CV_32F)
        cv.add(frame, cv.multiply(headroom, flux, scale=fade / 255), dst=frame, dtype=cv.CV_8U)
        if scene == 9:
            pendants(frame, t, fade)

    return move
