"""Separate the cool pigment from the warm stone and advect it along each plume."""

import itertools

import cv2 as cv
import numpy as np

# Each path runs from the ember to the last visible curl, in 960 x 540 space.
PATHS = {
    1: [
        [(78, 393), (95, 373), (104, 350), (83, 346)],
        [(167, 410), (185, 384), (208, 360)],
        [(238, 425), (265, 390)],
        [(337, 338), (324, 308)],
        [(369, 341), (349, 334)],
        [(344, 449), (322, 415)],
        [(387, 449), (372, 430)],
    ],
    2: [
        [(70, 393), (87, 372), (92, 348), (121, 335)],
        [(168, 410), (183, 385), (229, 354)],
        [(243, 428), (267, 398)],
        [(330, 426), (352, 397)],
    ],
    3: [
        [
            (733, 481),
            (718, 464),
            (703, 453),
            (698, 442),
            (678, 436),
            (681, 415),
            (661, 414),
            (640, 394),
            (614, 370),
        ]
    ],
    4: [
        [
            (685, 419),
            (700, 399),
            (715, 384),
            (708, 357),
            (682, 338),
            (651, 323),
            (615, 303),
            (595, 277),
            (603, 253),
            (623, 229),
            (599, 194),
            (592, 171),
            (563, 147),
            (530, 158),
        ]
    ],
    5: [[(884, 354), (880, 310), (874, 285), (880, 241)], [(904, 354), (910, 304), (910, 258)]],
    7: [
        [(227, 434), (257, 410), (247, 378)],
        [(422, 383), (393, 350), (405, 329)],
        [(438, 355), (416, 320), (395, 301)],
        [(479, 382), (495, 354)],
        [(587, 430), (554, 402)],
        [(694, 435), (677, 415), (681, 395)],
        [(782, 431), (769, 412)],
        [(828, 367), (782, 345), (816, 315)],
    ],
    8: [
        [(618, 327), (604, 290), (561, 272)],
        [(775, 343), (749, 312), (725, 265)],
        [(873, 376), (867, 357), (820, 326)],
        [(875, 351), (851, 309), (822, 293)],
    ],
    9: [
        [(57, 390), (78, 362), (111, 328)],
        [(161, 414), (166, 400)],
        [(238, 433), (262, 399)],
        [(326, 429), (346, 406), (367, 385)],
    ],
}


def plume(base, path, width, phase):
    scale = base.shape[1] / 960
    nodes = np.float32(path) * scale
    pad = width * scale
    x0, y0 = np.maximum(0, nodes.min(0) - pad * 1.6).astype(int)
    x1, y1 = np.minimum(base.shape[1::-1], nodes.max(0) + pad * 1.6).astype(int)
    roi = np.s_[y0:y1, x0:x1]
    src = base[roi]
    y, x = np.indices(src.shape[:2], np.float32)
    nodes -= (x0, y0)
    dist = np.full_like(x, 1e9)
    along = np.zeros_like(x)
    length = 0
    arcs = [0]
    for (a, b), (c, d) in itertools.pairwise(nodes):
        dx, dy = c - a, d - b
        size = np.hypot(dx, dy)
        u = np.clip(((x - a) * dx + (y - b) * dy) / size**2, 0, 1)
        r = (x - a - u * dx) ** 2 + (y - b - u * dy) ** 2
        along = np.where(r < dist, length + u * size, along)
        dist = np.minimum(dist, r)
        length += size
        arcs.append(length)
    plume_width = pad * (0.34 + 0.72 * np.minimum(1, along / (3 * pad)))
    mask = np.clip(3 - 3 * np.sqrt(dist) / plume_width, 0, 1)
    b, _g, r = cv.split(src.astype(np.float32))
    # The smoke is blue-grey even where a warm highlight shines through it.
    cool = cv.GaussianBlur(b - r, (0, 0), 2)
    matte = mask * np.clip((cool + 9) / 16, 0, 1)
    matte = cv.GaussianBlur(matte, (0, 0), 1.5)
    # Reconstruct the wall under translucent pigment, preserving fine etching.
    wall = cv.inpaint(
        cv.resize(src, None, fx=0.33, fy=0.33),
        (cv.resize(matte, None, fx=0.33, fy=0.33) > 0.22).astype("uint8"),
        4,
        cv.INPAINT_NS,
    )
    wall = cv.resize(wall, src.shape[1::-1], interpolation=cv.INTER_CUBIC)
    delta = (src.astype(np.float32) - wall) * matte[:, :, None]
    # Suppress dark fluting and brickwork in the lifted layer. Retain the
    # fine detail of the blue filaments, with a diffuse luminance component.
    neutral = cv.GaussianBlur(np.maximum(delta, -4), (0, 0), 3)
    blue_detail = (cool - cv.GaussianBlur(cool, (0, 0), 5)) * matte
    delta = neutral * 0.82 + blue_detail[:, :, None] * 1.25
    sigma = max(2, pad * 0.24)
    blur = lambda z: cv.GaussianBlur(z, (0, 0), sigma)
    sx, sy = [
        blur(np.interp(along + 5, arcs, v).astype("f") - np.interp(along - 5, arcs, v).astype("f")) / 10
        for v in nodes.T
    ]
    ramp = np.minimum(1, along / (1.6 * pad))
    speed = ramp * min(pad * 0.75, length * 0.18)
    wave = along / (pad * 0.72) + phase
    sn, cs = np.sin(wave), np.cos(wave)
    period = 1.35 + 0.24 * np.sin(phase)

    def move(frame, t, weight):
        # Overlapping transports keep flowing uphill without rewinding the smoke.
        a = np.float32(t * 2.6)
        drift = speed * (0.39 * (sn * np.cos(a) - cs * np.sin(a)) + 0.24 * float(np.sin(phase + 1.9 * t)))
        mx, my = x + sy * drift, y - sx * drift
        p = (t / period + phase) % 1
        layers = []
        for f in (p, p - 1):
            offset = speed * float(f) * 1.65
            layers.append(cv.remap(delta, mx - sx * offset, my - sy * offset, cv.INTER_LINEAR))
        new = cv.addWeighted(
            layers[0], 0.5 + 0.5 * np.cos(np.pi * p), layers[1], 0.5 - 0.5 * np.cos(np.pi * p), 0
        )
        cv.addWeighted(frame[roi], 1, new - delta, weight, 0, dst=frame[roi], dtype=cv.CV_8U)

    return move


def prepare(scene, base):
    paths = PATHS.get(scene, [])
    if scene in (1, 2, 9):
        paths = paths + [[(960 - x, y) for x, y in p] for p in paths]
    width = {3: 21, 4: 37, 5: 11}.get(scene, 19)
    return [plume(base, p, width, i * 2.37 + 0.4) for i, p in enumerate(paths)]
