"""Separate the cool pigment from the warm stone and advect it along each plume."""

import itertools
from pathlib import Path

import braziers
import cv2 as cv
import light
import numpy as np
import thurible

# Each path runs from the ember to the last visible curl, in 960 x 540 space.
PATHS = {
    1: [
        [(78, 393), (95, 373), (104, 350), (83, 346)],
        [(167, 410), (185, 384), (208, 360)],
        [(238, 425), (265, 390)],
        [(238, 425), (249, 367), (265, 351), (271, 333)],
        [(337, 338), (332, 315), (323, 304)],
        [(369, 341), (346, 333), (334, 327)],
        [(344, 449), (322, 415)],
        [(387, 449), (372, 430)],
    ],
    2: [
        [(70, 393), (87, 372), (92, 348), (121, 335)],
        [(168, 410), (183, 385), (229, 354)],
        [(243, 428), (267, 398)],
        [(330, 426), (352, 397)],
    ],
    5: [
        [(176, 414), (187, 397), (202, 377), (219, 359)],
        [(166, 414), (166, 386)],
        [(884, 354), (888, 337), (880, 310), (874, 285), (880, 241)],
        [(904, 354), (910, 304), (910, 258)],
    ],
    7: [
        [(215, 434), (243, 424), (257, 410), (247, 378)],
        [(245, 434), (254, 418), (259, 401)],
        [(422, 383), (393, 350), (405, 329)],
        [(438, 355), (431, 332), (416, 320), (395, 301)],
        [(458, 356), (462, 335), (457, 323)],
        [(479, 382), (495, 354)],
        [(587, 430), (554, 402)],
        [(694, 435), (677, 415), (681, 395)],
        [(782, 431), (769, 412)],
        [(828, 367), (804, 357), (785, 350), (777, 332), (793, 322), (821, 322)],
    ],
    8: [
        [(618, 327), (609, 301), (590, 282), (562, 273)],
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


def plume(base, clean, path, width, phase, start, scene):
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
    # A wide key catches the outer vapour. Above the wick, separate grey
    # smoke from umber stone by the change in blue relative to warm red.
    rad = pad * (0.49 + 0.58 * np.minimum(1, along / (2 * pad)))
    corridor = np.clip(3.1 - 2.45 * np.sqrt(dist) / rad, 0, 1)
    b, _, r = cv.split(src.astype("f"))
    cool = cv.GaussianBlur(b - r, (0, 0), 1.7)
    key = np.clip((cool + 9) / 9, 0, 1) * np.clip((b - 30) / 22, 0, 1)
    if scene == 9:
        key = np.clip((cool + 10) / 9, 0, 1) * np.clip((b - 60) / 36, 0, 1)
    elif scene in (5, 8):
        key = np.clip((cool + 19) / 16, 0, 1) * np.clip((b - 39) / 27, 0, 1)
    # Do not remove or move the gold flame that anchors each plume.
    key *= np.clip((nodes[0, 1] - y + scale * 2) / (scale * 3), 0, 1)
    fill = clean[roi].astype("f")
    # The amber windows tint even the pale vapour. Compare the blue
    # difference to the repaired stone instead of rejecting warm wisps.
    change = src.astype("f") - fill
    blue_gain = cv.GaussianBlur(change[:, :, 0] - change[:, :, 2], (0, 0), 1.7)
    key = np.maximum(key, np.clip((blue_gain - 3) / 19, 0, 1) * np.clip((b - 36) / 35, 0, 1))
    matte = corridor * np.clip((nodes[0, 1] - y + scale * 2) / (scale * 3), 0, 1)
    # Lift only the optical density, never the texture of the background.
    high = np.maximum(b - fill[:, :, 0], 0) / np.maximum(205 - fill[:, :, 0], 70)
    chroma = np.clip((cool + 10) / 34, 0, 1)
    opacity = cv.GaussianBlur(np.clip(0.79 * high + 0.18 * chroma, 0, 0.92) * matte * key, (0, 0), 0.74)
    scatter = np.float32([214, 208, 189]) - fill
    # Use an extended velocity field to prevent wisps tearing at corners.
    sigma = pad * 0.25
    sx, sy = [
        cv.GaussianBlur(
            (np.interp(along + 7, arcs, v) - np.interp(along - 7, arcs, v)).astype("f"), (0, 0), sigma
        )
        / 14
        for v in nodes.T
    ]
    # A narrow thread keeps a plume connected where gold light blows
    # out its wisps. Two fine strands separate as the smoke cools.
    centre_x, centre_y = [np.interp(along, arcs, v).astype("f") for v in nodes.T]
    lateral = (x - centre_x) * sy - (y - centre_y) * sx
    girth = scale * 0.95 + 0.057 * along
    split = np.sin(along * 0.088 + phase) * girth * 0.85
    filament = np.exp(-(((lateral - split) / girth) ** 2)) + 0.42 * np.exp(
        -(((lateral + split) / (girth * 0.54)) ** 2)
    )
    filament *= np.clip(1.12 - along / length, 0, 1) * np.clip(1 - np.sqrt(dist) / (girth * 4), 0, 1)
    opacity = np.maximum(opacity, 0.17 * filament)
    speed = np.minimum(1, along / (1.45 * pad)) * min(pad * 0.72, length * 0.18)
    wave = along / (pad * 0.59) + phase
    sn, cs = np.sin(wave), np.cos(wave)
    delay = along / length * min(1.9, length / (scale * 43), 5.91 - start)
    hand = {369: 0, 591: 1}.get(path[0][0]) if scene == 1 else None
    period = 1.12 + 0.17 * float(np.sin(phase))

    def move(frame, t, weight):
        # The first visible wisp starts at its own flame. Do not dissolve
        # the original plume underneath it as it travels up the wall.
        if t <= start:
            return
        a = np.float32(t * 3.15)
        travel = weight * min(1, max(0, (5.65 - t) / 1.2))
        drift = (
            travel
            * speed
            * (0.58 * (sn * np.cos(a) - cs * np.sin(a)) + 0.31 * float(np.sin(phase + 2.17 * t)))
        )
        mx, my = x + sy * drift, y - sx * drift
        p = ((t - 6.8) / period) % 1

        def layer(f):
            offset = speed * (1.58 * travel * f)
            return cv.remap(opacity, mx - sx * offset, my - sy * offset, cv.INTER_LINEAR)

        mix = float(np.clip((p - 0.21) / 0.58, 0, 1))
        mix *= mix * (3 - 2 * mix)
        density = cv.addWeighted(layer(p), 1 - mix, layer(p - 1), mix, 0)
        front = np.clip((t - start - delay) / 0.31, 0, 1)
        density *= front * front * (3 - 2 * front)
        if hand is not None:
            # Move only the vapour. The fluting stays fixed behind the arm.
            _, _, (dx, dy) = braziers.pose(hand, t)
            density = cv.warpAffine(density, np.float32([[1, 0, dx], [0, 1, dy]]), density.shape[::-1])
        cv.addWeighted(
            frame[roi], 1, scatter * density[:, :, None], weight, 0, dst=frame[roi], dtype=cv.CV_8U
        )

    return move


def paths_for(scene):
    paths = PATHS[scene]
    if scene in (2, 9):
        paths = paths + [[(960 - x, y) for x, y in p] for p in paths]
    if scene == 2:
        paths[4] = [(894, 391), (886, 368), (863, 362), (861, 336)]
        paths[5] = [(794, 412), (765, 387), (727, 366)]
    if scene == 1:
        paths = paths + [
            [(883, 394), (877, 370), (883, 351), (900, 336)],
            [(791, 411), (780, 401), (755, 383)],
            [(717, 428), (698, 399), (693, 370)],
            [(624, 339), (621, 322)],
            [(591, 343), (578, 335)],
            [(616, 444), (636, 414)],
            [(576, 449), (590, 434)],
        ]
    return paths


def prepare(scene, base):
    if scene in (3, 4):
        return thurible.prepare(scene, base)
    paths = paths_for(scene)
    width = {1: 19, 2: 20, 5: 12, 7: 22, 8: 18, 9: 19}[scene]
    # Sparse lossless repair tiles contain only the stone, wood and glass
    # formerly hidden by the smoke. Restore them once, including overlaps.
    path = Path(__file__).with_name("plates") / f"{scene}.png"
    patch = cv.imread(str(path))
    rows, cols = np.nonzero(np.any(patch, axis=2))
    clean = base.copy()
    clean[rows, cols] = patch[rows, cols]
    if scene == 5:
        # The foreground bearer rig restores this patch before moving its
        # flames. Applying it twice would extinguish the moving torches.
        keep = cols > 800
        rows, cols = rows[keep], cols[keep]
    fixes = clean[rows, cols].astype("f") - base[rows, cols]

    def restore(frame, t, weight):
        frame[rows, cols] = cv.addWeighted(frame[rows, cols], 1, fixes, weight, 0, dtype=cv.CV_8U)

    moves = [restore]
    for i, p in enumerate(paths):
        start = light.ignition(scene, *p[0])
        moves.append(plume(base, clean, p, width, i * 2.37 + 0.4, start, scene))
    return moves
