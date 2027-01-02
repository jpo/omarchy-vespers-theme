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


def panes(scene, base, x, y):
    """Keep the lead opaque. Ignite the rose clockwise, then the lancets."""
    scale = base.shape[1] / 960
    if scene == 2:
        # The seven lancets, rose and four clerestory lights.
        outlines = [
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
        ]
        dx, dy = x - 480, y - 237
        angle = np.mod(np.arctan2(dx, -dy), 2 * np.pi)
        clock = 2.78 + np.floor(angle * 16 / (2 * np.pi)) * 0.061
        distance = np.hypot(dx, dy)
        clock = np.where(distance < 7, 2.59, clock)
        clock = np.where(y > 279, 3.73 + (y - 279) * 0.005, clock)
        clock = np.where(abs(dx) > 80, 3.48 + 0.0016 * abs(dx), clock)
        # Glass catches in individual sectors rather than an opaque wipe.
        palette = np.float32(
            [
                [0.69, 0.72, 1],
                [1, 0.86, 0.69],
                [0.67, 1, 0.86],
                [0.9, 0.77, 1],
                [0.55, 0.87, 1],
                [0.81, 0.72, 1],
                [1, 0.87, 0.76],
            ]
        )
        tint = palette[np.clip(((x - 427) / 15.33).astype(int), 0, 6)]
        tint[distance < 46] = palette[(np.floor(angle[distance < 46] * 8 / np.pi).astype(int) * 3) % 7]
        tint[abs(dx) > 80] = [0.72, 0.92, 1]
    else:
        outlines = [
            [(39, 395), (39, 84), (50, 96), (62, 132), (66, 179), (67, 391)],
            [(115, 423), (116, 195), (121, 165), (132, 149), (143, 168), (154, 203), (154, 426)],
            [(806, 424), (806, 200), (813, 171), (828, 147), (841, 167), (848, 218), (848, 423)],
            [(894, 395), (894, 192), (899, 134), (911, 103), (925, 82), (922, 393)],
        ]
        clock = 1.86 + (412 - y) * 0.0027 + np.where(x > 480, 0.25, 0)
        tint = np.where((x < 480)[:, :, None], np.float32([1, 0.83, 0.49]), np.float32([0.57, 0.59, 1]))
        # Use the same repaired glass as the smoke pass, so the light
        # does not reproduce the static plume in the original wallpaper.
        repair = cv.imread(str(Path(__file__).with_name("plates") / "9.png"))
        base = np.where(repair.any(axis=2)[:, :, None], repair, base)
    # Clip the emission to actual bright tesserae at wallpaper resolution.
    lamps = []
    for points in outlines:
        mask = polygon(points, 0.72)
        x0, y0, w, h = cv.boundingRect(np.int32(points))
        area = np.s_[y0 : y0 + h, x0 : x0 + w]
        rect = np.s_[
            round(y0 * scale) : round((y0 + h) * scale), round(x0 * scale) : round((x0 + w) * scale)
        ]
        src = base[rect].astype("f")
        shape = src.shape[1::-1]
        luma = cv.cvtColor(src, cv.COLOR_BGR2GRAY)
        threshold = 48 if scene == 2 else 42
        key = smooth((luma - threshold) / 62) * cv.resize(mask[area], shape)
        # Intensify the pigment underneath the actual smoke animation
        # without projecting the smoke painted into the source a second time.
        if scene == 9:
            key *= smooth((390 - y0 - np.arange(shape[1])[:, None] / scale) / 43)
        emission = key[:, :, None] * cv.resize(tint[area] ** 1.55, shape) * 115
        lamps.append(
            (rect, emission, cv.resize(clock[area].astype("f"), shape, interpolation=cv.INTER_NEAREST))
        )

    def light_glass(frame, t):
        tail = 1 - ease((t - 5.34) / 1.39)
        for rect, emission, start in lamps:
            energy = smooth((t - start) / 0.38) * tail
            patch = frame[rect]
            cv.add(patch, emission * energy[:, :, None], dst=patch, dtype=cv.CV_8U)

    return light_glass


def rose(x, y):
    # Trace seven coloured beams from the sill to the marble. The oblique
    # projection compresses sharply as the shafts hit the horizontal plane.
    field = np.zeros((540, 960, 3), "f")
    for i, tint in enumerate(
        [
            (63, 79, 136),
            (159, 127, 96),
            (73, 112, 97),
            (62, 63, 145),
            (47, 86, 111),
            (84, 62, 92),
            (102, 77, 63),
        ]
    ):
        axis = 434 + i * 15.5
        u = x - axis + 0.346 * (y - 373)
        beam = np.exp(-0.5 * (u / 5.85) ** 2) * (0.81 + 0.19 * np.cos(0.92 * u))
        beam *= smooth((y - 295) / 92) * smooth((499 - y) / 49)
        footprint = np.exp(-0.5 * ((x - axis + 39 + (y - 480) * 0.91) / 7.1) ** 2)
        footprint *= smooth((y - 475) / 5) * np.exp(-(((y - 488) / 23) ** 2))
        field += color(beam * 0.76 + footprint * 0.39, tint)
    field += color(
        np.exp(-(((x - 459 + 0.32 * (y - 374)) / 44) ** 2) - ((y - 368) / 101) ** 2), (31, 37, 42)
    )
    # Slim shafts from the upper side windows pass behind the piers.
    for side in (-1, 1):
        a = side * (x - 480)
        visible = smooth((y - 143) / 38) * smooth((430 - y) / 112)
        for origin, slope in [(245, 0.62), (151, 0.49)]:
            u = a - origin + slope * (y - 148)
            bands = np.exp(-0.5 * (u / 10) ** 2) * (0.63 + 0.37 * np.cos(0.39 * u))
            field += color(visible * bands * smooth((a - 36) / 28), (13, 23, 33))
    return field


def side_glass(x, y):
    """Sapphire and amber projected through the gaps between the piers."""
    field = np.zeros((540, 960, 3), "f")
    for side, tint in [(-1, (124, 70, 38)), (1, (35, 57, 123))]:
        a = side * (x - 480)
        opening = np.zeros_like(x)
        for lo, hi in [(78, 95), (117, 136), (155, 172), (215, 235), (252, 262)]:
            opening += smooth((a - lo) / 3) * smooth((hi - a) / 3)
        u = y + 0.93 * a
        bands = 0.14 + 0.6 * np.exp(-(((u - 511) / 13) ** 2)) + 0.84 * np.exp(-(((u - 555) / 21) ** 2))
        bands += 0.55 * np.exp(-(((u - 454) / 28) ** 2))
        bands *= 0.78 + 0.15 * np.cos(u * 0.28) + 0.07 * np.cos(u * 0.81)
        field += color(opening * bands * smooth((463 - y) / 44) * smooth((y - 178) / 82) * 1.45, tint)
        # Foreshortened reflections follow the widening marble aisle.
        f = (y - 480) / 60
        offset = (a - 78 - 74 * f) / (38 + 41 * np.clip(f, 0, 1))
        floor = np.exp(-(offset**2)) * smooth(f * 8)
        floor *= 0.70 + 0.19 * np.cos(offset * 12) + 0.11 * np.cos(offset * 34)
        field += color(floor * 1.37, tint)
        field += color(np.exp(-(((a - 389) / 71) ** 2) - ((y - 270) / 170) ** 2), np.float32(tint) * 0.18)
    return field


def sanctuary(scene, x, y):
    # Angular widths are measured from vertical. The altar star and the
    # suspended crucifix have different sightlines to their vaulted ceilings.
    cx, cy = (481, 371) if scene == 1 else (480, 395)
    u, v = x - cx, y - cy
    angle = np.degrees(np.arctan2(u, -v))
    radius = np.hypot(u, v)
    if scene == 1:
        rays = [
            (-117, 3),
            (-99, 2),
            (-82, 3),
            (-68, 2.7),
            (-51, 1.9),
            (-31, 4),
            (-9, 2),
            (4, 2.7),
            (32, 3.7),
            (53, 2),
            (64, 3.5),
            (79, 2.1),
            (94, 2),
            (111, 2.8),
        ]
        edge = 169 + np.clip(-v - 148, 0, 95) * 0.36
        aisle = smooth((edge - abs(u)) / 19) * smooth((y - 38) / 124)
        floor_start = 462
    else:
        rays = [
            (-161, 2),
            (-135, 2),
            (-117, 5),
            (-83, 4),
            (-66, 3),
            (-46, 2),
            (-32, 3),
            (-18, 2.1),
            (-8, 1.35),
            (-2, 0.9),
            (4, 0.85),
            (11, 1.4),
            (22, 2.1),
            (38, 2.3),
            (56, 3),
            (69, 4),
            (82, 2),
            (115, 4),
            (141, 2),
            (161, 2),
        ]
        edge = 80 + np.clip(-v - 125, 0, 145) * 0.16
        aisle = smooth((edge - abs(u)) / 8) * smooth((y + 42) / 89)
        floor_start = 481
    fan = np.zeros_like(x)
    for direction, width in rays:
        fan += np.exp(-0.5 * ((angle - direction) / width) ** 2)
    fan *= 0.84 + 0.10 * np.sin(angle * 3.8) + 0.06 * np.sin(angle * 8.7)
    rays = fan * aisle * smooth((floor_start - y) / 27) * smooth(radius / 39)
    # Keep the Cross, canopy and pendant fixtures dark against the rays.
    if scene == 9:
        shade = polygon(
            [(446, 348), (480, 324), (515, 348), (512, 368), (500, 378), (460, 378), (448, 368)], 1.4
        )
        shade += polygon(
            [
                (465, 392),
                (477, 392),
                (480, 386),
                (483, 392),
                (495, 392),
                (495, 397),
                (483, 397),
                (482, 424),
                (478, 424),
                (477, 397),
                (465, 397),
            ],
            0.6,
        )
        occlusion = 1 - np.clip(shade, 0, 1)
    else:
        angel = polygon(
            [
                (323, 363),
                (332, 343),
                (340, 342),
                (355, 365),
                (369, 352),
                (375, 363),
                (355, 380),
                (357, 405),
                (323, 405),
            ],
            2,
        )
        occlusion = 1 - 0.78 * (angel + angel[:, ::-1])
        rays *= smooth((337 - radius) / 133)
    glare = np.exp(-((radius / 36) ** 2)) + 0.58 * np.exp(-((radius / 8) ** 2))
    halo = np.exp(-((u / (edge * 0.8)) ** 2) - ((v + 62) / 148) ** 2)
    body = color((1.04 * rays + 0.68 * glare + 0.09 * halo) * occlusion, (106, 167, 193))
    if scene == 9:
        for centre in [18, 118]:
            body += color(np.exp(-((u / 25) ** 2) - ((y - centre) / 13) ** 2), (54, 92, 109))
    else:
        body += color(np.exp(-(((u + 0.70 * (308 - y)) / 30) ** 2) - ((y - 141) / 166) ** 2), (16, 29, 37))
    footprint = np.exp(-((u / 48) ** 2) - ((y - floor_start - 26) / 33) ** 2) * smooth(
        (y - floor_start + 7) / 12
    )
    # Dimming the spaces between the shafts retains their shape against
    # the bright gold apse. Leave the source and carved silhouettes intact.
    shadows = aisle * smooth((floor_start - y) / 22) * smooth(radius / 34) * occlusion
    shadows *= np.exp(-(((v + 75) / 179) ** 2)) * np.clip(1 - 1.2 * rays, 0, 1)
    return body, color(footprint, (95, 152, 183) if scene == 1 else (24, 42, 55)), radius, shadows


def prepare(scene, base):
    y, x = np.indices((540, 960), "f")
    panes_on = panes(scene, base, x, y) if scene in (2, 9) else None
    glass = rose(x, y) if scene == 2 else side_glass(x, y) if scene == 9 else None
    if scene in (1, 9):
        body, reflection, radius, shadows = sanctuary(scene, x, y)
        # Deep carvings and unlit faces of columns interrupt the shafts.
        # Retain the painted variation rather than whitening the entire surface.
        stone = cv.resize(base[:, :, 1], (960, 540), interpolation=cv.INTER_AREA).astype("f")
        relief = np.clip(0.77 + (stone - cv.GaussianBlur(stone, (0, 0), 5)) * 0.007, 0.28, 1.07)
        body *= relief[:, :, None]
        reflection *= relief[:, :, None]
    # Diffuse illumination follows the canvas texture. Screen blending
    # prevents rays from flattening the bright paint to solid white.
    size = base.shape[1::-1]

    def move(frame, t, weight):
        if t < 1.8 or t >= 6.78:
            return
        if panes_on:
            panes_on(frame, t)
        if scene == 2:
            amount = ease((t - 3.56) / 1.2) * (1 - ease((t - 5.25) / 1.36))
            field = glass * amount
        else:
            start = 4.79 if scene == 1 else 3.55
            rise = smooth((t - start - radius * 0.00137) / 0.50)
            fade = 1 - ease((t - (5.75 if scene == 1 else 5.14)) / (1 if scene == 1 else 1.47))
            field = body * (rise * fade)[:, :, None] + reflection * (ease((t - start - 0.36) / 0.48) * fade)
            if t > start:
                shade = 1 - (0.23 if scene == 1 else 0.27) * rise * fade * shadows
                cv.multiply(frame, cv.resize(cv.merge([shade] * 3), size), dst=frame, dtype=cv.CV_8U)
            if glass is not None:
                field += glass * (ease((t - 2.35) / 1.62) * (1 - ease((t - 5.13) / 1.56)))
        if not field.any():
            return
        flux = cv.resize(field, size)
        headroom = cv.subtract((273, 273, 273, 0), frame, dtype=cv.CV_32F)
        cv.add(frame, cv.multiply(headroom, flux, scale=1 / 255), dst=frame, dtype=cv.CV_8U)

    return move
