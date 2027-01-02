"""Hinged panes and the aperture they leave in the nave's west wall."""

from math import cos, exp, pi, sin

import cv2 as cv
import numpy as np
from fire import ease

# Sixteen long panes, numbered clockwise from just below the horizontal.
# The upper right, upper left, and lower right panes leave the wheel.
RELEASE = {14: 3.08, 9: 3.45, 1: 3.83}
CENTER = (1281, 632)
# Ruby, goldenrod, deep blue, jade repeat across opposing bays.
DYES = np.float32(
    [
        [0.36, 0.48, 1],
        [0.18, 0.69, 1],
        [0.7, 0.84, 0.22],
        [1, 0.63, 0.34],
        [0.38, 0.23, 1],
        [0.18, 0.57, 1],
        [0.85, 0.68, 0.23],
        [1, 0.55, 0.33],
        [0.28, 0.68, 1],
        [1, 0.6, 0.22],
        [0.42, 0.34, 1],
        [0.14, 0.72, 0.99],
        [1, 0.58, 0.45],
        [0.65, 0.88, 0.22],
        [0.2, 0.32, 1],
        [0.22, 0.68, 1],
    ]
)


def schedule(i, t):
    # Alternate short and long petals. The wave begins at the top and
    # runs down both sides, then closes in the opposite direction.
    delay = (1 + sin((i + 0.5) * pi / 8)) * 0.19 + (i % 2) * 0.14
    rise = ease((t - 1.92 - delay) / 1.02)
    closed = ease((t - 4.54 + delay) / 1.12)
    if i in RELEASE:
        flight = ease((t - RELEASE[i]) / 0.39)
        return rise, rise * (1 - ease((t - 5.12 + delay * 0.6) / 0.89)), flight
    return rise * (1 - closed), rise * (1 - closed), 0


def project(i, t, swing):
    """Rotate a rigid pane out of the wall about its outer tip."""
    theta = pi * (0.86 - 0.13 * (i % 2)) * swing
    # Four corners in local coordinates, relative to the hinge.
    u = np.float32([-72, 4, 4, -72])
    v = np.float32([-16, -16, 16, 16])
    tilt = 0.31 * sin(i * 0.85 + t * 1.25) * swing
    radial = u * cos(theta) + v * sin(tilt) * sin(theta) + 91
    z = -u * sin(theta) + v * sin(tilt) * cos(theta) + swing * (62 + 10 * sin(i * 1.4 + t))
    tangent = v * cos(tilt) + 0.15 * u * swing * sin(i * 0.5)
    magnification = 360 / (360 - z)
    angle = (i + 0.5) * pi / 8
    return (
        np.column_stack(
            (radial * cos(angle) - tangent * sin(angle), radial * sin(angle) + tangent * cos(angle))
        )
        * magnification[:, None]
    )


def extract(base, i):
    # Follow the stone cusp and leave the black lead on the fixed tracery.
    a = (i + 0.5) * pi / 8
    v, u = np.indices((64, 152), "f") / 2
    u += 19
    v -= 16
    src = cv.remap(
        base, CENTER[0] + u * cos(a) - v * sin(a), CENTER[1] + u * sin(a) + v * cos(a), cv.INTER_LINEAR
    )
    luma = cv.cvtColor(src, cv.COLOR_BGR2GRAY).astype("f")
    half = [(25, 1.9), (31, 3.9), (47, 7.1), (66, 10.3), (74, 10.1), (82, 6.8), (91, 0.6)]
    edge = np.float32(half + [(x, -y) for x, y in reversed(half)])
    shape = np.zeros_like(u)
    cv.fillPoly(shape, [np.int32((edge - [19, -16]) * 2)], 1)
    matte = cv.GaussianBlur(shape, (7, 7), 1.18)
    # Scattered gold leaf on the bevel, ruby and sapphire behind it.
    rim = matte - cv.erode(matte, np.ones((6, 6), "f"))
    contrast = np.clip((luma - 38) / 90, 0.05, 1.35)[:, :, None]
    pigment = src * 0.51 + contrast * DYES[i] * 183 + rim[:, :, None] * np.float32([68, 148, 204])
    return np.dstack((np.clip(pigment, 0, 255) * matte[:, :, None], matte)), luma


def paint(base):
    panes = [extract(base, i) for i in range(16)]
    # The separate matte for each opening also lets three new panes grow
    # back into place from the outside edge after their butterflies leave.
    field = 224
    cx, cy = CENTER
    region = np.s_[cy - field : cy + field, cx - field : cx + field]
    y, x = np.indices((2 * field, 2 * field), "f") - field
    r = np.hypot(x, y)
    holes = []
    source = np.float32([[0, 0], [152, 0], [152, 64], [0, 64]])
    for i, (tile, _) in enumerate(panes):
        mat = cv.getPerspectiveTransform(source, field + project(i, 0, 0))
        holes.append(cv.warpPerspective(tile[:, :, 3], mat, x.shape))
    daylight = np.float32([192, 236, 255]) + np.exp(-((r / 55) ** 2))[:, :, None] * np.float32(
        [53, 17, 0]
    )

    def unfold(frame, t):
        if not 1.92 < t < 6.01:
            return
        light = np.zeros_like(r)
        sheets = []
        for i, (tile, _) in enumerate(panes):
            swing, opened, depart = schedule(i, t)
            if not opened:
                continue
            glow = ease(opened * 2.6)
            if depart:
                glow = np.clip((opened * 119 - r + 17) / 24, 0, 1)
            light += holes[i] * glow
            if depart >= 1:
                continue
            corners = project(i, t, swing)
            origin = corners.min(axis=0).astype(int) - 3
            size = corners.max(axis=0).astype(int) - origin + 4
            mat = cv.getPerspectiveTransform(source, corners - origin.astype("f"))
            layer = cv.warpPerspective(tile, mat, tuple(size))
            gleam = exp(-(((swing - 0.73) / 0.13) ** 2))
            layer[:, :, :3] *= 0.83 + 0.17 * swing + 0.54 * gleam
            layer *= ease(opened * 6) * (1 - depart)
            ox, oy = field + origin
            rect = np.s_[oy : oy + size[1], ox : ox + size[0]]
            sheets.append((rect, layer))
        area = frame[region]
        out = area.astype("f")
        out += (daylight - out) * light[:, :, None]
        out += cv.GaussianBlur(light, (0, 0), 9)[:, :, None] * np.float32([23, 52, 79])
        # Thin coloured penumbra as the panes swing against the stone.
        shade = np.zeros_like(out)
        for rect, layer in sheets:
            shade[rect] += layer[:, :, :3]
        out += cv.GaussianBlur(shade, (0, 0), 10) * 0.52
        for rect, layer in sheets:
            out[rect] = out[rect] * (1 - layer[:, :, 3:]) + layer[:, :, :3]
        area[:] = np.clip(out, 0, 255)

    return unfold, {i: panes[i][1] for i in RELEASE}


def projected(texture, t):
    """Folded panes refract beyond the rim as sunlight fills open slots."""
    canvas = np.zeros((161, 161, 3), "f")
    canvas[34:127, 34:127] = texture
    if not 1.92 < t < 6.01:
        return canvas
    white = np.float32([152, 198, 224])
    for i in range(16):
        swing, opened, depart = schedule(i, t)
        if not opened:
            continue
        # Reproject each pane onto the light field, separate from its
        # optical position as seen by the viewer. Soften the penumbra at
        # grazing angles before foreshortening the field on the marble.
        quad = 80 + project(i, 0, 0) * 0.375
        mask = np.zeros(canvas.shape[:2], "f")
        cv.fillConvexPoly(
            mask, np.int32(np.vstack([quad[[0, 3]].mean(axis=0), quad[1], quad[2]]) * 16), 1, shift=4
        )
        mask = cv.GaussianBlur(mask, (5, 5), 0.8)[:, :, None]
        pane = canvas * mask
        canvas += (white - canvas) * mask * (ease(opened * 2) * 0.74)
        mat = cv.getPerspectiveTransform(quad, 80 + project(i, t, swing) * 0.375)
        canvas += cv.warpPerspective(pane, mat, (161, 161)) * (1 - depart) * swing * 1.4
    return canvas
