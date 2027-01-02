"""Life in the side niches and loose gold leaf from the coffered vault."""

import cv2 as cv
import numpy as np
from fire import ease


def saint(base, index):
    # Each head already faces the altar in profile. Pivot under the jaw
    # and follow with the shoulder, keeping the heavy outer robes anchored.
    x0, cx, cy, outline = [
        (
            50,
            96,
            89,
            [
                (88, 76),
                (90, 59),
                (101, 50),
                (112, 52),
                (120, 62),
                (117, 79),
                (110, 86),
                (101, 83),
                (99, 91),
                (92, 93),
            ],
        ),
        (
            2320,
            91,
            110,
            [
                (70, 89),
                (76, 81),
                (85, 76),
                (98, 79),
                (104, 88),
                (103, 100),
                (109, 106),
                (94, 114),
                (88, 109),
                (78, 107),
                (73, 99),
            ],
        ),
    ][index]
    area = np.s_[600:800, x0 : x0 + 180]
    original = base[area]
    mask = np.zeros(original.shape[:2], "uint8")
    cv.fillPoly(mask, [np.int32(outline)], 255, cv.LINE_AA)
    clean = cv.inpaint(original, cv.dilate(mask, np.ones((3, 3), "uint8")), 4, cv.INPAINT_TELEA)
    alpha = cv.GaussianBlur(mask, (5, 5), 0.8).astype("f") / 255
    y, x = np.indices(mask.shape, "f")
    shoulders = np.exp(-(((x - cx) / 30) ** 2) - ((y - cy - 8) / 19) ** 2)
    direction = 1 - 2 * index

    def move(frame, t, weight):
        age = t - 0.28 * index
        bow = ease((age - 1.62) / 1.47) * (1 - ease((age - 4.95) / 1.44))
        if not bow:
            return
        patch = frame[area]
        body = cv.remap(
            clean, x - direction * 3 * bow * shoulders, y - 3 * bow * shoulders, cv.INTER_CUBIC
        )
        turn = cv.getRotationMatrix2D((cx, cy), -direction * 24 * bow, 1)
        turn[:, 2] += np.float32([direction * 2, 4]) * bow
        matte = cv.warpAffine(alpha, turn, (180, 200))
        head = cv.warpAffine(original, turn, (180, 200), flags=cv.INTER_CUBIC)
        # Reflected fire catches the marble cheek and the near shoulder.
        glow = (matte * 0.38 + shoulders * 0.21) * bow
        detail = cv.blendLinear(body, head, 1 - matte, matte)
        change = detail.astype("f") - original + glow[:, :, None] * detail
        cv.addWeighted(patch, 1, change, min(1, bow * 5), 0, dst=patch, dtype=cv.CV_8U)

    return move


def leaf(base):
    """Send foil from the brightest carvings into a spiral around the apse."""
    rng = np.random.default_rng(138)
    # Start on a fleck of gold from the actual arch. Different depths give
    # the larger leaves a wider orbit and a slower descent.
    art = cv.resize(base, (960, 540), interpolation=cv.INTER_AREA)
    y, x = np.indices(art.shape[:2])
    rib = np.hypot((x - 481) / 182, (y - 157) / 151)
    yy, xx = np.where((abs(rib - 1) < 0.19) & (y < 155) & (art[:, :, 2] > 142))
    pick = rng.choice(len(xx), 490)
    xx, yy = xx[pick], yy[pick]
    depth = rng.uniform(0.2, 1, len(xx)) ** 2
    phase = rng.uniform(0, 2 * np.pi, len(xx))
    start = 2.52 + rng.uniform(0, 1.35, len(xx)) + 0.62 * (1 - yy / 155)
    duration = 1.8 + 0.67 * depth

    # Uneven, curling quadrilaterals. Foreshortening and diffuse glints
    # share the same tumbling normal, so no random frame noise is needed.
    def move(frame, t, weight):
        if t < 2.52:
            return
        p = (t - start) / duration
        active = np.where((p > 0) & (p < 1))[0]
        if not len(active):
            return
        progress = np.clip(p, 0, 1)
        orbit = progress * (np.pi * 1.87 + depth * 1.23)
        radius = (xx - 481) * (1 - progress) ** 0.81
        bx = 481 + radius * np.cos(orbit) + 19 * np.sin(phase + p * 7) * np.sin(p * np.pi)
        by = yy + (370 - yy) * progress**1.45 + 0.26 * radius * np.sin(orbit) + 7 * np.sin(p * 9 + phase)
        turn = phase + 9 * p
        tilt = np.cos(turn * 1.66)
        size = (1.15 + depth * 4.7) * (1 - 0.44 * progress)
        dx = size * np.cos(turn)
        dy = size * np.sin(turn)
        tile = frame[:1110, 670:1890]
        field = np.zeros(tile.shape[:2], "uint8")
        for j in active:
            pos = np.array([bx[j] * 8 / 3 - 670, by[j] * 8 / 3])
            axis = np.array([dx[j], dy[j]])
            side = np.array([-dy[j], dx[j]]) * tilt[j] * 0.74
            hull = [pos - axis, pos + side, pos + axis + side * 0.21, pos - side * 0.58]
            strength = ease(p[j] * 8) * ease((1 - p[j]) * 5)
            cv.fillConvexPoly(
                field,
                np.int32(np.array(hull) * 16),
                round(strength * (64 + 190 * abs(tilt[j]))),
                cv.LINE_AA,
                4,
            )
        halo = cv.GaussianBlur(field, (13, 13), 3.5)
        light = (field.astype("f") + 1.3 * halo)[:, :, None] * np.float32([0.38, 0.83, 1.24])
        cv.addWeighted(tile, 1, light, ease((6.66 - t) / 0.66), 0, dst=tile, dtype=cv.CV_8U)

    return move
