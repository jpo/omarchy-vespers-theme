"""The cloister gust and the last boat on the Arno."""

from itertools import pairwise
from math import cos, sin, tau

import cv2 as cv
import numpy as np
from arno import _WATER


def _boat(base):
    # The foreground treetops and roofs interrupt the entire passage.
    # Use the same waterline as the painted reflections.
    mask = np.zeros((576, 2560), np.uint8)
    for line in _WATER:
        cv.fillPoly(mask, [np.asarray(line, np.int32)], 255)
    luma = cv.cvtColor(base[864:], cv.COLOR_BGR2GRAY)
    matte = cv.GaussianBlur(mask, (3, 3), 0.65) / np.float32(255)
    matte *= np.clip((luma.astype("f") - 28) / 49, 0, 1)
    yy, xx = np.mgrid[-50:50, -58:152].astype("f")
    ink = (17, 21, 24)
    teak = (38, 55, 81)
    gold = (85, 152, 221)

    def move(frame, t, weight):
        # Slip from behind the boughs, then turn in towards the near bank.
        beat = tau * 0.68 * t
        x = 2090 - 104 * t - 2 * sin(beat)
        y = 460 - 16 * t + 3.1 * max(0, t - 3.75) ** 3 + 0.7 * cos(beat)
        if x < 1220 or y > 520 or weight <= 0:
            return
        left, top = round(x) - 58, round(y) - 50
        part = np.s_[top : top + 100, left : left + 210]
        canvas = frame[864:][part]
        boat = canvas.copy()
        dx, dy = xx + round(x) - x, yy + round(y) - y
        # The V spreads astern. Inside it the wash scatters the reflected
        # lamps, then smooths out into the untouched river.
        slope = 0.153 - 0.09 * max(0, t - 3.75) ** 2
        wake = np.maximum(0, dx + 31)
        cross = dy - dx * slope
        splash = np.exp(-((np.abs(cross) - 0.138 * wake) ** 2) / 3.4)
        wake_alpha = np.clip(1 - wake / 177, 0, 1) * np.clip(wake * 0.14, 0, 1)
        scattered = np.sin(dx * 0.37 + cross * 0.98 + t * 4.9) * np.cos(cross * 2.5 + t * 3.4)
        foam = wake_alpha * (
            splash * (0.45 + scattered) + 0.22 * scattered * (np.abs(cross) < 0.13 * wake)
        )
        shadow = np.exp(-(((cross - 4) / 4.4) ** 2) - (dx / 28) ** 4)
        amber = np.exp(-(((dx + 22) / 8) ** 2) - ((dy + 14) / 8) ** 2)
        reflection = np.exp(-(((dx + 22 + 2.1 * scattered) / 3.4) ** 2) - ((dy - 6) / 10) ** 2)
        light = amber + reflection * (dy > -2) * (0.62 + 0.46 * scattered)
        boat[:] = np.clip(
            boat * (1 - 0.54 * shadow[:, :, None])
            + foam[:, :, None] * np.float32([39, 51, 59])
            + light[:, :, None] * np.float32([65, 155, 244]),
            0,
            255,
        )

        def path(points, color, width=0):
            pts = np.array(
                [(round((a + x - left) * 16), round((b + y - top + a * slope) * 16)) for a, b in points],
                np.int32,
            )
            if width:
                cv.polylines(boat, [pts], False, color, width, cv.LINE_AA, 4)
            else:
                cv.fillPoly(boat, [pts], color, cv.LINE_AA, 4)

        # Flat-bottomed barchetto; the boatman braces against a sweep.
        path([(-37, -8), (-25, -6), (24, -6), (34, -9), (27, -1), (20, 1), (-26, 1)], ink)
        path([(-33, -6), (-19, -5), (30, -6), (22, -3), (-23, -2)], teak)
        path([(-35, -7), (-22, -5), (8, -5)], gold, 1)
        path([(-22, -5), (-22, -16)], ink, 1)
        path([(-25, -14), (-22, -17), (-19, -14), (-20, -10), (-24, -10)], ink)
        path([(-23, -14), (-21, -14), (-21, -11), (-23, -11)], (191, 243, 255))
        lean = 3.7 * sin(beat)
        head = 5 + lean
        path([(1, -5), (3, -12), (9, -12), (13, -5), (10, -5), (6, -9), (4, -5)], ink)
        path([(2, -10), (head - 3, -19), (head, -21), (head + 3, -19), (10, -10)], ink)
        path([(2, -11), (head - 3, -19), (head, -19), (5, -11)], (44, 65, 103))
        path([(head - 2, -20), (head - 2, -24), (head + 2, -24), (head + 2, -20)], ink)
        path([(head - 4, -23), (head + 3, -23)], ink, 1)
        hands = 1 + lean * 1.55
        path([(head, -18), (head - 2, -15), (hands, -15)], teak, 2)
        pole = 11 - 14 * sin(beat)
        path([(hands, -15), (pole, 5 - 4 * cos(beat))], (38, 46, 52), 1)
        path([(hands, -15), (hands + 1, -14)], gold, 1)
        alpha = matte[part][:, :, None] * min(1, weight * 4)
        canvas[:] = np.rint(canvas + (boat.astype("f") - canvas) * alpha)

    return move


def _leaf(canvas, x, y, size, angle, roll, pigment, light):
    # A folded, curling leaf. Two planes meet along a bowed midrib.
    # Project each half independently so the turnover catches a narrow
    # line of candlelight even when the blade is nearly edge-on.
    c, s = cos(angle) * size, sin(angle) * size

    def at(u, v):
        a = u - 0.5
        b = 0.46 * (a * a - 0.15) + v * cos(roll) + abs(v) * 0.37 * sin(roll)
        return round((x + a * c - b * s) * 16), round((y + a * s + b * c) * 16)

    def tone(k):
        return tuple(min(255, int(chan * light * k)) for chan in pigment)

    def line(a, b, k):
        cv.line(canvas, a, b, tone(k), 1, cv.LINE_AA, 4)

    us = [0, 0.09, 0.23, 0.39, 0.58, 0.79, 0.94, 1]
    spine = [at(u, 0) for u in us]
    for side in (-1, 1):
        edge = [at(u, side * w) for u, w in zip(us, [0, 0.078, 0.15, 0.185, 0.16, 0.091, 0.024, 0])]
        gain = 0.88 + 0.26 * side * sin(roll)
        for j in range(7):
            pts = np.int32([spine[j], edge[j], edge[j + 1], spine[j + 1]])
            cv.fillConvexPoly(canvas, pts, tone(gain * (0.91 + 0.16 * sin(j))), cv.LINE_AA, 4)
            line(edge[j], edge[j + 1], 0.48 if side < 0 else 1.24)
            if size > 42 and 1 <= j <= 5:
                line(spine[j], edge[j + 1], gain * 1.26)
    line(at(-0.21, -0.04), spine[0], 0.69)
    for a, b in pairwise(spine):
        line(a, b, 1.36)


def _gust(base):
    # Coordinates on the 1440-wide study. A gust comes through the open
    # arch, circles in the lee of the pier and rolls back toward the viewer.
    scale = base.shape[1] / 1440
    palette = [(41, 102, 165), (58, 121, 150), (39, 76, 148), (56, 107, 182), (48, 90, 99)]
    gust = [
        (-0.18, 5.45, 352, 39, 1.0),
        (0.04, 4.7, 440, 27, 0.82),
        (0.38, 5.4, 271, 32, 1.1),
        (0.71, 4.66, 480, 20, 0.67),
        (0.92, 5.35, 320, 48, 1.25),
        (1.24, 4.84, 381, 27, 0.94),
        (1.53, 4.52, 502, 28, 0.7),
        (1.9, 4.4, 405, 34, 1.12),
        (2.17, 4.1, 308, 23, 0.88),
        (2.46, 4.0, 420, 22, 1.04),
    ]

    def move(frame, t, weight):
        if weight <= 0:
            return
        for i, (delay, duration, start, width, rate) in enumerate(gust):
            p = (t - delay) / duration
            if not 0 < p < 1:
                continue
            phase = 2.3 * i
            spin = p * tau * rate
            x = 12 + 1105 * p + 111 * sin(spin * 1.52) + p * 94 * cos(phase)
            floor = 685 + 120 * p
            loft = 90 * sin(spin * 1.7 + phase) + 48 * sin(phase + spin * 3)
            # Descend close to the patterned stones, then catch an updraft.
            y = start + (floor - start) * p + loft * sin(p * 3.14159) + 250 * p**10
            y = min(y, floor) + 275 * max(0, (p - 0.81) / 0.19) ** 2
            size = width * (0.62 + 1.03 * p + 1.1 * p**5)
            angle = 0.36 + 1.05 * sin(phase + spin * 1.82) + spin * 0.51
            roll = phase + spin * 2.64
            # Occlude the entering leaves behind the left jamb.
            if x + size < 67:
                continue
            height = max(0, floor - y)
            floor = max(floor, y)
            if x > 365 and floor < 885:
                sx = (x - height * 0.56) * scale
                sy = floor * scale
                radius = round(size * scale)
                l = max(0, round(sx) - radius)
                r = round(sx) + radius
                a = max(0, round(sy) - radius // 2)
                b = min(len(frame), round(sy) + radius // 2)
                if r > l and b > a and sx > 380 * scale:
                    region = frame[a:b, l:r]
                    shadow = np.zeros(region.shape[:2], np.float32)
                    cv.ellipse(
                        shadow,
                        (round(sx) - l, round(sy) - a),
                        (round(radius * 0.46), round(radius * 0.082)),
                        -8,
                        0,
                        360,
                        0.34 * np.exp(-height / 105) * np.clip((sx / scale - 380) / 120, 0, 1),
                        -1,
                    )
                    region[:] = region * (
                        1 - cv.GaussianBlur(shadow, (0, 0), min(14, 3.6 + height * 0.065))[:, :, None]
                    )
            rim = int(scale * 67)
            light = min(1.18, 0.57 + 0.15 * t + 0.1 * cos(roll))
            _leaf(
                frame[:, rim:],
                x * scale - rim,
                y * scale,
                size * scale,
                angle,
                roll,
                palette[i % 5],
                light,
            )

    return move


def prepare(scene, base):
    return {3: _gust, 6: _boat}[scene](base)
