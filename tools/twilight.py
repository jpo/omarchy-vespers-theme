"""The cloud break above Brunelleschi's dome, in the 1600 × 900 study."""

import cv2 as cv
import numpy as np
from city import MONUMENTS, smooth


def sun(t):
    """Centre of the descending solar disc and the opening in the clouds."""
    return 672 + 8 * t, 384 + 13.34 * t, smooth((t - 0.08) / 2.28) * (1 - smooth((t - 4.53) / 2.08))


def _skyline(x, y):
    # The distant ridgeline, including the saddle just below the sunset.
    ridge = np.interp(
        x,
        [
            0,
            112,
            184,
            270,
            351,
            416,
            438,
            492,
            550,
            587,
            627,
            672,
            694,
            725,
            799,
            831,
            874,
            932,
            989,
            1020,
            1083,
            1130,
            1200,
            1238,
            1260,
            1284,
            1332,
            1381,
            1412,
            1461,
            1527,
            1571,
            1600,
        ],
        [
            457,
            451,
            454,
            449,
            447,
            449,
            454,
            461,
            454,
            446,
            438,
            439,
            431,
            437,
            434,
            435,
            428,
            430,
            424,
            422,
            421,
            419,
            422,
            417,
            421,
            433,
            425,
            417,
            419,
            405,
            386,
            385,
            385,
        ],
    ).astype("f")
    horizon = smooth((ridge - y + 1.25) / 2.5)
    spires = np.zeros_like(x)
    for _, points in MONUMENTS:
        cv.fillPoly(spires, [np.int32(points)], 1)
    return horizon, 1 - cv.GaussianBlur(spires, (5, 5), 0.9), ridge


def _terracotta(base):
    """Illuminate the sun-facing tiles and raised ribs, preserving the engraving."""
    tile = np.s_[634:812, 1610:1754]
    src = base[tile]
    y, x = np.indices(src.shape[:2], "f")
    x = (x + 1610) / 1.6
    y = (y + 634) / 1.6
    # Stone ribs run from the lantern out to the octagonal cornice.
    outline = np.zeros_like(x)
    cv.fillPoly(
        outline,
        [
            np.rint(
                np.array(
                    [
                        (1014, 483),
                        (1016, 471),
                        (1022, 456),
                        (1031, 446),
                        (1045, 435),
                        (1046, 417),
                        (1051, 400),
                        (1057, 421),
                        (1058, 434),
                        (1072, 446),
                        (1082, 459),
                        (1088, 479),
                        (1088, 484),
                    ]
                )
                * 1.6
                - (1610, 634)
            ).astype("i")
        ],
        1,
    )
    stone = cv.cvtColor(src, cv.COLOR_BGR2GRAY).astype("f")
    face = smooth((1072 - x) / 50)
    rim = smooth((stone - cv.GaussianBlur(stone, (0, 0), 3) + 3) / 61)
    catch = cv.GaussianBlur(outline, (5, 5), 0.9) * (0.23 + 0.77 * face) * (0.63 + 0.69 * rim)
    lantern = np.exp(-(((x - 1050) / 9) ** 2 + ((y - 413) / 11) ** 2))

    def move(frame, t):
        # The ridge catches first, then the shrinking band of direct sun
        # leaves just the gilded lantern glowing above the shadow line.
        sunline = 492 - 76 * smooth((t - 4.46) / 1.14)
        gain = catch * smooth((sunline - y + 18) / 27) * smooth((t - 3.74 + (1044 - x) * 0.009) / 0.91)
        glint = lantern * smooth((t - 4.54) / 0.81)
        color = gain[:, :, None] * np.float32([18, 84, 154]) + glint[:, :, None] * np.float32(
            [79, 131, 171]
        )
        patch = frame[tile]
        cv.addWeighted(patch, 1, color, 1 - smooth((t - 5.39) / 1.14), 0, dst=patch, dtype=cv.CV_8U)

    return move


def prepare(base):
    # A slow high cloud deck under faster, lower scud. The painted canvas
    # weave is fixed in place. Only the pigment beneath it travels.
    sky = cv.resize(base[:800], (1600, 500), interpolation=cv.INTER_AREA)
    y, x = np.indices(sky.shape[:2], "f")
    horizon, open_air, ridge = _skyline(x, y)
    visible = horizon * open_air
    grey = cv.GaussianBlur(cv.cvtColor(sky, cv.COLOR_BGR2GRAY).astype("f"), (9, 9), 1.55)
    upper = cv.resize(cv.GaussianBlur(cv.resize(grey, (400, 125)), (0, 0), 3.6), grey.shape[::-1])
    lower = grey - upper
    # Suppress advection near the horizon and at each steeple, since
    # carrying a stone edge into the clouds creates a second silhouette.
    wind = smooth((ridge - y - 16) / 76) * smooth((1599 - x) / 166)
    for cx in (571, 1051, 1583):
        wind *= 1 - smooth((48 - np.abs(x - cx)) / 22) * smooth((y - 331) / 47)
    wind *= 0.89 + 0.22 * np.sin(0.005 * x + 0.019 * y)
    shear = wind * (0.62 + smooth((104 - upper) / 55))
    linen = np.clip(1 + (sky[:, :, 1] - grey) * 0.005, 0.88, 1.13)
    terrace = _terracotta(base)

    def move(frame, t, weight):
        cx, cy, reveal = sun(t)
        # Ease the horizontal motion into the original still.
        remaining = max(0, 6.8 - t)
        remaining *= min(1, remaining / 1.6)
        thin = cv.remap(
            upper,
            x + wind * remaining * 8,
            y + wind * remaining * 0.55,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        scud = cv.remap(
            lower,
            x + shear * remaining * 18,
            y + shear * remaining * 1.2 * np.sin(x * 0.008 + t * 0.46),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        clouds = thin + scud
        field = (clouds - grey) * visible
        # Warm the torn edges of the clouds, leave their heavy bodies cool.
        u, v = x - cx, y - cy
        hole = smooth((clouds - 70 + scud * 0.65) / 73)
        bank = np.exp(-((u / 672) ** 2) - ((y - 399) / 120) ** 2) * (0.2 + 0.8 * hole)
        drift = np.exp(-((u / 383) ** 2) - ((v / 104) ** 2))
        sunset = bank * (0.61 + 0.71 * drift) * linen
        # The disc goes behind low streaks of cirrus and the distant hills.
        rad = u * u + v * v
        direct = smooth((431 - cy + 16) / 37)
        disc = smooth((16.4 - np.sqrt(rad)) / 2.8) * np.clip(0.84 + scud * 0.061, 0.13, 1)
        solar = (0.81 * np.exp(-rad / 2116) + 1.37 * disc) * direct
        reflected = drift * (0.13 + 0.12 * direct) * (1 - horizon)
        shift = field[:, :, None] * np.float32([0.86, 0.90, 0.95])
        shift += ((sunset * visible + reflected * open_air) * reveal)[:, :, None] * np.float32(
            [-29, 24, 112]
        )
        shift += (solar * reveal * visible)[:, :, None] * np.float32([80, 112, 111])
        cv.add(frame[:800], cv.resize(shift, (2560, 800)), dst=frame[:800], dtype=cv.CV_8U)
        terrace(frame, t)

    return move
