"""Quill paths for the letter in Gothic Vigil, in a ten-unit x-height."""

from math import sin

import cv2 as cv
import numpy as np

# Keep loops, tails and pen lifts in the paths. Repeated letters vary slightly
# in slant, baseline and nib pressure. Coordinates run from cap to baseline.
PATHS = {
    "A": (14, "-2,16 0,18 4,15 11,0 11,16 14,18 17,15;2,12 9,11 13,11"),
    "V": (13, "-4,6 -3,2 1,1 4,4 5,18 11,8 13,2 11,0 10,4 15,5"),
    "T": (12, "-4,5 -1,1 7,2 14,0;7,2 5,15 2,18 -2,17 0,15"),
    "a": (10, "8,11 5,8 1,11 1,17 4,18 8,10 8,8 7,15 8,18 11,15"),
    "b": (9, "-1,14 3,8 6,1 4,0 1,6 1,16 5,18 8,14 7,9 5,8 5,11 10,12"),
    "c": (8, "6,11 6,8 3,8 1,12 1,16 4,18 9,15"),
    "d": (10, "8,10 6,8 2,9 0,15 2,18 6,15 11,0 9,2 7,15 8,18 11,15"),
    "e": (8, "0,14 5,12 6,9 4,8 1,11 1,16 4,18 9,15"),
    "i": (5, "-1,13 3,8 2,13 2,18 6,15;3,5 3,4"),
    "l": (6, "-1,14 5,5 5,0 2,3 1,14 2,18 7,15"),
    "m": (15, "-1,13 3,8 1,18 5,10 8,9 6,18 11,9 13,9 12,17 16,15"),
    "n": (10, "-1,13 3,8 1,18 6,9 8,9 7,16 8,18 11,15"),
    "o": (9, "5,8 1,10 1,16 4,18 8,14 7,9 5,8 5,11 10,12"),
    "p": (10, "0,13 4,7 1,25 0,24 5,11 8,8 9,12 6,18 4,17 6,15 11,15"),
    "r": (8, "-1,14 3,8 1,18 5,9 7,8 8,10"),
    "s": (8, "-1,14 5,9 6,7 4,8 7,15 4,18 1,17 2,15 6,16 9,15"),
    "t": (6, "-1,14 4,3 2,15 3,18 7,15;-1,9 7,8"),
    "u": (10, "-1,12 3,8 1,16 3,18 8,9 7,16 8,18 11,15"),
    "v": (9, "-1,12 2,8 2,17 5,17 8,11 6,8 6,11 11,12"),
    "x": (9, "0,11 2,8 6,16 7,18 10,15;8,8 0,18"),
    ".": (4, "1,17 1,18"),
    ",": (4, "1,17 2,18 0,21"),
    " ": (6, ""),
}


def write(paper, text, x, y, width, ink):
    scale = width / sum(PATHS[c][0] for c in text)
    for n, c in enumerate(text):
        step, letter = PATHS[c]
        for stroke in letter.split(";"):
            if not stroke:
                continue
            nodes = np.float32([pt.split(",") for pt in stroke.split()])
            nodes[:, 1] -= 18
            nodes[:, 0] -= nodes[:, 1] * (0.19 + 0.048 * sin(n * 6.4 + x))
            nodes[:, 1] += sin(n * 1.17) * 0.58
            # Cubic interpolation with thinning upstrokes.
            knots = np.vstack([nodes[0], nodes, nodes[-1]])
            for j in range(len(nodes) - 1):
                a, b, d, e = knots[j : j + 4]
                p = np.linspace(0, 1, 9)[:, None]
                curve = (
                    b
                    + (d - b) * p * p * (3 - 2 * p)
                    + 0.5 * p * (1 - p) * ((1 - p) * (d - a) - p * (e - b))
                )
                pen = 1 + int(d[1] - b[1] > 1.5) + int(scale > 2.1)
                points = np.int32((curve * scale + [x, y]) * 16)
                cv.polylines(paper, [points], False, ink, pen, cv.LINE_AA, 4)
        x += step * scale
