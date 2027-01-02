"""The two inner angels raise their braziers after the fire passes."""

import cv2 as cv
import numpy as np
from fire import ease

# Landmarks on the enlarged details (three samples per canvas pixel).
ARMS = [
    (
        850,
        (289, 394),
        (391, 315),
        [
            (276, 383),
            (336, 352),
            (377, 319),
            (392, 314),
            (390, 334),
            (347, 380),
            (309, 404),
            (312, 433),
            (293, 425),
        ],
        [
            (372, 332),
            (371, 308),
            (399, 300),
            (394, 287),
            (369, 277),
            (368, 260),
            (391, 258),
            (360, 214),
            (372, 193),
            (394, 194),
            (420, 173),
            (457, 204),
            (453, 233),
            (435, 254),
            (462, 263),
            (458, 278),
            (426, 290),
            (440, 326),
        ],
    ),
    (
        1490,
        (373, 388),
        (282, 312),
        [
            (391, 378),
            (356, 355),
            (289, 304),
            (271, 318),
            (312, 366),
            (339, 384),
            (333, 420),
            (352, 424),
            (393, 396),
        ],
        [
            (303, 324),
            (242, 327),
            (248, 298),
            (259, 294),
            (236, 280),
            (234, 265),
            (257, 251),
            (213, 225),
            (235, 195),
            (284, 191),
            (295, 215),
            (284, 258),
            (313, 263),
            (313, 281),
            (286, 291),
        ],
    ),
]


def pose(index, t):
    _x0, shoulder, wrist, *_ = ARMS[index]
    pivot = np.array(shoulder) / 3 + [0, 75]
    hand = np.array(wrist) / 3 + [0, 75]
    a = ease((t - 1.55 - index * 0.21) / 1.45) * (1 - ease((t - 4.85) / 1.85))
    angle = cv.getRotationMatrix2D(tuple(pivot), (1 - 2 * index) * 26 * a, 1)
    return a, angle, angle @ np.r_[hand, 1] - hand


def joint(index):
    x0, _, _, arm, cup = ARMS[index]
    roi = np.s_[765:1025, x0 : x0 + 200]

    def mask(outline):
        layer = np.zeros((260, 200), "f")
        cv.fillPoly(layer, [np.int32(np.array(outline) / 3 + [0, 75])], 1)
        return cv.GaussianBlur(layer, (7, 7), 1)

    sleeve, lamp = mask(arm), mask(cup)
    remove = cv.dilate(np.uint8((lamp + sleeve) > 0.05), np.ones((7, 7), "uint8"))

    def lift(frame, t, weight):
        a, angle, delta = pose(index, t)
        if a <= 0:
            return
        patch = frame[roi]
        slide = np.column_stack((np.eye(2), delta))
        # Continue the fluted stone vertically behind the lifted arm.
        clean = cv.inpaint(patch, remove, 4, cv.INPAINT_TELEA)
        output = clean.astype("f")
        for mat, alpha in [(angle, sleeve), (slide, lamp)]:
            cover = cv.warpAffine(alpha, mat, (200, 260))
            paint = cv.warpAffine(patch, mat, (200, 260))
            output += (paint - output) * cover[:, :, None]
        cv.addWeighted(patch, 1 - min(1, 6 * a), output, min(1, 6 * a), 0, dst=patch, dtype=cv.CV_8U)

    return lift
