"""The angels lift the monstrance from the clouds in the painted altarpiece."""

import cv2 as cv
import numpy as np
from fire import ease

PANEL = np.s_[580:940, 1120:1440]


def ramp(x):
    u = np.clip(x, 0, 1)
    return u * u * (3 - 2 * u)


def elevation(t):
    # A slight downward preparation, elevation, then a return to the painted pose.
    return (32 + 6 * ease((t - 1.1) / 0.7) - 51 * ease((t - 1.8) / 1.94)) * (1 - ease((t - 4.7) / 1.67))


def prepare(base):
    art = base[PANEL]
    y, x = np.indices(art.shape[:2], "f")
    size = art.shape[1::-1]
    # Free the monstrance and the two feathered wings from the fresco.
    # The metal is rigid even while the wrists, shoulders and heads turn.
    metal = np.zeros_like(x, "uint8")
    cv.ellipse(metal, (160, 147), (54, 54), 0, 0, 360, 255, -1)
    cv.fillPoly(
        metal,
        [
            np.int32([(150, 72), (171, 72), (168, 87), (165, 110), (155, 110), (155, 88)]),
            np.int32(
                [
                    (156, 187),
                    (165, 187),
                    (167, 203),
                    (176, 211),
                    (173, 222),
                    (166, 231),
                    (168, 255),
                    (189, 268),
                    (190, 274),
                    (130, 274),
                    (130, 268),
                    (153, 254),
                    (154, 229),
                    (146, 216),
                    (146, 208),
                    (155, 201),
                ]
            ),
        ],
        255,
    )
    wings = [
        [
            (11, 178),
            (35, 184),
            (51, 192),
            (59, 200),
            (62, 215),
            (71, 222),
            (62, 241),
            (46, 250),
            (31, 241),
            (32, 230),
            (28, 219),
            (29, 211),
            (15, 203),
            (10, 191),
        ],
        [
            (311, 172),
            (282, 184),
            (270, 193),
            (264, 201),
            (261, 214),
            (253, 222),
            (262, 245),
            (280, 251),
            (298, 237),
            (308, 219),
            (310, 193),
        ],
    ]
    feathers = []
    remove = metal.copy()
    for outline, pivot in zip(wings, [(66, 230), (257, 230)]):
        mask = np.zeros_like(remove)
        cv.fillPoly(mask, [np.int32(outline)], 255)
        remove = cv.max(remove, mask)
        feather = cv.GaussianBlur(mask, (7, 7), 1.1).astype("f") / 255
        bend = ramp(np.hypot(x - pivot[0], y - pivot[1]) / 43)
        feathers.append((feather, pivot, bend))
    ground = cv.inpaint(art, cv.dilate(remove, np.ones((5, 5), np.uint8)), 4, cv.INPAINT_NS)
    # Clouds behind the raised feathers are soft, with no radial brush marks.
    soft = cv.GaussianBlur(remove, (15, 15), 3).astype("f") / 255
    ground = cv.blendLinear(ground, cv.GaussianBlur(ground, (0, 0), 5), 1 - soft, soft)
    alpha = cv.GaussianBlur(metal, (5, 5), 0.87).astype("f") / 255

    # Per-joint falloff protects the arch, the clouds and the foreground candles.
    side = np.where(x < 160, 1, -1).astype("f")
    u = 160 - abs(x - 160)
    inside = ramp((u - 11) / 29) * ramp((y - 10) / 19) * ramp((346 - y) / 45)
    torso = inside * ramp((y - 135) / 51) * ramp((334 - y) / 67)
    palms = ramp((u - 78) / 42) * ramp((y - 216) / 37) * ramp((326 - y) / 29)
    hair = np.exp(-(((u - 88) / 31) ** 4))
    border = ramp((u - 51 + 0.52 * y) / 35)
    upper = inside * ramp((146 - y) / 63) * ramp((152 - u) / 19) * border
    faces = upper * np.exp(-(((u - 84) / 35) ** 4) - ((y - 51) / 29) ** 4)
    # Glints follow the dark gold strokes of the real engraved pattern.
    gold = ramp((239 - art[:, :, 1].astype("f")) / 80) * alpha
    distance = 272 - y
    radius = np.hypot(x - 160, y - 147)
    rays = np.exp(-(((radius - 34) / 18) ** 2))

    def move(frame, t, weight):
        if not weight:
            return
        drop = elevation(t)
        raised = ease((t - 1.58) / 1.98) * (1 - ease((t - 4.8) / 1.49))
        # The two kneeling angels look up as their hands rise. The lower
        # robe stays on the cloud while the torso follows the shoulders.
        dx = -4 * side * raised * torso - side * palms * 3.4 * ease((6.21 - t) / 1.44)
        dy = -drop * (torso * 0.55 + 0.45 * palms)
        nod = 0.23 * raised - 0.18 * ease((2.5 - t) / 1.15)
        neck = y + dy - 223
        turn = hair * np.exp(-((neck / 37) ** 4)) * nod
        dx -= neck * side * turn
        dy += (u - 88) * turn
        # The two upper figures bow in response, slightly out of step.
        for sign in (1, -1):
            delay = 0.24 if sign == -1 else 0
            bow = ease((t - 2.64 - delay) / 1.09) * (1 - ease((t - 4.42 - delay) / 1.42))
            active = (side == sign) * bow
            dx += active * sign * (-8 * upper + 0.31 * (y - 63) * faces)
            dy -= active * (14 * upper + 0.31 * (u - 83) * faces)
        panel = cv.remap(ground, x + dx, y + dy, cv.INTER_CUBIC)
        for i, (mask, pivot, bend) in enumerate(feathers):
            # Both wings lift on the preparation, fold on the downstroke,
            # then open once more while the monstrance is held aloft.
            beat = max(0.0, t - i * 0.12)
            angle = (
                35 * ease((beat - 0.44) / 1.13)
                - 34 * ease((beat - 1.64) / 0.91)
                + 40 * ease((beat - 2.59) / 1.37)
                - 41 * ease((beat - 4.45) / 1.89)
            )
            # Preserve the join at the shoulder while the long primaries fan.
            sx = x - (4 if i == 0 else -4) * raised
            sy = y - 0.55 * drop
            m = cv.getRotationMatrix2D(pivot, (1 if i == 0 else -1) * angle, 1).astype("f")
            wx = sx + bend * ((m[0, 0] - 1) * sx + m[0, 1] * sy + m[0, 2])
            wy = sy + bend * (m[1, 0] * sx + (m[1, 1] - 1) * sy + m[1, 2])
            wing = cv.remap(art, wx, wy, cv.INTER_CUBIC)
            a = cv.remap(mask, wx, wy, cv.INTER_LINEAR)
            panel = cv.blendLinear(panel, wing, 1 - a, a)
        # A travelling glint traces the stem up from the angels' fingers.
        shine = np.exp(-(((distance - (t - 2.89) * 152) / 18) ** 2))
        shine += rays * ease((t - 3.55) / 0.58) * (1 - ease((t - 4.69) / 1.12)) * 0.69
        bright = cv.add(art, (shine * gold)[..., None] * np.float32([53, 96, 136]), dtype=cv.CV_8U)
        matrix = np.float32([[1, 0, 0], [0, 1, drop]])
        plate = cv.warpAffine(bright, matrix, size, flags=cv.INTER_CUBIC)
        a = cv.warpAffine(alpha, matrix, size)
        panel = cv.blendLinear(panel, plate, 1 - a, a)
        # Once at rest, blend out the fine cut edges as well.
        mix = 1 - ease((t - 6.3) / 0.42)
        cv.addWeighted(panel, mix, art, 1 - mix, 0, dst=frame[PANEL])

    return move


def reflection(base):
    # Project the original brass rays into the central marble panels using
    # the vanishing lines of the inlaid floor. The gilding catches from
    # both capitals toward the apex of the vault.
    src = base[PANEL][95:200, 108:213, 1].astype("f")
    sy, sx = np.indices(src.shape, "f")
    radius = np.hypot(sx - 52, sy - 52)
    print_mask = ramp((236 - src) / 100) * ramp((53 - radius) / 10)
    print_mask += 0.59 * np.exp(-((radius / 14) ** 2))
    print_mask = cv.GaussianBlur(print_mask, (5, 5), 0.82)
    floor = np.s_[1340:1440, 880:1680]
    y, x = np.indices(base[floor].shape[:2], "f")
    y = y - 52
    x = x - 400
    grain = np.clip(base[floor][..., 1].astype("f") / 145, 0.15, 1.12)
    grain *= ramp((y + 52) / 11)
    arch = np.s_[:510, 770:1790]
    yy, xx = np.indices((255, 510), "f")
    xx = abs(xx - 255)
    a = np.arctan2(xx, 215 - yy)
    radial = np.hypot(xx, (215 - yy) * 1.05)
    trace = np.exp(-(((radial - 197) / 35) ** 2)) * ramp((227 - yy) / 32)
    arc = np.float32([32, 70, 116])
    gold = np.float32([64, 107, 142])

    def move(frame, t, weight):
        if t < 3.61 or t >= 6.74:
            return
        amount = ease((t - 3.61) / 0.68) * (1 - ease((t - 5.25) / 1.48))
        centre = (1 - ease((t - 3.82) / 1.49)) * 1.61
        glint = trace * (0.32 + np.exp(-(((a - centre) / 0.25) ** 2)))
        band = cv.resize(glint, frame[arch].shape[1::-1])
        # Read the current frame here so that scrolling smoke is never
        # copied from the source painting into the moving light.
        carving = ramp((frame[arch][:, :, 1].astype("f") - 39) / 106)
        cv.addWeighted(
            frame[arch], 1, (band * carving)[:, :, None] * arc, amount, 0, dst=frame[arch], dtype=cv.CV_8U
        )
        scale = 0.54 + 0.46 * ease((t - 3.65) / 1.42)
        u = 52 + x / (scale * (4.36 + 0.027 * y))
        v = 52 - (y + 11 * (1 - scale)) / (scale * 0.97)
        projection = cv.remap(print_mask, u, v, cv.INTER_CUBIC)
        mask = (projection * 0.65 + 0.10 * np.exp(-((x / 175) ** 2))) * grain
        cv.addWeighted(frame[floor], 1, mask[..., None] * gold, amount, 0, dst=frame[floor], dtype=cv.CV_8U)

    return move
