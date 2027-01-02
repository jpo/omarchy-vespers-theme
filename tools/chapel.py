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


def choir(art, x, y):
    """Free the two upper figures from their clouds and hinge their wings."""
    outlines = [
        [
            (22, 35),
            (39, 33),
            (57, 37),
            (68, 46),
            (72, 39),
            (83, 34),
            (92, 36),
            (99, 43),
            (101, 52),
            (113, 42),
            (127, 37),
            (141, 39),
            (137, 45),
            (128, 47),
            (118, 61),
            (103, 72),
            (90, 88),
            (86, 98),
            (94, 107),
            (82, 124),
            (63, 125),
            (53, 118),
            (43, 144),
            (28, 132),
            (13, 145),
            (15, 91),
            (24, 80),
            (52, 72),
            (33, 63),
        ],
        [
            (188, 40),
            (205, 36),
            (222, 43),
            (224, 36),
            (236, 25),
            (251, 26),
            (260, 38),
            (264, 44),
            (271, 34),
            (293, 21),
            (300, 40),
            (284, 63),
            (302, 72),
            (314, 99),
            (312, 115),
            (285, 126),
            (272, 119),
            (255, 129),
            (241, 122),
            (237, 111),
            (246, 97),
            (222, 77),
            (203, 53),
        ],
    ]
    layers = []
    remove = np.zeros_like(x, "uint8")
    for i, outline in enumerate(outlines):
        matte = np.zeros_like(remove)
        cv.fillPoly(matte, [np.int32(outline)], 255)
        remove |= matte
        alpha = cv.GaussianBlur(matte.astype("f") / 255, (5, 5), 0.85)
        layers.append((alpha, 1 - 2 * i))
    clean = cv.inpaint(art, cv.dilate(remove, np.ones((5, 5), "uint8")), 5, cv.INPAINT_NS)
    cover = cv.GaussianBlur(remove.astype("f") / 255, (13, 13), 2.7)
    # Fill the sky with soft cloud, retaining the texture of the painting.
    haze = cv.GaussianBlur(clean, (0, 0), 6)
    grain = art.astype("f") - cv.GaussianBlur(art, (5, 5), 1.5)
    sky = cv.add(haze, np.roll(grain, 92, axis=0) * 0.32, dtype=cv.CV_8U)
    clean = cv.blendLinear(clean, sky, 1 - cover, cover)

    def move(panel, t):
        for i, (alpha, sign) in enumerate(layers):
            beat = t - 0.21 * i
            lift = ease((beat - 0.58) / 1.74) * (1 - ease((beat - 4.31) / 1.78))
            bow = ease((beat - 2.26) / 1.23) * (1 - ease((beat - 4.08) / 1.18))
            # The wing stroke brakes the descent before the figures bow.
            stroke = lift * (float(np.sin(3.84 * beat + 0.51)) * 0.67 + 0.24)
            v = y - 26 * lift - 7 * bow
            u = 160 + sign * (x - 160) - 8 * lift - 5 * bow
            h = 55 - 8 * i
            # Hold the outer feathers to the frame of the painted arch.
            body = ramp((u - 28) / 35)
            near = ramp((u - 96) / 31) * ramp((81 - v) / 22)
            far = ramp((68 - u) / 31) * ramp((73 - v) / 19)
            mask = np.exp(-(((u - 82) / 23) ** 4) - ((v - h) / 24) ** 4)
            angle = 0.31 * bow * mask
            sx = x - sign * (8 * lift + 5 * bow) * body + sign * (v - h - 9) * angle
            sy = v - (u - 81) * angle + (1 - body) * 11 * lift + (far * 9 - near * 14) * stroke
            a = cv.remap(alpha, sx, sy, cv.INTER_LINEAR)
            source = cv.remap(art, sx, sy, cv.INTER_CUBIC)
            shadow = cv.GaussianBlur(a, (0, 0), 3)
            tone = 1 - 0.115 * lift * np.roll(shadow, (8, -sign * 5), axis=(0, 1))
            cv.multiply(panel, cv.merge([tone] * 3), dst=panel, dtype=cv.CV_8U)
            panel = cv.blendLinear(panel, source, 1 - a, a)
        return panel

    return clean, move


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
        # The primaries fan in five groups. The outer barbs lag slightly
        # when the wing reverses direction at the top of the stroke.
        d = np.hypot(x - pivot[0], y - pivot[1])
        fan = np.arctan2(pivot[1] - y, abs(x - pivot[0]) + 1)
        tuft = cv.GaussianBlur(np.floor(fan * 3.8).clip(-1, 5), (5, 5), 0.87)
        feathers.append((feather, pivot, bend, tuft, ramp((d - 17) / 48)))
    clouds, descend = choir(art, x, y)
    ground = cv.inpaint(clouds, cv.dilate(remove, np.ones((5, 5), np.uint8)), 4, cv.INPAINT_NS)
    # Clouds behind the raised feathers are soft, with no radial brush marks.
    # Rebuild the uncovered cloud edge behind the right sleeve from the
    # same cloud on the opposite side of the altarpiece.
    seam = np.exp(-(((x - 270) / 16) ** 4) - ((y - 249) / 8) ** 4)
    ground = cv.blendLinear(ground, cv.flip(ground, 1), 1 - seam, seam)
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
    # Fold the hems around each knee while the hands remain in contact
    # with the rim of the monstrance. The hems catch up after the lift.
    robe = ramp((u - 9) / 18) * ramp((97 - u) / 41) * ramp((y - 245) / 25) * ramp((350 - y) / 13)
    grip = ramp((u - 89) / 35) * ramp((y - 216) / 31) * ramp((330 - y) / 24)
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
        dy = dy * (1 - grip) - grip * (drop + (9 - side) * ease((6.62 - t) / 0.54))
        dx -= (11 - 2 * side) * side * grip * ease((6.62 - t) / 0.54)
        pull = raised * np.sin((t - 1.87) * 2.72 + 0.047 * u + 0.058 * (y - 266))
        dx += robe * side * (4.6 * pull - 5 * raised)
        dy += robe * (4.3 * pull + 8 * raised)
        panel = descend(cv.remap(ground, x + dx, y + dy, cv.INTER_CUBIC), t)
        for i, (mask, pivot, bend, tuft, tips) in enumerate(feathers):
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
            splay = (tuft - 1.8) * 0.106 * angle
            lag = np.sin(beat * 3.21 - 0.32 * tuft) * ease(beat / 0.81) * (1 - ease((beat - 4.6) / 1.68))
            theta = (1 - 2 * i) * bend * np.deg2rad(angle + tips * (splay + 6.8 * lag))
            c, s = np.cos(theta), np.sin(theta)
            wx = pivot[0] + (sx - pivot[0]) * c + (sy - pivot[1]) * s
            wy = pivot[1] - (sx - pivot[0]) * s + (sy - pivot[1]) * c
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

    # Silver-blue incense is a moving projection surface for the engraved
    # rays. Key its current colour on the lit frame so that even the finest
    # light shafts stop where the strands of vapour break up.
    plume = np.s_[280:1100, 1390:1980]
    j, i = np.indices(base[plume].shape[:2], "f")
    i += 110
    j -= 447
    falloff = ramp((i - 120) / 137) * ramp((j + 447) / 30) * ramp((373 - j) / 30) * ramp((700 - i) / 62)

    def move(frame, t, weight):
        if t < 3.23 or t >= 6.74:
            return
        amount = ease((t - 3.23) / 0.87) * (1 - ease((t - 5.17) / 1.56))
        sweep = ease((t - 3.32) / 2.29)
        angle = np.arctan2(j - elevation(t), i)
        # A slowly travelling cone reveals distinct broad and fine rays.
        theta = angle - 0.54 + 0.94 * sweep
        comb = 0.52 + 0.29 * np.cos(theta * 23) + 0.19 * np.cos(theta * 69)
        shafts = (0.18 + np.exp(-((theta / 0.62) ** 2)) * comb) * falloff
        smoke = frame[plume]
        b, _, r = cv.split(smoke.astype("f"))
        density = ramp((b - r + 12) / 21) * ramp((b - 38) / 79)
        # Gold catches on the raised carvings behind the vapour. Cores
        # stay warm as the moving shadow of each engraved ray passes.
        relief = ramp((r - cv.GaussianBlur(r, (0, 0), 4) - 3) / 32) * ramp((r - b) / 27)
        silver = cv.GaussianBlur(density, (0, 0), 0.94)
        scatter = shafts * (silver + 0.37 * relief)
        cv.addWeighted(
            smoke,
            1,
            scatter[:, :, None] * np.float32([37, 94, 138]),
            amount,
            0,
            dst=smoke,
            dtype=cv.CV_8U,
        )

        centre = (1 - ease((t - 3.82) / 1.49)) * 1.61
        glint = trace * (0.32 + np.exp(-(((a - centre) / 0.25) ** 2)))
        band = cv.resize(glint, frame[arch].shape[1::-1])
        # Read the current frame here so that scrolling smoke is never
        # copied from the source painting into the moving light.
        carving = ramp((frame[arch][:, :, 1].astype("f") - 39) / 106)
        cv.addWeighted(
            frame[arch],
            1,
            (band * carving)[:, :, None] * arc,
            amount,
            0,
            dst=frame[arch],
            dtype=cv.CV_8U,
        )
        # The moving image grows as it advances over the three consecutive
        # inlays. A second broad pool of reflected light outlasts the disc.
        lead = ease((t - 3.32) / 2.71)
        scale = 0.38 + 0.91 * lead
        line = 116 * lead - 54
        u = 52 + x / (scale * (4.08 + 0.019 * (y - line)))
        v = 52 - (y - line) / (scale * 0.83)
        projection = cv.remap(print_mask, u, v, cv.INTER_CUBIC)
        mask = (projection * 0.71 + 0.19 * np.exp(-((x / 175) ** 2) - ((y - line) / 48) ** 2)) * grain
        cv.addWeighted(
            frame[floor], 1, mask[..., None] * gold, amount, 0, dst=frame[floor], dtype=cv.CV_8U
        )

    return move
