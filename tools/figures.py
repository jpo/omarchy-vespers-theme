"""Articulated vignettes for the Chandeliers and Vigil paintings.

Coordinates below are native pixels relative to the lower 500 rows of each
painting. Split out only the moving parts, preserving the artist's brushwork.
"""

import math

import actors
import cv2 as cv
import numpy as np


def ramp(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def beat(t, start, peak, end):
    return ramp((t - start) / (peak - start)) * ramp((end - t) / (end - peak))


class Stage:
    def __init__(self, base, bounds):
        x, y, right, bottom = bounds
        self.region = np.s_[y:bottom, x:right]
        self.base = base[self.region]
        self.origin = np.array([x, y])
        self.y, self.x = np.mgrid[y:bottom, x:right].astype(np.float32)
        self.cut = np.zeros_like(self.y, dtype=np.uint8)

    def layer(self, *points):
        mask = np.zeros_like(self.cut)
        cv.fillPoly(mask, [np.array(points).reshape(-1, 2) - self.origin], 255, lineType=cv.LINE_AA)
        self.cut |= mask
        alpha = cv.GaussianBlur(mask, (5, 5), 0.72).astype(np.float32) / 255
        return np.dstack([self.base * alpha[..., None], alpha])

    def restore(self):
        cut = cv.dilate(self.cut, np.ones((3, 3), np.uint8))
        self.plate = cv.inpaint(self.base, cut, 4, cv.INPAINT_NS)

    def turn(self, layer, pivot, angle, grip=1, dx=0, dy=0):
        # Inverse rotation. Blend across each joint, pinning the planted side.
        x, y = self.x - dx - pivot[0], self.y - dy - pivot[1]
        a, b = math.cos(angle) - 1, math.sin(angle)
        u = self.x - dx + grip * (x * a + y * b)
        v = self.y - dy + grip * (y * a - x * b)
        src = cv.remap(
            layer, (u - self.origin[0]).astype("f"), (v - self.origin[1]).astype("f"), cv.INTER_LINEAR
        )
        self.canvas *= 1 - src[:, :, 3:]
        self.canvas += src[:, :, :3]

    def render(self, frame, t, weight):
        self.canvas = self.plate.astype(np.float32)
        self.perform(t)
        # Dissolve the reconstruction seams after all gestures come to rest.
        frame[self.region] = cv.addWeighted(
            self.canvas, weight, self.base, 1 - weight, 0, dtype=cv.CV_8U
        )


def encounter(base):
    s = Stage(base, (680, 314, 1060, 500))
    dog = s.layer(
        750, 454, 769, 427, 779, 417, 811, 408, 820, 408, 832, 400,
        848, 401, 862, 397, 870, 401, 871, 408, 863, 416, 871, 419,
        869, 423, 853, 423, 859, 436, 846, 444, 833, 438, 838, 454,
        817, 457, 817, 442, 804, 450, 784, 460,
    )
    boy = s.layer(
        947, 443, 952, 430, 948, 422, 956, 395, 944, 392, 945, 388,
        949, 387, 950, 374, 957, 365, 977, 370, 982, 379, 994, 381,
        1008, 388, 1026, 421, 1020, 431, 1004, 441, 997, 422, 984, 419,
        981, 430, 972, 440, 963, 433, 960, 444,
    )
    forearm = s.layer(
        949, 421, 957, 419, 962, 425, 960, 439, 953, 445, 948, 451, 942, 451, 945, 444, 950, 438
    )
    s.restore()
    dog_joint = ramp((451 - s.y) / 26) * ramp((s.x - 775) / 47)
    boy_joint = ramp((435 - s.y) / 39)

    def perform(t):
        # The boy peers forward, then pulls his cap back as the dog looks up.
        reach = beat(t, 0, 1.7, 3.4) + 0.7 * beat(t, 3.5, 4.4, 5.9)
        alert = beat(t, 0.8, 2.6, 4.1) + 0.65 * beat(t, 4.2, 5, 6)
        s.turn(boy, (987, 429), -0.42 * reach, boy_joint)
        s.turn(dog, (814, 427), -0.44 * alert + 0.19 * reach, dog_joint)
        toss = beat(t, 1.31, 1.91, 2.59)
        s.turn(forearm, (956, 424), 1.63 * toss)
        actors.fetch(s, t, -0.44 * alert + 0.19 * reach)

    s.perform = perform
    return s


def lamplighter(base):
    s = Stage(base, (1100, 20, 1380, 414))
    # The rod in the right hand crosses the fixed support of the chandelier.
    rod = s.layer(1241, 133, 1245, 131, 1264, 211, 1259, 217)
    man = s.layer(
        1221, 239, 1238, 244, 1255, 238, 1252, 216, 1262, 210, 1265, 218,
        1277, 210, 1286, 215, 1283, 233, 1296, 244, 1300, 278, 1292, 292,
        1295, 346, 1250, 342, 1251, 302, 1241, 294, 1254, 258, 1242, 263,
        1224, 257,
    )
    base_rod = s.layer(1287, 333, 1293, 333, 1306, 400, 1300, 401)
    s.restore()
    waist = ramp((345 - s.y) / 88)

    def perform(t):
        reach = beat(t, -0.8, 1.9, 4.5) + 0.4 * beat(t, 3.9, 4.7, 6)
        # Hide the painted pole while the moving taper is in his grip.
        taper = beat(t, 0.12, 0.62, 3.28) if t < 0.62 else ramp((3.28 - t) / 0.92)
        s.turn(rod * (1 - taper), (1274, 320), -0.105 * reach)
        s.turn(base_rod, (1289, 336), -0.105 * reach)
        s.turn(man, (1274, 320), -0.105 * reach, waist)

    s.perform = perform
    return s


def hounds(base):
    s = Stage(base, (1290, 360, 1580, 500))
    tail = s.layer(
        1367, 418, 1358, 416, 1344, 437, 1334, 434, 1338, 420, 1332, 419,
        1327, 423, 1329, 435, 1337, 440, 1348, 441, 1364, 423,
    )
    head = s.layer(
        1485, 443, 1496, 435, 1498, 426, 1508, 420, 1525, 421, 1528, 431,
        1525, 432, 1527, 450, 1509, 448, 1504, 464, 1491, 473, 1484, 465,
    )
    s.restore()

    def perform(t):
        wag = 0.48 * math.sin(12 * t) * beat(t, -0.6, 2.4, 5.5)
        s.turn(tail, (1364, 421), wag)
        s.turn(
            head,
            (1493, 456),
            0.58 * beat(t, 0, 1.7, 3.7) - 0.24 * beat(t, 3.1, 4.3, 6),
            ramp((469 - s.y) / 23),
        )

    s.perform = perform
    return s


def glance(stage, outline, centre):
    """Turn the painted profile across the face as the letter passes."""
    head = stage.layer(*outline)
    x = stage.x - centre
    z = np.sqrt(np.maximum(0, 1 - (x / 16) ** 2))
    y = stage.y - float(stage.origin[1])
    cx = centre - float(stage.origin[0])
    side = 1 if centre == 865 else -1
    mirror = cv.remap(head, cx - x, y, cv.INTER_LINEAR)

    def turn(pivot, direction, tilt, dx=0, dy=0):
        # Features sweep around the rounded skull, pinned at both ears.
        direction = float(direction)
        if 0 < direction < 1:
            front = cv.remap(head, cx + x - side * z * 11 * direction, y, cv.INTER_LINEAR)
            back = cv.remap(mirror, cx + x + side * z * 11 * (1 - direction), y, cv.INTER_LINEAR)
            mix = ramp((direction - 0.33) / 0.34)
            face = cv.addWeighted(front, 1 - mix, back, mix, 0)
        else:
            face = mirror if direction else head
        stage.turn(face, pivot, tilt, dx=dx, dy=dy)

    return turn


def companions(base):
    s = Stage(base, (1110, 152, 1388, 395))
    guide = s.layer(
        1236,
        247,
        1248,
        235,
        1265,
        239,
        1279,
        251,
        1279,
        284,
        1265,
        294,
        1276,
        326,
        1275,
        350,
        1226,
        347,
        1224,
        325,
        1236,
        271,
    )
    look = glance(
        s, (1243, 233, 1244, 225, 1254, 214, 1267, 216, 1272, 225, 1266, 240, 1256, 243), 1257
    )
    sleeve = s.layer(
        1175,
        267,
        1184,
        261,
        1198,
        258,
        1207,
        251,
        1216,
        249,
        1237,
        240,
        1245,
        253,
        1236,
        270,
        1208,
        276,
        1203,
        266,
        1190,
        266,
        1177,
        273,
    )
    friend = s.layer(
        1292,
        320,
        1294,
        273,
        1306,
        246,
        1317,
        241,
        1311,
        227,
        1320,
        217,
        1335,
        220,
        1340,
        228,
        1332,
        244,
        1343,
        250,
        1351,
        279,
        1348,
        299,
        1359,
        330,
        1301,
        337,
    )
    s.restore()
    torso = ramp((343 - s.y) / 58)

    def perform(t):
        # She sees the letter, reaches into its path and recoils a little
        # at contact. Her gaze drops to the seal, then returns to the sender.
        reach = beat(t, 3.31, 4.46, 5.14)
        nod = beat(t, 1, 2.7, 4.5) + 0.68 * beat(t, 4.1, 4.93, 6.41)
        look_left = ramp((t - 2.44) / 0.49) * ramp((6.52 - t) / 0.48)
        incline = 0.52 * beat(t, 2.23, 3.5, 4.55) - 0.51 * beat(t, 4.46, 5.12, 5.72)
        s.turn(guide, (1246, 315), -0.092 * reach, torso)
        s.turn(sleeve, (1246, 256), actors.catch(t) + 0.18 * beat(t, 0, 1.86, 3.13))
        look((1252, 241), look_left, incline, dx=-6 * reach)
        s.turn(friend, (1328, 304), -0.16 * nod, torso)

    s.perform = perform
    return s


def choir(base):
    s = Stage(base, (730, 181, 940, 381))
    singer = s.layer(
        845,
        289,
        854,
        283,
        875,
        278,
        882,
        279,
        892,
        310,
        891,
        360,
        842,
        357,
        843,
        331,
        846,
        306,
    )
    look = glance(s, (848, 260, 858, 251, 875, 255, 882, 272, 879, 281, 861, 287, 850, 276), 865)
    arm = s.layer(
        843,
        331,
        823,
        345,
        810,
        333,
        809,
        316,
        802,
        306,
        809,
        297,
        827,
        297,
        838,
        304,
        849,
        288,
        861,
        292,
        866,
        306,
    )
    s.restore()
    # Continue the other boy's tunic and the edge of the dark doorway
    # behind the lifted sleeve using adjacent strips from the painting.
    x, y = s.x, s.y
    behind = (x >= 802) & (y > 291) & (x < 858) & (y <= 351)
    cloth = cv.remap(base, 1595 - x, y, cv.INTER_LINEAR) * 0.59
    post = cv.remap(base, x, 243 + y % 16, cv.INTER_LINEAR) * 0.57
    door = cv.remap(base, x + 98, y, cv.INTER_LINEAR)
    cloak = cv.remap(base, x, 361 + y % 8, cv.INTER_LINEAR) * 0.76
    fill = np.where((x < 816)[:, :, None], cloth, post)
    fill = np.where((x > 826)[:, :, None], door, fill)
    fill = np.where(((x > 838) & (y > 322))[:, :, None], cloak, fill)
    blend = cv.GaussianBlur(behind.astype("f"), (7, 7), 1.4)[:, :, None]
    s.plate = np.clip(s.plate * (1 - blend) + fill * blend, 0, 255)
    s.plate[y >= 348] = s.base[y >= 348]
    singer[:, :, 3] *= ramp((360 - y) / 11)
    singer[:, :, :3] *= ramp((360 - y) / 11)[:, :, None]
    body = ramp((348 - s.y) / 45)

    def perform(t):
        # Reach for the tail of the sheet slightly too late.
        release = beat(t, 1.12, 1.84, 2.78)
        follow = beat(t, 1.24, 2.12, 3.22)
        look_right = ramp((t - 2.77) / 0.31) * ramp((6.52 - t) / 0.47)
        turn = 0.69 * beat(t, 1.32, 2.58, 3.04) - 0.57 * beat(t, 2.93, 3.47, 4.92)
        turn += 0.17 * beat(t, 5.22, 5.57, 6)
        dx = -7 * follow + 5 * look_right
        s.turn(singer, (863, 338), -0.11 * follow, body, dx=dx * body)
        s.turn(
            arm, (857, 300), 0.98 * release - 0.36 * beat(t, 2.9, 4.55, 6.28), dx=dx - 4 * follow
        )
        look((863, 283), look_right, turn, dx=dx - 6 * follow, dy=-2 * follow)

    s.perform = perform
    return s


def walker(base):
    s = Stage(base, (386, 190, 740, 391))
    far = s.layer(
        572, 320, 590, 319, 597, 341, 608, 361, 614, 363, 611, 369, 601, 370, 600, 364, 580, 344, 570, 338
    )
    near = s.layer(558, 319, 582, 324, 575, 344, 572, 370, 554, 376, 553, 373, 565, 367, 560, 347)
    body = s.layer(
        527, 334, 528, 321, 536, 314, 540, 302, 547, 288, 548, 272,
        557, 262, 551, 249, 555, 239, 567, 238, 575, 252, 583, 257,
        592, 256, 601, 266, 611, 282, 610, 291, 624, 260, 620, 251,
        627, 244, 644, 232, 649, 235, 647, 241, 640, 242, 635, 258,
        628, 262, 613, 296, 610, 311, 606, 315, 607, 337, 595, 337,
        584, 328, 562, 335, 554, 326, 556, 302, 540, 316, 548, 331,
        545, 339, 531, 339,
    )
    s.restore()
    # Continue the column across the old silhouette from a neighboring strip.
    x, y = s.x, s.y
    cut = cv.dilate(s.cut, np.ones((5, 5), np.uint8)) > 0

    def sample(where, u, v):
        use = cut & where
        s.plate[use] = base[v[use].astype(int), u[use].astype(int)]

    sample((x < 575) & (y < 306), x - 60, y + 16)
    sample((x < 575) & (y < 264), x - 54, y)
    sample((x < 575) & (y >= 306) & (y <= 336), x - 80, y)
    sample((x >= 575) & (x <= 594) & (y <= 346), x, 225 + y % 12)
    sample((x > 594) & (y <= 349), 654 + x % 33, y)
    sample((x >= 595) & (y >= 347) & (y < 351), x + 60, y)
    sample((x < 575) & (y > 336) & (y <= 350), x - 122, y)
    sample((x >= 575) & (x < 595) & (y > 346) & (y <= 350), 614 + x % 22, y + 1)
    sample(y > 350, x + 67, y)
    blend = cv.GaussianBlur(
        (cv.dilate(s.cut, np.ones((3, 3), np.uint8)) > 0).astype(np.float32), (7, 7), 0.9
    )[..., None]
    s.plate = s.plate * blend + s.base * (1 - blend)
    wall = (x >= 594) & (x <= 651) & (y >= 229) & (y <= 340)
    s.plate[wall] = base[y[wall].astype(int), (655 + x[wall] % 33).astype(int)]
    # Clear the shadow from the tiles, then project it at the new feet.
    shade = np.exp(-(((x - 502) / 57) ** 2) - ((y - 356) / 11) ** 2)
    s.plate = np.clip(s.plate * (1 + 0.53 * shade[..., None]), 0, 255)
    joint = ramp((y - 321) / 41)

    def perform(t):
        # Two slow steps ending in the painted stance. Each foot holds its
        # world position through its planted half of the gait cycle.
        progress = ramp((t - 0.85) / 2.85)
        stride = progress * 2
        dx = 68 * (1 - progress)
        bob = -3 * math.sin(math.pi * stride) ** 2
        shade = np.exp(-(((x - 502 - dx) / 57) ** 2) - ((y - 356) / 11) ** 2)
        s.canvas *= 1 - 0.34 * shade[..., None]
        for layer, offset in ((far, 0), (near, 1)):
            p = np.clip(stride - offset, 0, 1)
            shift = 68 * (1 - ramp(p))
            lift = -8 * math.sin(p * math.pi)
            s.turn(layer, (577, 325), 0, dx=dx + (shift - dx) * joint, dy=bob + (lift - bob) * joint)
        s.turn(body, (581, 328), 0.037 * math.sin(math.pi * stride), dx=dx, dy=bob)

    s.perform = perform
    return s


def prepare(scene, base):
    cast = {7: (encounter, lamplighter, hounds), 8: (companions, walker, choir)}
    stages = [make(base[-500:]) for make in cast[scene]]
    paper = actors.leaf(base[-500:]) if scene == 8 else None

    def animate(frame, t, weight):
        if weight > 0:
            for stage in stages:
                stage.render(frame[-500:], t, weight if scene==7 else ramp((6.79-t)/.54))
            if paper is not None:
                actors.parchment(frame, paper, t, weight)

    return animate
