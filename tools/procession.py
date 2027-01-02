"""Choreography for Vespers and Candlelit Nave.

The figure studies use the bottom 520 rows of the native paintings. Coordinates
in the masks and joint positions are measured from the top of that strip.
"""

from math import cos, pi, sin

import cv2
import numpy as np


def ramp(x):
    u = np.clip(x, 0, 1)
    return u * u * (3 - 2 * u)


def cue(t, start, peak, release, end):
    return ramp((t - start) / (peak - start)) * ramp((end - t) / (end - release))


def turn(x, y, cx, cy, angle):
    """Inverse rotation about a joint for the texture lookup."""
    c, s = cos(angle) - 1, sin(angle)
    return c * (x - cx) + s * (y - cy), c * (y - cy) - s * (x - cx)


def blend(under, over, amount):
    under[:] = np.clip(under + (over.astype(np.float32) - under) * amount, 0, 255).round()


class Figure:
    def __init__(self, art, points, margin=25, soften=0.68):
        poly = np.array(points, np.int32).reshape(-1, 2)
        x0, y0 = np.maximum(poly.min(0) - margin, 0)
        x1, y1 = np.minimum(poly.max(0) + margin, art.shape[1::-1])
        self.rect = np.s_[y0:y1, x0:x1]
        self.paint = art[self.rect]
        self.x0, self.y0 = x0, y0
        self.x, self.y = np.meshgrid(
            np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32)
        )
        mask = np.zeros(self.paint.shape[:2], np.uint8)
        cv2.fillPoly(mask, [poly - (x0, y0)], 255, cv2.LINE_AA)
        self.mask = cv2.GaussianBlur(mask, (0, 0), soften)
        self.alpha = self.mask.astype(np.float32) / 255

    def clear(self, frame, fill=None):
        region = frame[self.rect]
        hole = cv2.dilate(self.mask, np.ones((3, 3), np.uint8))
        if fill is None:
            fill = cv2.inpaint(region, hole, 3, cv2.INPAINT_TELEA)
        blend(region, fill, cv2.GaussianBlur(hole, (5, 5), 0.85)[..., None] / 255.0)

    def draw(self, frame, x, y, offset=(0, 0), light=1.0):
        x = (x - self.x0).astype(np.float32)
        y = (y - self.y0).astype(np.float32)
        dx, dy = offset
        top, left = self.y0 + dy, self.x0 + dx
        h, w = x.shape
        dst = frame[top : top + h, left : left + w]
        opacity = cv2.remap(self.alpha, x, y, cv2.INTER_LINEAR)
        colors = cv2.remap(self.paint, x, y, cv2.INTER_CUBIC)
        blend(dst, colors * light, opacity[..., None])


def vespers(art):
    floor = art.copy()
    clergy = [
        Figure(
            art,
            [
                999, 394, 1003, 389, 1009, 390, 1011, 398, 1008, 404, 1018, 411,
                1021, 425, 1025, 428, 1021, 440, 1025, 483, 1017, 487, 1017, 493,
                991, 493, 991, 486, 986, 482, 991, 439, 988, 431, 991, 411,
                1000, 405,
            ],
            65,
        ),
        Figure(
            art,
            [
                1051, 389, 1056, 383, 1063, 384, 1066, 391, 1061, 398, 1072, 406,
                1078, 420, 1075, 493, 1064, 498, 1036, 496, 1036, 492, 1028, 490,
                1033, 439, 1032, 428, 1039, 407, 1053, 399,
            ],
            65,
        ),
        Figure(
            art,
            [
                1089, 396, 1092, 391, 1100, 392, 1102, 401, 1099, 405, 1110, 411,
                1118, 436, 1116, 445, 1122, 491, 1116, 494, 1115, 499, 1086, 504,
                1069, 496, 1074, 444, 1073, 436, 1080, 411, 1091, 405,
            ],
            65,
        ),
    ]
    # The opposite aisle supplies the mosaic hidden by the procession.
    mirrored = np.roll(art[:, ::-1], 10, axis=1)
    yy, xx = np.mgrid[363:520, 934:1158]
    cover = ramp((yy - 364) / 18) * ramp((xx - 939) / 41) * ramp((1157 - xx) / 31)
    blend(floor[363:, 934:1158], mirrored[363:, 934:1158], cover[..., None])

    servers = []
    for cx, direction in [(1142, 1), (1172, 1), (1421, -1), (1446, -1)]:
        shape = np.array(
            [
                [-6, 298],
                [-2, 293],
                [4, 294],
                [6, 300],
                [4, 304],
                [13, 311],
                [14, 331],
                [11, 342],
                [-13, 342],
                [-16, 322],
                [-10, 310],
                [-4, 304],
            ]
        )
        shape[:, 0] += cx
        server = Figure(art, shape, 10)
        server.clear(floor)
        servers.append((server, direction))

    def animate(frame, t):
        frame[:] = floor
        for index, (server, direction) in enumerate(servers):
            bow = cue(t - index * 0.13, 0.4, 1.65, 2.4, 3.8) + 0.45 * cue(t, 4.25, 5, 5.1, 6.7)
            amount = bow * ramp((337 - server.y) / 34)
            server.draw(frame, server.x - 3.4 * direction * amount, server.y - 7 * amount)

        for i, (f, cx, foot) in enumerate(zip(clergy, (1005, 1056, 1096), (493, 496, 501))):
            # Approach along the floor's vanishing lines. A different last
            # footfall for each cleric prevents the procession marching in lockstep.
            remaining = max(0.0, (5.25 + 0.45 * i) - t)
            travel = remaining**2 / (remaining + 0.65)
            depth = 1 / (1 - 0.044 * travel)
            dx = (cx - 1280) * (depth - 1)
            dy = (foot - 237) * (depth - 1)
            phase = 2 * pi * (0.74 + 0.045 * i) * travel + i * 1.9
            moving = ramp(remaining / 0.65)
            lean = 3.5 * moving * sin(phase)
            nod = 5 * cue(t - 0.18 * i, 4.8, 5.6, 5.8, 6.8)
            # Soft directional contact shadows travel with each bearer.
            rx, ry = f.x - cx - dx, f.y - foot - dy
            shade = np.exp(-(((rx + 0.75 * ry) / (24 * depth)) ** 2) - (np.maximum(-ry, 0) / 6) ** 2)
            frame[f.rect][:] = frame[f.rect] * (1 - 0.38 * shade[..., None])
            x, y = rx / depth, ry / depth
            hem = ramp((y + 55) / 50)
            head = ramp((-y - 57) / 33)
            x -= lean * (1 - hem) + 3.7 * moving * hem * sin(phase - 1.4)
            y += moving * (2.3 * cos(phase * 2) * (1 - hem) + 4.7 * hem * np.sin(phase + x * 0.105))
            f.draw(frame, x + cx, y + foot - nod * head)

    return animate


def prepare(scene, base):
    art = base[920:].copy()
    render = {1: vespers, 5: nave}[scene](art)

    def animate(frame, t, weight):
        if weight <= 0:
            return
        strip = frame[920:]
        render(strip, t)
        if weight < 1:
            cv2.addWeighted(strip, weight, art, 1 - weight, 0, dst=strip)

    return animate


def nave(art):
    aisle = art.copy()
    dog = Figure(
        art,
        [
            1822, 407, 1823, 392, 1831, 385, 1826, 399, 1829, 407, 1841, 417,
            1860, 421, 1878, 415, 1887, 406, 1898, 405, 1915, 417, 1914, 424,
            1906, 426, 1893, 424, 1887, 436, 1895, 444, 1910, 452, 1911, 456,
            1883, 450, 1878, 441, 1856, 435, 1866, 448, 1861, 449, 1844, 435,
            1838, 437, 1813, 456, 1810, 463, 1805, 462, 1809, 452, 1824, 437,
            1832, 419,
        ],
        37,
    )
    # Continue the runner under the dog using the adjacent woven pattern.
    carpet = cv2.remap(art, dog.x - 96, dog.y, cv2.INTER_LINEAR)
    # The runner's gold edging runs diagonally across the dog's path.
    edge = dog.x - (1834 + 0.81 * (dog.y - 400))
    mosaic = cv2.remap(art, dog.x - 58, dog.y - 60, cv2.INTER_LINEAR)
    runner = ramp((dog.y - 393) / 9) * ramp((10 - edge) / 9)
    blend(mosaic, carpet, runner[..., None])
    dog.clear(aisle, mosaic)
    # Foreground coat, legs and two canes occlude the moving dog.
    occlusion = np.zeros(art.shape[:2], np.uint8)
    for outline in [
        [
            1600, 350, 1658, 350, 1673, 419, 1646, 425, 1622, 479, 1604, 483,
            1615, 441, 1568, 480, 1553, 470, 1594, 432, 1571, 423,
        ],
        [1636, 415, 1643, 414, 1662, 500, 1656, 500],
        [1663, 420, 1668, 418, 1687, 503, 1682, 503],
    ]:
        cv2.fillPoly(occlusion, [np.array(outline).reshape(-1, 2)], 255, cv2.LINE_AA)
    front = np.s_[349:510, 1540:1690]
    matte = cv2.GaussianBlur(occlusion[front], (5, 5), 0.8)[..., None] / 255.0
    sy, sx = np.mgrid[443:476, 1790:1930]
    contact = 0.42 * np.exp(-(((sx - 1860) / 49) ** 2) - ((sy - 458) / 7) ** 2)
    elder = Figure(
        art,
        [
            1637, 326, 1640, 318, 1654, 314, 1664, 324, 1661, 348, 1670, 409,
            1645, 425, 1605, 410, 1596, 376, 1600, 350, 1617, 335,
        ],
    )
    elder.clear(aisle)
    foreground = aisle[front].copy()
    priest = Figure(
        art,
        [
            778, 274, 783, 262, 796, 259, 807, 267, 810, 278, 807, 284,
            829, 308, 831, 324, 841, 327, 841, 340, 832, 355, 788, 348,
            768, 320,
        ],
    )
    priest.clear(aisle)
    speaker = Figure(
        art,
        [
            839, 257, 847, 246, 862, 246, 876, 265, 882, 278, 898, 284,
            921, 306, 942, 326, 940, 336, 927, 333, 925, 355, 892, 359,
            850, 345, 826, 319, 831, 299, 847, 283,
        ],
    )
    speaker.clear(aisle)
    lady = Figure(
        art,
        [
            1216, 456, 1238, 339, 1223, 328, 1229, 303, 1240, 284, 1249, 274,
            1259, 248, 1269, 241, 1281, 244, 1296, 278, 1311, 295, 1320, 323,
            1311, 340, 1302, 345, 1310, 458, 1260, 463,
        ],
    )
    lady.clear(aisle)
    boy = Figure(
        art,
        [
            1156, 402, 1159, 330, 1167, 318, 1162, 309, 1168, 298, 1182, 295,
            1190, 303, 1185, 319, 1200, 328, 1211, 351, 1208, 395, 1194, 402,
        ],
    )
    boy.clear(aisle)
    bearers = []
    for cx, direction, path in [
        (
            420,
            1,
            [
                390, 373, 402, 318, 414, 302, 409, 289, 415, 277, 424, 275,
                433, 288, 430, 300, 444, 316, 455, 337, 455, 380, 438, 390,
                425, 377, 407, 379,
            ],
        ),
        (
            495,
            -1,
            [
                455, 374, 473, 326, 485, 313, 483, 297, 492, 287, 503, 288,
                510, 297, 505, 311, 530, 333, 539, 367, 534, 379, 520, 376,
                521, 389, 505, 376, 472, 385,
            ],
        ),
    ]:
        bearer = Figure(art, path, 18)
        bearer.clear(aisle)
        bearers.append((bearer, cx, direction))
    # Extract each torch as a light contribution over the dark colonnade.
    torches = Figure(
        art,
        [
            441, 335, 442, 263, 432, 218, 425, 179, 431, 100, 460, 117,
            462, 180, 482, 116, 519, 50, 571, 20, 562, 87, 525, 177,
            489, 211, 476, 252, 489, 317, 483, 318, 462, 257, 450, 256,
            447, 333,
        ],
        23,
        2.8,
    )
    torches.clear(aisle)
    # Isolate pale blue smoke by chroma. The dark architectural lines
    # visible through it must stay locked to the stone.
    b, _g, r = cv2.split(torches.paint.astype(np.float32))
    plume = ramp((185 - torches.y) / 35)
    mist = ramp((b - r + 5) / 14) * ramp((b - 42) / 42) * torches.alpha
    still = torches.paint.astype(np.float32) - mist[..., None] * np.array([49, 44, 36], np.float32)
    blend(aisle[torches.rect], still, plume[..., None])
    emission = (torches.paint.astype(np.float32) - aisle[torches.rect]) * torches.alpha[..., None]
    x, y = torches.x, torches.y
    left = ramp((462 - x) / 10)
    smoke = ramp((245 - y) / 104)

    def animate(frame, t):
        frame[:] = aisle
        # A hound trots across the nave and slows to investigate. Front
        # and rear limbs alternate stance, with a quicker independent tail.
        u = ramp((t - 0.28) / 4.52)
        distance = 400 * (1 - u)
        offset = -round(distance)
        stride = 2 * pi * distance / 67
        running = ramp(u * 10) * ramp((1 - u) * 8)
        x, y = dog.x + distance + offset, dog.y.copy()
        leg = ramp((y - 427) / 30)
        paws = np.tanh((x - 1859) / 13)
        x += running * leg * paws * 14 * (1 - cos(stride))
        y += running * (3.7 * cos(2 * stride) + 9 * leg * np.maximum(paws * sin(stride), 0))
        tail = ramp((420 - y) / 12) * ramp((1841 - x) / 12)
        head = ramp((x - 1874) / 17) * ramp((450 - y) / 17)
        ax, ay = turn(x, y, 1837, 420, 0.48 * sin(13 * t))
        bx, by = turn(x, y, 1882, 427, 0.48 * cue(t, 4.45, 5, 5.22, 6.18) - 0.12 * sin(5 * t))
        shadow = frame[443:476, 1790 + offset : 1930 + offset]
        shadow[:] = shadow * (1 - contact[..., None])
        dog.draw(frame, x + ax * tail + bx * head, y + ay * tail + by * head, (offset, 0))
        blend(frame[front], foreground, matte)

        x, y = elder.x, elder.y
        stoop = cue(t, 1.8, 2.65, 3.4, 4.3)
        lean = ramp((409 - y) / 72)
        ax, ay = turn(x, y, 1640, 346, 0.23 * stoop - 0.09 * sin(3.2 * t))
        head = ramp((355 - y) / 19)
        elder.draw(frame, x + head * ax - 7 * stoop * lean, y + head * ay - 8 * stoop * lean)

        # A visitor points down the aisle. The priest turns in answer.
        x, y = speaker.x, speaker.y
        gesture = cue(t, 0.35, 1.19, 1.4, 2.15) + 0.82 * cue(t, 2.6, 3.07, 3.86, 4.85)
        arm = ramp((x - 879) / 30) * ramp((362 - y) / 28)
        ax, ay = turn(x, y, 885, 299, -0.44 * gesture)
        bx, by = turn(x, y, 858, 281, 0.22 * sin(3.4 * t))
        head = ramp((291 - y) / 16)
        speaker.draw(frame, x + ax * arm + bx * head, y + ay * arm + by * head)
        x, y = priest.x, priest.y
        nod = cue(t, 1.5, 2.05, 2.3, 2.87) + 0.8 * cue(t, 3.7, 4.14, 4.33, 5.1)
        ax, ay = turn(x, y, 789, 294, 0.3 * nod - 0.08)
        head = ramp((302 - y) / 22)
        priest.draw(frame, x + ax * head, y + ay * head - 3 * nod * head)

        # The lady bends toward the page, who looks up and then follows
        # her gaze. Her hands rise together while the skirt stays planted.
        bend = cue(t, 0.63, 1.97, 2.96, 4.26)
        x, y = lady.x, lady.y
        ax, ay = turn(x, y, 1273, 356, -0.15 * bend)
        bx, by = turn(x, y, 1268, 280, -0.27 * bend + 0.055 * sin(3 * t))
        head = ramp((292 - y) / 21)
        chest = ramp((393 - y) / 69)
        hands = np.exp(-(((x - 1266) / 29) ** 2) - ((y - 327) / 16) ** 2)
        lady.draw(
            frame,
            x + ax * chest + bx * head,
            y + ay * chest + by * head + hands * (7 * bend + 2 * sin(t * 4)),
        )
        x, y = boy.x, boy.y
        reply = cue(t, 1.6, 2.48, 3.13, 3.85)
        ax, ay = turn(x, y, 1178, 326, 0.31 * reply - 0.08 * sin(5 * t))
        head = ramp((337 - y) / 17)
        boy.draw(frame, x - 5 * reply * ramp((392 - y) / 60) + ax * head, y + ay * head)

        lifts = []
        for idx, (bearer, cx, direction) in enumerate(bearers):
            x, y = bearer.x, bearer.y
            lift = cue(t - 0.44 * idx, 0.13, 1.43, 2.15, 3.86) + 0.42 * cue(t, 4, 4.58, 4.83, 5.8)
            lifts.append(9 * lift)
            ax, ay = turn(x, y, cx, 305 + 11 * idx, direction * (0.19 * lift + 0.08 * sin(3 * t)))
            head = ramp((319 + 11 * idx - y) / 20)
            arm = ramp(((x - cx) * direction + 4) / 24) * ramp((388 - y) / 49)
            bearer.draw(frame, x + ax * head, y + ay * head + 9 * lift * arm)
        x, y = torches.x, torches.y
        lift = left * lifts[0] + (1 - left) * lifts[1]
        flicker = np.sin(13 * t + y * 0.065) + 0.55 * np.sin(22 * t + y * 0.087)
        dx = smoke * (5 * np.sin(y * 0.057 + 5 * t) + 2 * np.sin(y * 0.114 + 7 * t))
        dy = lift + smoke * 3 * flicker
        light = cv2.remap(
            emission,
            (x + dx - torches.x0).astype(np.float32),
            (y + dy - torches.y0).astype(np.float32),
            cv2.INTER_LINEAR,
        )
        add = light * (1 + 0.15 * flicker[..., None] * ramp((275 - y) / 28)[..., None])
        frame[torches.rect] = np.clip(frame[torches.rect] + add, 0, 255)

    return animate
