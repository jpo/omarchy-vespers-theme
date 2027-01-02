"""Florence at dusk. Positions measured on a 1600 × 900 study."""

from math import cos, pi, sin

import cv2 as cv
import numpy as np


def river_time(x):
    """Street lamps run from the Ponte Vecchio out along both banks."""
    return 0.52 + np.abs(x - 184) * 0.00265


def smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


# Skyline of the illuminated buildings and their lower edge at the quay.
# The gaps at the bridge arches and below the parapet are left for the water.
BLOCKS = [
    [(0, 538), (45, 547), (48, 607), (0, 606)],
    [
        (42, 527),
        (198, 528),
        (200, 557),
        (307, 550),
        (340, 564),
        (340, 584),
        (409, 580),
        (430, 599),
        (460, 614),
        (469, 584),
        (641, 600),
        (667, 637),
        (687, 655),
        (687, 615),
        (735, 624),
        (735, 656),
        (765, 664),
        (765, 634),
        (829, 643),
        (871, 637),
        (872, 620),
        (943, 630),
        (944, 642),
        (1048, 644),
        (1050, 696),
        (1090, 701),
        (1090, 661),
        (1157, 654),
        (1265, 669),
        (1272, 701),
        (1289, 708),
        (1290, 642),
        (1484, 659),
        (1527, 694),
        (1530, 664),
        (1600, 676),
        (1600, 787),
        (1250, 737),
        (1070, 715),
        (827, 684),
        (625, 657),
        (439, 631),
        (305, 610),
        (218, 585),
        (43, 583),
    ],
    [(393, 529), (734, 525), (794, 544), (961, 558), (962, 573), (712, 555), (563, 561), (415, 553)],
    [(1217, 582), (1260, 570), (1334, 595), (1332, 634), (1220, 618)],
    [(138, 510), (196, 517), (195, 542), (138, 534)],
    [(823, 617), (868, 612), (868, 625), (824, 634)],
]

# Architectural floodlighting follows the stonework, with the lantern of
# Brunelleschi's dome coming up last.
MONUMENTS = [
    (2.15, [(540, 506), (688, 503), (686, 525), (541, 535)]),
    (
        2.52,
        [
            (559, 505),
            (557, 446),
            (562, 421),
            (568, 420),
            (571, 404),
            (580, 422),
            (584, 452),
            (581, 467),
            (582, 506),
        ],
    ),
    (2.94, [(1328, 625), (1350, 583), (1350, 555), (1559, 568), (1556, 630)]),
    (
        3.21,
        [
            (1557, 620),
            (1561, 504),
            (1570, 489),
            (1574, 433),
            (1584, 397),
            (1593, 439),
            (1590, 488),
            (1600, 512),
            (1600, 630),
        ],
    ),
    (
        3.77,
        [
            (875, 533),
            (880, 475),
            (903, 496),
            (946, 502),
            (1014, 496),
            (1084, 491),
            (1108, 534),
            (1031, 536),
            (992, 530),
            (938, 537),
        ],
    ),
    (4.16, [(905, 533), (906, 441), (933, 441), (932, 534)]),
    (
        4.59,
        [
            (1013, 502),
            (1014, 474),
            (1020, 458),
            (1044, 432),
            (1046, 414),
            (1051, 399),
            (1058, 431),
            (1079, 452),
            (1089, 478),
            (1088, 505),
        ],
    ),
]


def _inhabitants(frame, t):
    # At this scale the nearest houses have windows only 8–14 pixels
    # wide. Move silhouettes behind the openings; never over the mullions.
    for left, top, w, h, at, speed in [
        (1448, 1028, 9, 18, 2.6, 0.82),
        (1500, 1036, 8, 14, 4.01, -1.19),
        (1544, 1045, 9, 11, 2.88, 0.68),
        (1793, 1102, 10, 17, 3.85, 1.53),
        (1920, 1097, 14, 19, 4.6, -1.33),
        (1666, 1043, 7, 11, 3.24, 0.81),
    ]:
        u = (t - at) / abs(speed)
        if not 0 < u < 1:
            continue
        direction = u if speed > 0 else 1 - u
        y, x = np.indices((h, w), "f")
        x = (x - w * (2.1 * direction - 0.55)) / h
        y = y / h + 0.027 * sin(4 * pi * u)
        head = smooth((0.163 - np.hypot(0.97 * x, y - 0.37)) / 0.077)
        cloak = smooth((0.14 + 0.19 * (y - 0.42) - np.abs(x - 0.026)) / 0.06) * smooth((y - 0.41) / 0.21)
        area = frame[top : top + h, left : left + w]
        opacity = np.maximum(head, cloak) * smooth((area[:, :, 1].astype("f") - 120) / 82) * 0.83
        area[:] = area + (np.float32([19, 27, 38]) - area) * opacity[:, :, None]


def _bells(frame, t):
    # Backlight the three belfry openings and swing each bronze bell on
    # a separate pivot. The clappers lag their yokes through the reversal.
    for cx, top, w, h, at in [
        (917, 701, 11, 16, 2.26),
        (1463, 748, 6, 19, 4.21),
        (1480, 748, 6, 19, 4.36),
    ]:
        age = t - at
        strength = smooth(age / 0.52) * (1 - smooth((t - 5.63) / 1.08))
        if not strength:
            continue
        y, x = np.indices((h, w), "f")
        x -= w / 2
        opening = smooth((w * 0.54 - np.abs(x)) / 1.25) * smooth((y + 1 - x * x / w) / 2)
        swing = age * 4.25
        angle = 0.63 * sin(swing) * strength
        u = x * cos(angle) + (y - 2) * sin(angle)
        v = (y - 2) * cos(angle) - x * sin(angle)
        length = h * 0.54
        lip = w * (0.16 + 0.2 * np.clip(v / length, 0, 1) ** 3)
        bell = smooth(lip + 0.5 - np.abs(u)) * smooth(v + 0.3) * smooth(length - v + 1)
        clapper = smooth(1.5 - np.hypot(u - 1.6 * cos(swing), v - length - 1))
        mask = np.maximum(bell, clapper)
        backlight = np.float32([91, 175, 232]) * (1 - 0.86 * mask[:, :, None])
        patch = frame[top : top + h, cx - w // 2 : cx - w // 2 + w]
        patch[:] = patch + (backlight - patch) * (strength * opening)[:, :, None]


def prepare(base):
    s = base.shape[1] / 1600
    top, bottom = round(385 * s), round(808 * s)
    src = base[top:bottom]
    y, x = np.indices(src.shape[:2], "f")
    x /= s
    y = (y + top) / s

    def region(points):
        mask = np.zeros(src.shape[:2], np.uint8)
        cv.fillPoly(mask, [np.rint(np.asarray(points) * s - (0, top)).astype("i")], 255)
        return mask

    walls = np.maximum.reduce([region(p) for p in BLOCKS])
    # Include the banks, the road over the bridge and the arch lights.
    streets = np.maximum(walls, region([(45, 547), (241, 563), (242, 601), (49, 599)]))
    streets |= region(
        [
            (187, 589),
            (399, 636),
            (476, 636),
            (613, 665),
            (616, 679),
            (499, 648),
            (362, 655),
            (338, 647),
            (194, 611),
        ]
    )
    streets |= region([(0, 515), (139, 516), (198, 535), (205, 552), (0, 537)])
    streets |= region([(62, 630), (222, 615), (228, 645), (72, 668)])
    streets |= region([(184, 516), (204, 515), (209, 550), (184, 553)])
    streets |= region([(377, 619), (415, 621), (415, 642), (377, 644)])
    streets |= region([(51, 544), (191, 545), (192, 562), (52, 562)])
    skyline = (y > 488 + (x - 930) * 0.012) & (y < 568) & (x > 230)
    blue, green, red = cv.split(src.astype("f"))
    gold = smooth((red - blue - 9) / 38) * smooth((red - 64) / 97)
    strength = np.maximum(gold, smooth((green - 110) / 95))
    unlit = np.maximum(streets / np.float32(255), skyline.astype("f")) * strength
    unlit = cv.GaussianBlur(unlit, (0, 0), 2.6) * 0.48 + unlit * 0.52

    # A seeded schedule gives individual households distinct times while
    # keeping adjacent windows on one floor together.
    rng = np.random.default_rng(1512)
    times = river_time(x)
    district = rng.uniform(0.6, 4.4, (60, 58)).astype("f")
    blocks = district[(y // 15).astype(int), (x // 28).astype(int)]
    times = np.where(y < 565, blocks, times)
    # Preserve the line of light leading into the old bridge.
    times[(y < 585) & (x < 240)] = 0.31 + 0.002 * np.abs(x[(y < 585) & (x < 240)] - 181)
    landmark = np.zeros_like(x)
    for start, points in MONUMENTS:
        area = region(points)
        landmark[area > 0] = 1
        shift = np.where(area, y, 0).max() - y
        times[area > 0] = start + shift[area > 0] * 0.003
        unlit = np.maximum(unlit, cv.GaussianBlur(area, (0, 0), 3) / np.float32(255) * 0.96)

    # Find the dark apertures between the stone mullions at native resolution.
    # Reject horizontal rooflines, branches and long borders between buildings.
    contrast = cv.morphologyEx(
        green, cv.MORPH_BLACKHAT, cv.getStructuringElement(cv.MORPH_RECT, (13, 3))
    )
    candidates = ((contrast > 21) & (walls > 0) & (green < 121)).astype("uint8")
    _, labels, stats, centres = cv.connectedComponentsWithStats(candidates)
    delays = np.full(len(stats), 10, "f")
    wattage = np.zeros(len(stats), "f")
    for i, (a, b, w, h, n) in enumerate(stats[1:], 1):
        u, v = centres[i]
        px, py = int(u), int(v)
        if not (2 <= w <= 14 and 4 <= h <= 26 and 1.04 * w <= h <= 4.9 * w and n >= 0.47 * w * h):
            continue
        if rng.random() < 0.31:
            continue
        delays[i] = np.clip(
            0.65 * blocks[py, px] + 0.35 * times[py, px] + rng.normal(0, 0.39), 0.32, 5.1
        )
        wattage[i] = rng.uniform(0.46, 1.05)
    cores = wattage[labels]
    windows = delays[labels]
    # Distant streets and bright points on the hills. Use the actual painted
    # highlights as emitters so the clusters respect roof and tree silhouettes.
    local = cv.dilate(red, np.ones((9, 11), np.uint8))
    peaks = (red == local) & (red > 78) & (red - blue > 13) & (y > 490) & (y < 620) & (x > 222)
    peaks &= (walls == 0) & (unlit < 0.77)
    peaks &= (y < 557) | ((x > 690) & (x < 1345))
    for row, col in zip(*np.nonzero(peaks)):
        if rng.random() > 0.56:
            continue
        radius = 1 if red[row, col] < 136 else 2
        cv.circle(cores, (int(col), int(row)), radius, float(rng.uniform(0.37, 0.91)), -1)
        cv.circle(windows, (int(col), int(row)), radius, float(blocks[row, col]), -1)

    # Rows of tiny windows in the middle distance sit below the roof
    # ridges. Find vertical recesses which are too small to segment as
    # complete apertures. Keep these dimmer than the nearer lamps.
    far = (y > 500) & (
        y < np.interp(x, [0, 240, 475, 687, 929, 1290, 1600], [527, 546, 582, 616, 609, 570, 549])
    )
    far &= (walls == 0) & (unlit < 0.2) & (red > 34) & (red < 99) & (contrast > 7)
    far &= contrast == cv.dilate(contrast, np.ones((11, 12), np.uint8))
    for row, col in zip(*np.nonzero(far)):
        if rng.random() > 0.52:
            continue
        cores[row : row + 3, col : col + 2] = rng.uniform(0.35, 0.86)
        windows[row : row + 3, col : col + 2] = np.clip(
            blocks[row, col] + rng.normal(0, 0.46), 0.46, 4.95
        )
    # Finish the warm pools at the quay, including each vertical lamp and
    # the small halos present in the painting before the lamps are lit.
    line = np.interp(
        x, [0, 184, 275, 438, 630, 802, 1054, 1220, 1600], [597, 581, 600, 628, 655, 679, 705, 732, 782]
    ).astype("f")
    road = np.exp(-(((y - line) / 12) ** 2)) * strength
    road = np.maximum(road, ((x < 242) & (y >= 535) & (y < 599)) * strength)
    unlit = np.maximum(unlit, road)
    times = np.where(road > 0.15, river_time(x), times)
    # Cool, dark masonry remains visible behind extinguished highlights.
    # Compress highlights into the local twilight range while retaining
    # the facade engraving. Subtraction would clip the shadows to black.
    luma = cv.cvtColor(src, cv.COLOR_BGR2GRAY).astype("f")
    stone = (17 + 25 * (1 - np.exp(-luma / 85)))[:, :, None] * np.float32([1.03, 1, 0.95])
    # Continue the hills behind the distant beacon halos, instead of
    # replacing the haze around the bulbs with flat discs.
    sky = np.float32([85, 78, 69])
    stone += (sky - stone) * (smooth((506 - y) / 20) * (1 - landmark))[:, :, None]
    detail = luma - cv.GaussianBlur(luma, (0, 0), 3)
    stone += np.clip(detail * 0.35, -14, 14)[:, :, None] * smooth((y - 491) / 24)[:, :, None]
    off = unlit[:, :, None]
    bounce = src.astype("f") * np.float32([0.04, 0.15, 0.26]) * unlit[:, :, None]
    # Keep each distant lamp and its surrounding halo on the same cue.
    for px, py in [
        (496, 494),
        (528, 493),
        (820, 504),
        (840, 502),
        (1145, 493),
        (1222, 505),
        (1098, 497),
        (1277, 507),
        (1498, 523),
        (573, 540),
        (198, 518),
    ]:
        m = (x - px) ** 2 + (y - py) ** 2 < 15**2
        times[m] = blocks[round(py * s) - top, round(px * s)]
    times = cv.GaussianBlur(times, (0, 0), 3)
    dusk = np.float32([0.18, 0.35, 0.5])

    def move(frame, t, weight):
        city = frame[top:bottom]
        # Leave the cool light on the ridge, and give the foreground a
        # continuous twilight exposure beneath the individual switch-ons.
        cv.multiply(frame, tuple(1 - dusk.astype(float) * (1 - smooth(t / 5.6))) + (1.0,), dst=frame)
        lit = smooth((t - times) / 0.49)[:, :, None]
        light = cores * smooth((t - windows) / 0.28)
        light = cv.GaussianBlur(light, (0, 0), 0.68)
        pool = cv.GaussianBlur(light, (0, 0), 3.25)
        spill = cv.resize(
            cv.GaussianBlur(
                cv.resize(light, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA), (0, 0), 3.1
            ),
            light.shape[1::-1],
        )
        extra = light[:, :, None] * np.float32([69, 156, 220]) + (pool + spill * 0.95)[
            :, :, None
        ] * np.float32([34, 85, 129])
        # Let the additional window lights settle floor by floor as
        # the painted illumination takes over.
        settle = smooth((6.8 - t) / (1.4 + blocks * 0.24))
        change = (1 - lit) * off * (stone - city) + weight * lit * bounce + extra * settle[:, :, None]
        cv.add(city, change, dst=city, dtype=cv.CV_8U)

        _inhabitants(frame, t)
        _bells(frame, t)

    return move
