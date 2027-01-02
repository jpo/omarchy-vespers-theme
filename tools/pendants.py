"""Swing the brass and its lit wicks from a common suspension point."""

from math import exp, sin
from pathlib import Path

import cv2 as cv
import numpy as np
from fire import ease

# Native crop, overhead fixing, release time, peak displacement and angular frequency.
PENDANTS = {1: (1024, 537, 438, 4.74, 28, 3.18), 7: (932, 802, 132, 1.7, -30, 2.66)}


def sway(scene, t):
    _, _, _, start, amplitude, omega = PENDANTS[scene]
    dt = max(0, t - start)
    return amplitude * sin(omega * dt) * exp(-0.29 * dt) * ease((6.8 - t) / 1.12)


def offset(scene, y, t):
    # The long chain and central stem are rigid. The lower branches follow
    # with the same angular displacement, measured at the lowest tier.
    _, _, pivot, *_ = PENDANTS[scene]
    return sway(scene, t) * (y - pivot) / ((945 if scene == 1 else 1075) - pivot)


def prepare(scene, base):
    x0, y0, pivot, *_ = PENDANTS[scene]
    patch = cv.imread(
        str(Path(__file__).with_name("plates") / f"fixture{scene}.png"), cv.IMREAD_UNCHANGED
    )
    # Track pigment through the open spaces between arms. The wall revealed
    # behind them is a separate, stationary layer, including under the chain.
    top = pivot if scene == 7 else y0
    box = np.s_[top : y0 + 465, x0 + 108 : x0 + 406]
    still = base[box].copy()
    if scene == 7:
        repairs = cv.imread(str(Path(__file__).with_name("plates") / "7.png"))[box]
        take = repairs.any(2)
        still[take] = repairs[take]
    alpha = np.zeros(still.shape[:2], "f")
    plate = still.copy()
    rows = y0 - top
    tile = patch[:465, 108:406]
    alpha[rows:] = tile[:, :, 3] / 255
    plate[rows:] = tile[:, :, :3]
    if rows:
        # Continue the woodwork through the strand above the repair.
        chain = np.zeros_like(alpha, "uint8")
        cv.line(chain, (149, 0), (152, rows), 255, 10)
        over = cv.inpaint(still, chain, 4, cv.INPAINT_NS)
        plate[:rows] = over[:rows]
        alpha[:rows] = cv.GaussianBlur(chain[:rows], (5, 5), 0.84) / 255
    clean = cv.blendLinear(still, plate, 1 - alpha, alpha)
    y, x = np.indices(alpha.shape, "f")
    # In the gaps between links keep the repaired architecture registered.
    # A local matte lets us lift the entire penumbra with a burning candle.
    contrast = cv.absdiff(still, clean).max(2).astype("f")
    opacity = alpha * np.clip((contrast - 5) / 26, 0, 1)
    opacity = cv.GaussianBlur(opacity, (5, 5), 0.85)
    # A comb of widening cast shadows passes across the reveals opposite
    # the moving light. Sample the actual branches for irregular spacing.
    profile = np.maximum(0, clean[:, :, 1].astype("f") - still[:, :, 1]) * alpha
    mask = cv.GaussianBlur(profile, (0, 0), 3.4)
    j, i = np.indices((270, 480), "f")
    u = abs(i - (240 if scene == 1 else 223))
    if scene == 1:
        shadow_x = 151 + (u - 64) * 1.55
        shadow_y = 455 - (179 - j) * 2.45 + 0.6 * u
        reveal = np.clip((u - 29) / 29, 0, 1) * np.clip((111 - u) / 21, 0, 1)
    else:
        shadow_x = 151 + (u - 128) * 0.98
        shadow_y = rows + 250 - (182 - j) * 1.37 + 0.23 * u
        reveal = np.clip((u - 51) / 43, 0, 1) * np.clip((214 - u) / 46, 0, 1)

    def move(frame, t, weight):
        dx = sway(scene, t)
        if abs(dx) < 0.01:
            return
        patch = frame[box]
        shift = offset(scene, y + top, t)
        angle = dx / ((945 if scene == 1 else 1075) - pivot)
        mx = x - shift
        my = y + (x - 151) * angle - 0.5 * angle * shift
        # Adapt the repair to the local animated exposure. Carry the
        # chandelier, including candle halos, without moving the backdrop.
        light = cv.resize(
            cv.GaussianBlur(cv.resize(patch.astype("f") - still, None, fx=0.25, fy=0.25), (0, 0), 4),
            patch.shape[1::-1],
        )
        fill = clean + light
        static = patch + (fill - patch) * alpha[:, :, None]
        moving = cv.remap((patch - fill) * alpha[:, :, None], mx, my, cv.INTER_LINEAR)
        # Replace the uncovered wall only where the new silhouette is opaque.
        cover = cv.remap(opacity, mx, my, cv.INTER_LINEAR)
        old_wall = cv.remap(fill, mx, my, cv.INTER_LINEAR)
        result = static + moving + (old_wall - static) * cover[:, :, None]
        amount = ease((t - PENDANTS[scene][3]) / 0.15) * ease((6.8 - t) / 0.48)
        cv.addWeighted(patch, 1 - amount, result, amount, 0, dst=patch, dtype=cv.CV_8U)
        shade = cv.remap(mask, shadow_x + dx * 1.85, shadow_y, cv.INTER_LINEAR)
        shade *= reveal * amount * weight
        gain = 1 - np.clip(shade * 0.014, 0, 0.37)
        cv.multiply(
            frame, cv.resize(cv.merge([gain] * 3), frame.shape[1::-1]), dst=frame, dtype=cv.CV_8U
        )

    return move


def taper(frame, t, weight):
    """The wax taper swings up from the lamplighter's grasp to the first wick."""
    active = ease((t - 0.12) / 0.5) * (1 - ease((t - 2.36) / 0.92))
    if not active:
        return
    # The man's high hand is pinned to the shoulder turn in figures.lamplighter.
    reach = ease((t + 0.8) / 2.7) * ease((4.5 - t) / 2.6)
    angle = -0.105 * reach
    gx = 1261 + 106 * angle
    gy = 1154 - 13 * angle
    turn = ease((t - 0.27) / 1.42) * ease((3.38 - t) / 1.53)
    theta = -0.48 + 0.58 * turn
    tx = gx + 126 * sin(theta)
    ty = gy - 126 * np.cos(theta)
    region = frame[928:1260, 1100:1420]
    paint = region.copy()

    def point(d):
        return (round(16 * (gx + d * sin(theta) - 1100)), round(16 * (gy - d * np.cos(theta) - 928)))

    for a, b, w, color in [
        (-32, 119, 4, (21, 32, 39)),
        (3, 118, 1, (73, 115, 147)),
        (113, 121, 4, (51, 102, 167)),
        (121, 126, 2, (124, 169, 206)),
    ]:
        cv.line(paint, point(a), point(b), color, w, cv.LINE_AA, 4)
    # Painted knuckles wrap around the shaft, obscuring its centre.
    for d in (-2, 1, 4):
        cv.ellipse(paint, point(d), (70, 25), theta * 57.3, 0, 360, (42, 65, 94), -1, cv.LINE_AA, 4)
    cv.addWeighted(paint, active, region, 1 - active, 0, dst=region)
    y, x = np.indices(region.shape[:2], "f")
    dx = x + 1100 - tx
    dy = y + 928 - ty + 3
    tip = np.exp(-((dx / 2.7) ** 2) - (dy / 5.8) ** 2)
    aureole = np.exp(-(dx * dx + dy * dy) / 341)
    light = tip[:, :, None] * np.float32([202, 241, 255]) + aureole[:, :, None] * np.float32(
        [28, 91, 151]
    )
    # Pool of reflected fire on the face and sleeve as he leans forwards.
    light += np.exp(-(((x - 172) / 30) ** 2) - ((y - 235) / 28) ** 2)[:, :, None] * np.float32(
        [9, 25, 49]
    )
    cv.addWeighted(region, 1, light, active, 0, dst=region, dtype=cv.CV_8U)
