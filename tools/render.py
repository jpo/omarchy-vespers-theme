"""Render the seven-second Omarchy intros from the original paintings."""

import subprocess
import sys
from pathlib import Path

import braziers
import chapel
import cv2 as cv
import figures
import fire
import flight
import florence
import gilt
import incense
import light
import outdoors
import pendants
import petals
import procession
import radiance
import shower

ROOT = Path(__file__).resolve().parents[1] / "backgrounds"
FPS = 24
cv.setNumThreads(2)


def prepare(scene, base):
    if scene == 6:
        return [florence.prepare(base), outdoors.prepare(scene, base)]
    moves = []
    if scene in (1, 5):
        moves.append(procession.prepare(scene, base))
    if scene in (7, 8):
        moves.append(figures.prepare(scene, base))
    if scene == 4:
        moves.append(chapel.prepare(base))
    if scene == 1:
        moves.extend(gilt.saint(base, i) for i in range(2))
    moves.extend(incense.prepare(scene, base))
    if scene == 3:
        moves.append(light.cypress(base))
    if scene in (3, 4):
        moves.append(light.lamp(scene, base))
    moves.append(light.illumination(scene, base))
    if scene == 4:
        moves.append(chapel.reflection(base))
    if scene == 3:
        moves.append(shower.prepare(base))
        moves.append(outdoors.prepare(scene, base))
    if scene in (1, 2, 9):
        moves.append(radiance.prepare(scene, base))
    if scene in fire.ROUTES:
        moves.append(fire.prepare(scene, base.shape[1] / 960))
    if scene in (2, 9):
        moves.append(flight.prepare(scene, base))
    if scene == 9:
        moves.append(flight.feather)
    if scene == 1:
        moves.extend(braziers.joint(i) for i in range(2))
    if scene == 2:
        moves.append(petals.prepare(base))
    if scene in (1, 7):
        moves.append(pendants.prepare(scene, base))
    if scene == 7:
        moves.append(pendants.taper)
    if scene == 1:
        moves.append(gilt.leaf(base))
    return moves


def render(scene):
    (source,) = ROOT.glob(f"{scene}-*.webp")
    base = cv.imread(str(source))
    assert base.shape == (1440, 2560, 3)
    moves = prepare(scene, base)
    dest = ROOT / "intros" / source.with_suffix(".mp4").name
    tmp = dest.with_suffix(".tmp")
    print("Rendering", dest.name, flush=True)
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "2560x1440",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-vf",
        "scale=out_color_matrix=bt709,format=yuv420p",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-threads",
        "4",
        "-crf",
        "15",
        "-movflags",
        "+faststart",
        "-f",
        "mp4",
        str(tmp),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
        for index in range(7 * FPS):
            t = index / FPS
            u = min(1, max(0, (6.8 - t) / 1.8))
            frame = base.copy()
            if u:
                for move in moves:
                    move(frame, t, u * u * (3 - 2 * u))
            encoder.stdin.write(frame)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f"Could not encode {source}")
    tmp.replace(dest)


if __name__ == "__main__":
    for scene in map(int, sys.argv[1:]) if len(sys.argv) > 1 else range(1, 10):
        render(scene)
