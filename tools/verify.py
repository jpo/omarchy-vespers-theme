"""Check the encoded intro files, including local exposure at each light cue."""

import itertools
import json
import subprocess

import cv2 as cv
import light
import numpy as np
import pendants
from render import FPS, ROOT

# Compare peak light to the settled frame, so a simple dawn exposure
# cannot pass these checks without the shafts and illuminated glass.
# Each region gives the cue name, time, bounds and minimum upper-quartile gain.
RADIANCE = {
    1: [
        ("coffers", 5.4, (361, 3, 591, 96), 30),
        ("altar light", 5.65, (445, 319, 511, 408), 30),
        ("aisle", 5.65, (442, 474, 526, 507), 35),
    ],
    2: [
        ("open petals", 3.5, (450, 216, 510, 257), 115),
        ("rose", 5, (437, 198, 523, 272), 55),
        ("lancets", 5, (429, 295, 531, 372), 60),
        ("projected rose", 5, (350, 488, 610, 538), 45),
    ],
    3: [
        ("courtyard sun", 5, (55, 135, 115, 427), 40),
        ("wet pavement", 5, (465, 446, 628, 529), 28),
    ],
    4: [("reflected sun", 5.2, (452, 481, 521, 539), 30)],
    6: [("sunset", 2.6, (362, 148, 470, 227), 14)],
    9: [
        ("branching shafts", 4.95, (276, 22, 372, 204), 35),
        ("sapphire", 4.95, (115, 200, 150, 328), 45),
        ("amber", 4.95, (808, 200, 842, 328), 40),
        ("skylights", 4.95, (452, 14, 508, 245), 30),
        ("capitals", 5, (202, 96, 233, 156), 35),
        ("canopy fringe", 5.22, (450, 365, 510, 380), 28),
        ("marble", 5, (395, 490, 565, 532), 35),
    ],
}


def verify(scene):
    (source,) = ROOT.glob(f"{scene}-*.webp")
    video = ROOT / "intros" / source.with_suffix(".mp4").name
    info = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", video])
    (stream,) = json.loads(info)["streams"]
    expected = {
        "width": 2560,
        "height": 1440,
        "codec_name": "h264",
        "pix_fmt": "yuv420p",
        "nb_frames": str(FPS * 7),
        "r_frame_rate": f"{FPS}/1",
    }
    for key, value in expected.items():
        if stream[key] != value:
            raise ValueError(f"{video.name} has {key}={stream[key]}, expected {value}")

    # Decode every frame. Use the 960 x 540 coordinate space of the wick
    # map so even the smallest sources have a consistent sampling radius.
    decode = ["ffmpeg", "-xerror", "-v", "error", "-i", video, "-vf"]
    raw = subprocess.check_output(
        [*decode, "scale=960:540:flags=area", "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    )
    frames = np.frombuffer(raw, np.uint8).reshape(7 * FPS, 540, 960)
    # Four held frames give the wallpaper player a still handoff. Allow
    # codec noise, but reject a visible jump or a full-frame flash.
    changes = np.array([cv.norm(a, b, cv.NORM_L1) / a.size for a, b in itertools.pairwise(frames)])
    if changes.max() > 5 or changes[-3:].max() > 0.25:
        raise ValueError(f"{video.name} has a frame jump or an unsettled ending")
    if scene == 6:
        # Ignore both the moving sky and the brightest water reflections.
        # A single pool of light must not stand in for an entire district.
        skyline = frames[:, 290:405]
        gain = skyline[round(5.25 * FPS)].astype("f") - skyline[0]
        for i, district in enumerate(np.split(gain, 6, axis=1)):
            if np.count_nonzero(district > 55) < 1000:
                raise ValueError(f"Florence district {i + 1} stayed dark")
    else:
        for x, y, _, at in light.WICKS[scene]:
            x, y = round(x), round(y)

            def sample(sec, x=x, y=y):
                index = round(sec * FPS)
                if (scene == 7 and 420 <= x <= 479 and 350 <= y <= 390) or (
                    scene == 1 and 450 <= x <= 513 and 250 <= y <= 334
                ):
                    x += round(pendants.offset(scene, y * 8 / 3, index / FPS) * 3 / 8)
                return frames[index, y - 1 : y + 2, x - 1 : x + 2].mean()

            before = sample(max(0, at - 0.35))
            after = sample(at + 0.32)
            if after - before < 14:
                raise ValueError(f"{video.name} missed the light at {(x, y)} near {at:.2f}s")

    for cue, at, (left, top, right, bottom), minimum in RADIANCE.get(scene, []):
        region = frames[:, top:bottom, left:right]
        gain = region[round(at * FPS)].astype("f") - region[-1]
        if np.percentile(gain, 75) < minimum:
            raise ValueError(f"{video.name} missing {cue} at {at}s")

    last = subprocess.check_output(
        [
            *decode,
            rf"select=eq(n\,{7 * FPS - 1}),scale=in_color_matrix=bt709",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    still = cv.imread(str(source))
    end = np.frombuffer(last, np.uint8).reshape(still.shape)
    quality = cv.PSNR(still, end)
    if quality < 38:
        raise ValueError(f"{video.name} ends too far from the still ({quality:.1f} dB)")
    print(f"{video.name} passed, final frame {quality:.1f} dB")


if __name__ == "__main__":
    for number in range(1, 10):
        verify(number)
