"""Check the encoded intro files, including local exposure at each light cue."""

import json
import subprocess

import cv2 as cv
import light
import numpy as np
from render import FPS, ROOT

# Compare peak light to the settled frame, so a simple dawn exposure
# cannot pass these checks without the shafts and illuminated glass.
# Each region gives the cue name, time, bounds and minimum upper-quartile gain.
RADIANCE = {
    1: [("sanctuary rays", 5.65, (325, 245, 640, 424), 30), ("aisle", 5.65, (442, 474, 526, 507), 35)],
    2: [
        ("rose", 5, (437, 198, 523, 272), 55),
        ("lancets", 5, (429, 295, 531, 372), 60),
        ("projected light", 5, (391, 385, 510, 458), 45),
    ],
    9: [
        ("sapphire", 4.95, (115, 200, 150, 328), 45),
        ("amber", 4.95, (808, 200, 842, 328), 40),
        ("vault rays", 4.95, (412, 100, 547, 340), 30),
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
            samples = frames[:, y - 1 : y + 2, x - 1 : x + 2].mean(axis=(1, 2))
            before = samples[round(max(0, at - 0.35) * FPS)]
            after = samples[round((at + 0.32) * FPS)]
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
