"""How big is the step from a loop's last frame back to its first, next to an ordinary step?

    python tests/measure_join.py clip.mp4 [clip.mp4 ...]        (needs ffmpeg and numpy)

A step is the mean absolute difference between two neighbouring frames, at 120 pixels wide. About 1 means
the join moves like the rest of the clip. A big number means it shows.
"""
import json
import subprocess
import sys

import numpy as np


def steps(path):
    """(the clip's ordinary steps, the step from the last frame to the first)"""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", path],
                           capture_output=True, check=True).stdout
    size = json.loads(probe)["streams"][0]
    w, h = 120, round(120 * size["height"] / size["width"] / 2) * 2
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float32)
    inside = np.abs(np.diff(frames, axis=0)).mean((1, 2, 3))
    return inside, float(np.abs(frames[0] - frames[-1]).mean())


if __name__ == "__main__":
    for path in sys.argv[1:] or sys.exit(__doc__):
        inside, join = steps(path)
        print(f"{path}: {len(inside) + 1} frames, join {join / np.median(inside):.2f}x an ordinary step, "
              f"biggest step inside {inside.max() / np.median(inside):.2f}x")
