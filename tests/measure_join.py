"""How big is the step from a loop's end back to its start, next to an ordinary step? Picture and sound.

    python tests/measure_join.py clip.mp4 [clip.mp4 ...]        (needs ffmpeg and numpy)

Picture: a step is the mean absolute difference between two neighbouring frames, at 120 pixels wide.
Sound: a step is the mean difference in loudness, over 24 bands from 80 Hz to 14 kHz, between one tenth of a
second and the next. About 1 means the join is like the rest of the clip. A big number means it shows.
Sounds with sharp hits, such as drums, vary a lot from one tenth to the next, so check those by ear.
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


RATE = 32000


def loudness(piece):
    """dB in each band of one piece of stereo sound"""
    power = (np.abs(np.fft.rfft(piece * np.hanning(len(piece))[:, None], axis=0)) ** 2).mean(1)
    freq, edges = np.fft.rfftfreq(len(piece), 1 / RATE), np.geomspace(80, 14000, 25)
    return 10 * np.log10(np.array([power[(freq >= a) & (freq < b)].mean() for a, b in zip(edges, edges[1:])]) + 1e-9)


def sound_steps(path):
    """The same for sound, or None if the clip is silent or has no sound"""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0?", "-f", "f32le", "-ac", "2", "-ar", str(RATE), "-"],
                         capture_output=True).stdout
    wave, tenth = np.frombuffer(raw, np.float32).reshape(-1, 2), RATE // 10
    if len(wave) < 3 * tenth or not wave.any():
        return None
    bands = np.array([loudness(wave[i:i + tenth]) for i in range(0, len(wave) - tenth + 1, tenth)])
    return np.abs(np.diff(bands, axis=0)).mean(1), float(np.abs(loudness(wave[-tenth:]) - bands[0]).mean())


if __name__ == "__main__":
    for path in sys.argv[1:] or sys.exit(__doc__):
        inside, join = steps(path)
        print(f"{path}: {len(inside) + 1} frames, join {join / np.median(inside):.2f}x an ordinary step, "
              f"biggest step inside {inside.max() / np.median(inside):.2f}x")
        if sound := sound_steps(path):
            print(f"    sound: join {sound[1] / np.median(sound[0]):.2f}x an ordinary step, biggest step inside {sound[0].max() / np.median(sound[0]):.2f}x")
