"""Per-camera image metrics and beat detection, using ffmpeg + OpenCV + numpy."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .premiere_xml import Camera, SourceSequence

W, H = 320, 180
FFMPEG = "ffmpeg"  # set by cli (--ffmpeg / auto-detect)
METRICS = ("sharp", "bright", "clip_hi", "clip_lo", "motion", "shake")


def _ffmpeg_frames(path: str, start_s: float, dur_s: float, fps: float):
    cmd = [FFMPEG, "-v", "error", "-nostdin", "-hwaccel", "auto", "-ss", f"{start_s:.3f}",
           "-i", path, "-t", f"{dur_s:.3f}", "-an", "-vf", f"fps={fps},scale={W}:{H},format=gray",
           "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    size = W * H
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(H, W)
    finally:
        proc.stdout.close()
        err = proc.stderr.read().decode(errors="replace")
        proc.wait()
        if proc.returncode not in (0, None) and err:
            raise RuntimeError(f"ffmpeg failed on {path}: {err.strip()[:500]}")


_WIN = cv2.createHanningWindow((W, H), cv2.CV_32F)


def frame_metrics(gray: np.ndarray, prev: np.ndarray | None) -> tuple[float, ...]:
    g = gray.astype(np.float32)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    bright = float(g.mean() / 255.0)
    clip_hi = float((gray >= 250).mean())
    clip_lo = float((gray <= 8).mean())
    if prev is None:
        motion, shake = np.nan, np.nan
    else:
        p = prev.astype(np.float32)
        motion = float(np.abs(g - p).mean() / 255.0)
        (dx, dy), resp = cv2.phaseCorrelate(p, g, _WIN)
        # weight by response so that subject motion (low coherence) is not read as camera shake
        shake = float(np.hypot(dx, dy) * min(1.0, resp / 0.3))
    return sharp, bright, clip_hi, clip_lo, motion, shake


def analyze_camera(cam: Camera, fps_seq: float, n_samples: int, step: float) -> np.ndarray:
    """Return array (len(METRICS), n_samples), NaN where the camera has no media."""
    out = np.full((len(METRICS), n_samples), np.nan, dtype=np.float32)
    for clip in cam.clips:
        t0 = clip.start / fps_seq
        dur = (clip.end - clip.start) / fps_seq
        src0 = clip.in_ / fps_seq
        first = int(np.ceil(t0 / step - 1e-6))
        # seek so that decoded frames land on our timeline sample grid
        offset = first * step - t0
        prev = None
        for k, frame in enumerate(_ffmpeg_frames(clip.path, src0 + offset, dur - offset, 1.0 / step)):
            idx = first + k
            if idx >= n_samples:
                break
            out[:, idx] = frame_metrics(frame, prev)
            prev = frame
    return out


def _cache_key(cam: Camera, step: float) -> str:
    h = hashlib.sha1()
    h.update(json.dumps({"v": 2, "step": step, "clips": [
        (c.path, c.start, c.end, c.in_, os.path.getsize(c.path) if os.path.exists(c.path) else 0)
        for c in cam.clips]}).encode())
    return h.hexdigest()[:16]


def analyze_video(src: SourceSequence, step: float = 0.25, cache_dir: str | None = None,
                  workers: int = 3, log=print) -> np.ndarray:
    """Return metrics array of shape (n_cams, len(METRICS), n_samples)."""
    fps = src.rate.fps
    n = int(np.ceil(src.duration / fps / step))

    def run(cam: Camera) -> np.ndarray:
        if not cam.clips:
            return np.full((len(METRICS), n), np.nan, dtype=np.float32)
        path = None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            path = os.path.join(cache_dir, f"cam{cam.index}_{_cache_key(cam, step)}.npy")
            if os.path.exists(path):
                arr = np.load(path)
                if arr.shape[1] == n:
                    log(f"  {cam.name}: cached")
                    return arr
        log(f"  {cam.name}: analyzing {len(cam.clips)} clip(s)...")
        arr = analyze_camera(cam, fps, n, step)
        if path:
            np.save(path, arr)
        return arr

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        results = list(ex.map(run, src.cameras))
    return np.stack(results) if results else np.zeros((0, len(METRICS), n), np.float32)


# --------------------------------------------------------------------------- audio

SR = 11025
HOP = 256


def decode_audio(path: str, start_s: float = 0.0, dur_s: float | None = None) -> np.ndarray:
    cmd = [FFMPEG, "-v", "error", "-nostdin", "-ss", f"{start_s:.3f}", "-i", path]
    if dur_s is not None:
        cmd += ["-t", f"{dur_s:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    res = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(res.stdout, np.float32)


def timeline_audio(src: SourceSequence, audio_path: str | None, audio_offset: float = 0.0) -> np.ndarray:
    """Mono audio on the timeline. Uses audio_path if given, else the fullest source audio track."""
    total = int(src.duration / src.rate.fps * SR)
    buf = np.zeros(total, np.float32)
    if audio_path:
        a = decode_audio(audio_path)
        o = int(audio_offset * SR)
        lo, hi = max(0, o), min(total, o + len(a))
        if hi > lo:
            buf[lo:hi] = a[lo - o:hi - o]
        return buf

    from .premiere_xml import _int, pathurl_to_path
    best, best_cov = None, 0
    audio = src.element.find("media/audio")
    for track in ([] if audio is None else audio.findall("track")):
        items = [ci for ci in track.findall("clipitem") if _int(ci, "start", -1) >= 0]
        cov = sum(_int(ci, "end") - _int(ci, "start") for ci in items)
        if cov > best_cov:
            best, best_cov = items, cov
    fps = src.rate.fps
    for ci in best or []:
        fel = ci.find("file")
        full = src.files.get(fel.get("id", "")) if fel is not None else None
        if full is None:
            continue
        path = pathurl_to_path(full.findtext("pathurl") or "")
        s, e, i = _int(ci, "start"), _int(ci, "end"), _int(ci, "in")
        a = decode_audio(path, i / fps, (e - s) / fps)
        o = int(s / fps * SR)
        hi = min(total, o + len(a))
        buf[o:hi] = a[:hi - o]
    return buf


def onset_envelope(y: np.ndarray) -> np.ndarray:
    """Spectral-flux onset strength at SR/HOP frames per second."""
    n_fft = 1024
    if len(y) < n_fft:
        return np.zeros(1, np.float32)
    n_frames = 1 + (len(y) - n_fft) // HOP
    win = np.hanning(n_fft).astype(np.float32)
    env = np.zeros(n_frames, np.float32)
    prev = None
    chunk = 4096
    for c0 in range(0, n_frames, chunk):
        idx = np.arange(c0, min(n_frames, c0 + chunk))[:, None] * HOP + np.arange(n_fft)[None, :]
        mag = np.log1p(100 * np.abs(np.fft.rfft(y[idx] * win, axis=1)))
        if prev is not None:
            mag_all = np.vstack([prev[None], mag])
        else:
            mag_all = np.vstack([mag[:1], mag])
        flux = np.maximum(0, np.diff(mag_all, axis=0)).sum(axis=1)
        env[c0:c0 + len(flux)] = flux
        prev = mag[-1]
    env -= np.convolve(env, np.ones(16) / 16, mode="same")  # remove slow trend
    env = np.maximum(env, 0)
    sd = env.std()
    return env / sd if sd > 0 else env


def local_period(env: np.ndarray, fr: float, win_s: float = 20.0,
                 bpm_range=(70, 180)) -> np.ndarray:
    """Beat period (in envelope frames) for each envelope frame, estimated per window."""
    w = int(win_s * fr)
    lags = np.arange(int(fr * 60 / bpm_range[1]), int(fr * 60 / bpm_range[0]) + 1)
    prior = np.exp(-0.5 * (np.log2(60 * fr / lags / 120.0) / 0.9) ** 2)
    per = np.empty(len(env), np.float32)
    last = float(fr * 0.5)
    for s in range(0, len(env), w):
        seg = env[max(0, s - w // 2): s + w + w // 2]
        if len(seg) > lags[-1] * 2 and seg.std() > 1e-6:
            seg = seg - seg.mean()
            ac = np.array([np.dot(seg[:-l], seg[l:]) for l in lags])
            if ac.max() > 0:
                last = float(lags[np.argmax(ac * prior)])
        per[s:s + w] = last
    return per


def track_beats(env: np.ndarray, fr: float, tightness: float = 100.0) -> np.ndarray:
    """Ellis-style dynamic-programming beat tracker. Returns beat times in seconds."""
    if len(env) < 4 or env.max() <= 0:
        return np.zeros(0)
    per = local_period(env, fr)
    score = env.astype(np.float64).copy()
    back = -np.ones(len(env), np.int64)
    for t in range(len(env)):
        p = per[t]
        lo, hi = int(t - 2 * p), int(t - p / 2)
        if hi <= 0:
            continue
        lo = max(0, lo)
        prev = np.arange(lo, hi)
        cand = score[prev] - tightness * np.log((t - prev) / p) ** 2
        k = int(np.argmax(cand))
        score[t] = env[t] + cand[k]
        back[t] = prev[k]
    # end on the best-scoring frame within the last period
    tail = int(per[-1])
    t = len(env) - tail + int(np.argmax(score[-tail:]))
    beats = []
    while t >= 0:
        beats.append(t)
        t = back[t]
    beats = np.array(beats[::-1])
    # drop beats in silence (between songs)
    strong = np.convolve(env, np.ones(int(fr)) / int(fr), mode="same")
    beats = beats[strong[beats] > 0.15]
    return beats / fr + 512 / SR  # frame centre


def detect_beats(y: np.ndarray) -> np.ndarray:
    fr = SR / HOP
    return track_beats(onset_envelope(y), fr)
