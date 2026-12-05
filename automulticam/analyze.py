"""Per-camera image metrics and beat detection, using ffmpeg + OpenCV + numpy."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .premiere_xml import Camera, SourceSequence

W, H = 320, 180
FFMPEG = "ffmpeg"  # set by cli (--ffmpeg / auto-detect)
METRICS = ("sharp", "bright", "clip_hi", "clip_lo", "motion", "shake")


def _ffmpeg_frames(path: str, start_s: float, dur_s: float, fps: float):
    cmd = [FFMPEG, "-v", "error", "-nostdin", "-hwaccel", "auto",
           "-skip_loop_filter", "all", "-flags2", "fast", "-ss", f"{start_s:.3f}",
           "-i", path, "-t", f"{dur_s:.3f}", "-an", "-vf", f"fps={fps},scale={W}:{H},format=rgb24",
           "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    err_tail: list[str] = []

    def drain():  # keep reading stderr so ffmpeg never blocks on a full pipe
        for line in proc.stderr:
            err_tail.append(line.decode(errors="replace").rstrip())
            del err_tail[:-5]

    import threading
    t = threading.Thread(target=drain, daemon=True)
    t.start()
    size = W * H * 3
    finished = False
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                finished = True
                break
            yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    finally:
        if not finished:
            proc.kill()  # we stopped reading early on purpose (end of timeline)
        proc.stdout.close()
        proc.wait()
        t.join(timeout=5)
        if finished and proc.returncode not in (0, None) and err_tail:
            # a damaged spot in the file: keep what we got, just warn
            print(f"\n  uwaga: ffmpeg zgłosił błąd w {os.path.basename(path)}: {err_tail[-1][:200]}",
                  file=sys.stderr)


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


def analyze_camera(cam: Camera, fps_seq: float, n_samples: int, step: float,
                   progress=None, model=None, face_factory=None):
    """Return (metrics (len(METRICS), n_samples), clip embeddings (n_v, 512) or None).

    NaN where the camera has no media. progress(seconds) gets media seconds done so far.
    """
    from . import vision
    out = np.full((len(METRICS), n_samples), np.nan, dtype=np.float32)
    every = max(1, int(round(vision.EVERY / step)))
    n_v = (n_samples + every - 1) // every
    emb = np.full((n_v, 512), np.nan, np.float16) if model is not None else None
    batch: list[tuple[int, np.ndarray]] = []
    face = np.full((2, n_samples), np.nan, np.float32) if face_factory is not None else None

    def flush():
        if batch:
            e = model.embed_images([b[1] for b in batch])
            for (vi, _), row in zip(batch, e):
                emb[vi] = row
            batch.clear()

    done = 0.0
    for clip in cam.clips:
        t0 = clip.start / fps_seq
        dur = (clip.end - clip.start) / fps_seq
        src0 = clip.in_ / fps_seq
        first = int(np.ceil(t0 / step - 1e-6))
        # seek so that decoded frames land on our timeline sample grid
        offset = first * step - t0
        prev = None
        tracker = face_factory() if face_factory is not None else None
        for k, rgb in enumerate(_ffmpeg_frames(clip.path, src0 + offset, dur - offset, 1.0 / step)):
            idx = first + k
            if idx >= n_samples:
                break
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            out[:, idx] = frame_metrics(frame, prev)
            prev = frame
            if tracker is not None:
                face[:, idx] = tracker.update(rgb, frame)
            if model is not None and idx % every == 0:
                batch.append((idx // every, rgb.copy()))
                if len(batch) >= 32:
                    flush()
            if progress is not None:
                progress(done + (k + 1) * step)
        done += dur
        if progress is not None:
            progress(done)
    if model is not None:
        flush()
    return out, emb, face


def _drive_of(cam: Camera) -> str:
    """Physical-ish drive key: cameras on the same disk are read one at a time."""
    p = cam.clips[0].path if cam.clips else ""
    drive = os.path.splitdrive(os.path.abspath(p))[0].upper()
    if drive:
        return drive
    try:
        return str(os.stat(p).st_dev)
    except OSError:
        return "?"


def _fmt(sec: float) -> str:
    sec = int(max(0, sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"


class Progress:
    """One status line: overall % and ETA, plus % per camera."""

    def __init__(self, totals: dict[int, float], names: dict[int, str], stream=None):
        import sys
        import threading
        self.totals, self.names = totals, names
        self.done = {k: 0.0 for k in totals}
        self.t0 = time.time()
        self.last = 0.0
        self.lock = threading.Lock()
        self.stream = stream or sys.stdout
        self.tty = getattr(self.stream, "isatty", lambda: False)()

    def update(self, cam: int, seconds: float, force: bool = False) -> None:
        with self.lock:
            self.done[cam] = min(seconds, self.totals[cam])
            now = time.time()
            if not force and now - self.last < (1.0 if self.tty else 30.0):
                return
            self.last = now
            total = sum(self.totals.values()) or 1.0
            done = sum(self.done.values())
            el = now - self.t0
            eta = el * (total - done) / done if done > 0 else 0
            per = " ".join(f"{self.names[k][:10]} {100 * self.done[k] / (self.totals[k] or 1):.0f}%"
                           for k in self.totals)
            line = f"{100 * done / total:5.1f}%  minęło {_fmt(el)}  zostało ~{_fmt(eta)} | {per}"
            if self.tty:
                import shutil
                width = max(20, shutil.get_terminal_size((80, 20)).columns - 1)
                self.stream.write("\r" + line[:width].ljust(width))
            else:
                self.stream.write(line + "\n")
            self.stream.flush()

    def finish(self) -> None:
        if self.totals:
            k = next(iter(self.totals))
            self.update(k, self.done[k], force=True)
        if self.tty:
            self.stream.write("\n")


def _cache_key(cam: Camera, step: float) -> str:
    h = hashlib.sha1()
    h.update(json.dumps({"v": 2, "step": step, "clips": [
        (c.path, c.start, c.end, c.in_, os.path.getsize(c.path) if os.path.exists(c.path) else 0)
        for c in cam.clips]}).encode())
    return h.hexdigest()[:16]


def analyze_video(src: SourceSequence, step: float = 0.25, cache_dir: str | None = None,
                  workers: int = 0, log=print, model=None, face_factory=None):
    """Return (metrics (n_cams, len(METRICS), n_samples), per-camera CLIP embeddings or None).

    workers=0 (auto): cameras on the same drive are read one after another (parallel reads
    make a hard disk seek constantly), different drives run in parallel.
    """
    from . import vision
    fps = src.rate.fps
    n = int(np.ceil(src.duration / fps / step))
    every = max(1, int(round(vision.EVERY / step)))
    n_v = (n + every - 1) // every
    results: dict[int, np.ndarray] = {}
    embs: dict[int, np.ndarray] = {}
    fcs: dict[int, np.ndarray] = {}
    todo: list[tuple[Camera, str | None]] = []

    for cam in src.cameras:
        if not cam.clips:
            results[cam.index] = np.full((len(METRICS), n), np.nan, dtype=np.float32)
            embs[cam.index] = np.full((n_v, 512), np.nan, np.float16)
            fcs[cam.index] = np.full((2, n), np.nan, np.float32)
            continue
        path = None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            path = os.path.join(cache_dir, f"cam{cam.index}_{_cache_key(cam, step)}.npy")
            vpath = path[:-4] + "_clip.npy"
            fpath = path[:-4] + "_face.npy"
            if (os.path.exists(path) and (model is None or os.path.exists(vpath))
                    and (face_factory is None or os.path.exists(fpath))):
                arr = np.load(path)
                if arr.shape[1] == n:
                    log(f"  {cam.name}: z pamięci podręcznej (cache)")
                    results[cam.index] = arr
                    if model is not None:
                        embs[cam.index] = np.load(vpath)
                    if face_factory is not None:
                        fcs[cam.index] = np.load(fpath)
                    continue
        todo.append((cam, path))

    if todo:
        totals = {cam.index: sum((c.end - c.start) / fps for c in cam.clips) for cam, _ in todo}
        prog = Progress(totals, {cam.index: cam.name for cam, _ in todo})
        if workers and workers > 0:
            groups = [todo[i::workers] for i in range(min(workers, len(todo)))]
        else:
            by_drive: dict[str, list] = {}
            for item in todo:
                by_drive.setdefault(_drive_of(item[0]), []).append(item)
            groups = list(by_drive.values())
        log(f"  {len(todo)} kamer(y), {sum(totals.values()) / 60:.0f} min materiału, "
            f"{len(groups)} równolegle")

        def run_group(items):
            for cam, path in items:
                arr, emb, fc = analyze_camera(cam, fps, n, step, model=model, face_factory=face_factory,
                                              progress=lambda sec, i=cam.index: prog.update(i, sec))
                if path:
                    # saved per camera, so an interrupted run keeps finished ones
                    if emb is not None:
                        np.save(path[:-4] + "_clip.npy", emb)
                    if fc is not None:
                        np.save(path[:-4] + "_face.npy", fc)
                    np.save(path, arr)
                results[cam.index] = arr
                if emb is not None:
                    embs[cam.index] = emb
                if fc is not None:
                    fcs[cam.index] = fc

        with ThreadPoolExecutor(max_workers=len(groups)) as ex:
            for f in [ex.submit(run_group, g) for g in groups]:
                f.result()
        prog.finish()

    if not src.cameras:
        return np.zeros((0, len(METRICS), n), np.float32), None, None
    metrics = np.stack([results[c.index] for c in src.cameras])
    return (metrics,
            [embs[c.index] for c in src.cameras] if model is not None else None,
            np.stack([fcs[c.index] for c in src.cameras]) if face_factory is not None else None)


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
