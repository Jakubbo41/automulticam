"""Turn per-camera metrics into a shot quality score and choose the cuts."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .analyze import METRICS


@dataclass
class Settings:
    min_shot: float = 2.0          # seconds
    max_shot: float = 8.0          # seconds
    grid: float = 0.5              # fallback cut points where there is no beat (s)
    cut_penalty: float = 0.4       # cost of each cut (score-seconds)
    beat_bonus: float = 0.6        # reward for cutting on a beat
    aba_penalty: float = 0.5       # cost of going straight back to the previous camera (A-B-A)
    w_sharp: float = 1.0
    w_exposure: float = 2.0
    w_shake: float = 1.0
    w_motion: float = 0.5
    w_vision: float = 1.0          # weight of the local AI model (--ai)
    w_singing: float = 1.5         # bonus for a visible face with a moving (singing) mouth
    sing_threshold: float = 0.25   # mouth movement that counts as full singing (lower = more sensitive)
    vision_prompts: dict[str, float] = field(default_factory=dict)  # overrides DEFAULT_PROMPTS
    no_media: float = -50.0        # score per second for a camera without footage
    camera_bias: dict[int, float] = field(default_factory=dict)  # track index -> bonus

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        d = dict(d)
        bias = d.pop("camera_bias", {}) or {}
        s = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        s.camera_bias = {int(str(k).lstrip("Vv")) - 1 if str(k)[:1] in "Vv" else int(k): float(v)
                         for k, v in bias.items()}
        return s


def _robust_z(x: np.ndarray) -> np.ndarray:
    v = x[np.isfinite(x)]
    if v.size < 4:
        return np.zeros_like(x)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826 + 1e-6
    return (x - med) / mad


def _smooth(x: np.ndarray, k: int = 3) -> np.ndarray:
    """Running median that keeps NaNs as NaN."""
    if x.size < k:
        return x
    pad = np.pad(x, (k // 2, k // 2), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, k)
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanmedian(win, axis=1) if np.isnan(win).any() else np.median(win, axis=1)
    out[np.isnan(x)] = np.nan
    return out


def quality(metrics: np.ndarray, s: Settings, vision_score: np.ndarray | None = None) -> np.ndarray:
    """metrics: (n_cams, n_metrics, n_samples) -> score per second (n_cams, n_samples), NaN = no media."""
    m = {name: metrics[:, i, :] for i, name in enumerate(METRICS)}
    n_cams, n = metrics.shape[0], metrics.shape[2]
    q = np.full((n_cams, n), np.nan, np.float32)
    for c in range(n_cams):
        has = np.isfinite(m["sharp"][c])
        if not has.any():
            continue
        lsharp = np.log1p(m["sharp"][c])
        sharp = np.clip(_robust_z(lsharp), -3, 1.5)
        # focus lost: far below this camera's typical sharpness
        ratio = m["sharp"][c] / (np.nanmedian(m["sharp"][c]) + 1e-6)
        sharp -= 6 * np.clip((0.35 - ratio) / 0.35, 0, 1)
        expo = 4 * m["clip_hi"][c] + 1 * m["clip_lo"][c] + 5 * np.maximum(0, 0.12 - m["bright"][c])
        shake = np.clip((np.nan_to_num(m["shake"][c]) - 2.0) / 6.0, 0, 2)
        mot = np.nan_to_num(m["motion"][c])
        interest = np.minimum(mot / 0.03, 1.0)
        whip = np.clip((mot - 0.12) / 0.10, 0, 2)
        qc = (s.camera_bias.get(c, 0.0) + 0.5 * s.w_sharp * sharp - s.w_exposure * expo
              - s.w_shake * shake + s.w_motion * (interest - whip))
        if vision_score is not None:
            qc = qc + s.w_vision * np.nan_to_num(vision_score[c])
        qc[~has] = np.nan
        q[c] = _smooth(qc)
    return q


def upsample(per_frame: list[np.ndarray], n: int, every: int) -> np.ndarray:
    """Per-camera values sampled every `every` steps -> (n_cams, n)."""
    return np.stack([np.repeat(v, every)[:n] if len(v) * every >= n
                     else np.pad(np.repeat(v, every), (0, n - len(v) * every), constant_values=np.nan)
                     for v in per_frame])


def candidate_times(duration: float, beats: np.ndarray, grid: float) -> tuple[np.ndarray, np.ndarray]:
    """Cut candidates: beats plus a fallback grid where beats are absent. Returns (times, is_beat)."""
    beats = np.asarray(beats, float)
    beats = beats[(beats > 0) & (beats < duration)]
    g = np.arange(0, duration, grid)[1:]
    if beats.size:
        near = np.min(np.abs(g[:, None] - beats[None, :]), axis=1) < grid / 2 if g.size else np.zeros(0, bool)
        g = g[~near]
    t = np.concatenate([[0.0], beats, g, [duration]])
    b = np.concatenate([[False], np.ones(beats.size, bool), np.zeros(g.size, bool), [False]])
    order = np.argsort(t, kind="stable")
    t, b = t[order], b[order]
    keep = np.concatenate([[True], np.diff(t) > 1e-3])
    return t[keep], b[keep]


def choose_shots(q: np.ndarray, step: float, duration: float, beats: np.ndarray,
                 s: Settings, bias: np.ndarray | None = None,
                 rate: np.ndarray | None = None) -> list[tuple[int, float, float]]:
    """Dynamic programming over cut candidates. Returns [(camera, start_s, end_s), ...].

    bias: extra score per second (n_cams, n) from user notes.
    rate: per-sample "time speed" (n,) for shot length: 1 normal, >1 shorter shots,
          <1 longer shots, 0 = no cuts there (time does not count towards max_shot).
    """
    C = q.shape[0]
    if C == 0:
        return []
    qq = np.where(np.isfinite(q), q, s.no_media).astype(np.float64)
    if bias is not None:
        qq = qq + bias
    P = np.concatenate([np.zeros((C, 1)), np.cumsum(qq, axis=1)], axis=1) * step
    n = q.shape[1]
    if rate is None:
        rate = np.ones(n, np.float32)
    F = np.concatenate([[0.0], np.cumsum(rate.astype(np.float64) * step)])

    def eff(t):  # effective (rate-weighted) time
        return np.interp(np.asarray(t) / step, np.arange(n + 1), F)

    def seg(t0: np.ndarray, t1: float) -> np.ndarray:  # (J,) -> (J, C)
        k0 = np.clip(np.round(t0 / step).astype(int), 0, P.shape[1] - 1)
        k1 = int(np.clip(round(t1 / step), 0, P.shape[1] - 1))
        return (P[:, k1][None, :] - P[:, k0].T)

    T, is_beat = candidate_times(duration, beats, s.grid)
    # no cuts strictly inside "bez cięć" ranges
    k = np.clip((T / step).astype(int), 0, n - 1)
    km = np.clip(k - 1, 0, n - 1)
    inside = (rate[k] == 0) & (rate[km] == 0)
    inside[0] = inside[-1] = False
    T, is_beat = T[~inside], is_beat[~inside]
    FT = eff(T)
    N = len(T)
    NEG = -1e18
    A = C + 1  # previous-camera index C means "none" (start of edit)
    best = np.full((N, A, C), NEG)
    back_j = np.zeros((N, A, C), np.int32)
    back_a = np.zeros((N, A, C), np.int16)
    same = np.eye(C, dtype=bool)                       # [b, c]
    aba = np.zeros((A, C), bool)
    aba[:C] = np.eye(C, dtype=bool)                     # [a, c]

    for i in range(1, N):
        ti = T[i]
        last = i == N - 1
        lo = int(np.searchsorted(FT, FT[i] - s.max_shot - 1e-9, side="left"))
        js = np.arange(min(lo, i), i)
        dur = FT[i] - FT[js]
        ok = dur >= s.min_shot - 1e-9
        if last:
            ok |= True  # the final shot may be shorter
        js = js[ok]
        if js.size == 0:
            continue
        sc = seg(T[js], ti)                              # (J, C)
        # starting segments (from t=0)
        start_mask = js == 0
        if start_mask.any():
            v = sc[start_mask][0]
            best[i, C, :] = np.maximum(best[i, C, :], v)
            better = best[i, C, :] == v
            back_j[i, C, better] = 0
            back_a[i, C, better] = C
        js_mid = js[~start_mask]
        if js_mid.size == 0:
            continue
        scm = sc[~start_mask]
        bonus = np.where(is_beat[js_mid], s.beat_bonus, 0.0) - s.cut_penalty
        prev = best[js_mid]                              # (J, A, B)
        # cand[j, a, b, c] = prev[j,a,b] + seg[j,c] + bonus[j] - aba[a,c]
        cand = (prev[:, :, :, None] + scm[:, None, None, :] + bonus[:, None, None, None]
                - s.aba_penalty * aba[None, :, None, :])
        cand[:, :, same] = NEG                           # no cut to the same camera
        flat = cand.transpose(2, 3, 0, 1).reshape(C, C, -1)  # (b, c, J*A)
        arg = flat.argmax(axis=2)
        val = np.take_along_axis(flat, arg[..., None], axis=2)[..., 0]
        jj, aa = np.divmod(arg, A)
        # new state: prev cam = b, current = c
        upd = val > best[i, :C, :]
        best[i, :C, :] = np.where(upd, val, best[i, :C, :])
        back_j[i, :C, :] = np.where(upd, js_mid[jj], back_j[i, :C, :])
        back_a[i, :C, :] = np.where(upd, aa, back_a[i, :C, :])

    i = N - 1
    a, c = np.unravel_index(int(np.argmax(best[i])), best[i].shape)
    if best[i, a, c] <= NEG / 2:
        raise RuntimeError("No valid edit found (check min/max shot settings)")
    shots = []
    while i > 0:
        j = int(back_j[i, a, c])
        shots.append((int(c), float(T[j]), float(T[i])))
        na = int(back_a[i, a, c])
        i, a, c = j, na, int(a)
        if a == C and i == 0:
            break
    return shots[::-1]


def to_frames(shots: list[tuple[int, float, float]], fps: float) -> list[tuple[int, int, int]]:
    out = []
    for cam, a, b in shots:
        fa, fb = int(round(a * fps)), int(round(b * fps))
        if out and out[-1][2] != fa:
            fa = out[-1][2]
        if fb > fa:
            out.append((cam, fa, fb))
    return out
