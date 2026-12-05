"""Optional local vision model (CLIP ViT-B/32, ONNX) that says what is in the shot.

Runs fully offline after a one-time model download into <plugin folder>/models.
Uses the NVIDIA GPU when onnxruntime-gpu is installed, otherwise the CPU.

Only image embeddings are stored in the analysis cache, so the prompts and their
weights can be changed later without analysing the video again.
"""
from __future__ import annotations

import os
import sys
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODEL_REPO = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/"
FILES = {
    "vision_model.onnx": "onnx/vision_model.onnx",
    "text_model.onnx": "onnx/text_model.onnx",
    "tokenizer.json": "tokenizer.json",
}
MODEL_DIR = Path(os.environ.get("AUTOMULTICAM_MODELS", Path(__file__).resolve().parent.parent / "models")) / "clip-vit-b32"
EVERY = 1.0  # seconds between frames sent to the model

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

# What makes a concert shot good or bad. Weight > 0 = want, < 0 = avoid.
DEFAULT_PROMPTS: dict[str, float] = {
    "a close-up photo of a singer singing into a microphone": 1.0,
    "a photo of a guitarist playing an electric guitar on stage": 0.8,
    "a photo of a bass player playing a bass guitar on stage": 0.8,
    "a photo of a drummer playing drums": 0.6,
    "a photo of a musician playing a keyboard": 0.5,
    "a wide shot of a band performing on a concert stage": 0.5,
    "a photo of a band on stage seen from behind, facing the crowd": 0.6,
    "a wide shot of a stage seen over the heads of the audience": 0.4,
    "a photo of the audience at a concert": 0.2,
    "a dark blurry photo where nothing is visible": -1.5,
    "a photo of an empty stage with no musicians": -0.8,
    "a photo of a ceiling, a floor or a wall": -1.5,
    "a photo where a head or a back fills the whole frame and blocks the view": -1.0,
}

# Short Polish labels for the shot report.
LABELS_PL = {
    "singer": "wokal", "guitarist": "gitara", "bass player": "bas", "drummer": "perkusja",
    "keyboard": "klawisze", "seen from behind": "zza zespołu", "over the heads": "zza publiczności",
    "wide shot of a band": "plan ogólny", "audience at": "publiczność", "dark blurry": "ciemno/nieostro",
    "empty stage": "pusta scena", "ceiling": "sufit/podłoga", "blocks the view": "zasłonięte",
}


def label_pl(prompt: str) -> str:
    for k, v in LABELS_PL.items():
        if k in prompt:
            return v
    return prompt[:30]


def _download(log=print) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, remote in FILES.items():
        dst = MODEL_DIR / name
        if dst.exists() and dst.stat().st_size > 0:
            continue
        url = MODEL_REPO + remote
        log(f"  pobieram model: {name} (jednorazowo)...")
        tmp = dst.with_suffix(dst.suffix + ".part")
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as fh:
            total = int(r.headers.get("Content-Length") or 0)
            got = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                got += len(chunk)
                if total and sys.stdout.isatty():
                    sys.stdout.write(f"\r    {got >> 20} / {total >> 20} MB")
                    sys.stdout.flush()
        if sys.stdout.isatty():
            sys.stdout.write("\n")
        tmp.replace(dst)


class Clip:
    """Thread-safe wrapper around the ONNX image and text encoders."""

    def __init__(self, log=print, model_dir: Path | None = None):
        import onnxruntime as ort
        global MODEL_DIR
        if model_dir is not None:
            MODEL_DIR = Path(model_dir)
        else:
            _download(log)
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()  # CUDA/cuDNN DLLs installed by pip inside the venv
            except Exception:
                pass
        so = ort.SessionOptions()
        so.log_severity_level = 3
        try:
            ort.set_default_logger_severity(3)
        except Exception:
            pass
        avail = ort.get_available_providers()
        self.gpu_error = ""
        self.vision = None
        for p in ("CUDAExecutionProvider", "DmlExecutionProvider"):
            if p not in avail:
                continue
            sess, err = self._try_session(ort, MODEL_DIR / "vision_model.onnx", so, [p, "CPUExecutionProvider"])
            if sess is not None and sess.get_providers()[0] == p:
                self.vision, providers = sess, [p, "CPUExecutionProvider"]
                break
            self.gpu_error = self.gpu_error or err or f"{p} niedostępny"
        if self.vision is None:
            providers = ["CPUExecutionProvider"]
            self.vision = ort.InferenceSession(str(MODEL_DIR / "vision_model.onnx"), so, providers=providers)
        self.text = ort.InferenceSession(str(MODEL_DIR / "text_model.onnx"), so, providers=providers)
        used = self.vision.get_providers()[0]
        self.device = {"CUDAExecutionProvider": "GPU (CUDA)", "DmlExecutionProvider": "GPU (DirectML)"}.get(used, "CPU")
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self.lock = threading.Lock()
        self._v_in = self.vision.get_inputs()[0].name
        self._v_out = self._pick_output(self.vision, "image_embeds")
        self._t_out = self._pick_output(self.text, "text_embeds")

    @staticmethod
    def _try_session(ort, path, so, providers):
        """Create a session without onnxruntime's multi-line 'EP Error' spam."""
        import contextlib
        import io
        import re
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                sess = ort.InferenceSession(str(path), so, providers=providers)
        except Exception as e:  # noqa: BLE001
            buf.write(str(e))
            sess = None
        text = buf.getvalue()
        m = re.search(r"CUDA failure \d+[^;\n]*|CUDNN[^;\n]*|Error loading[^\n]*|LoadLibrary[^\n]*", text)
        return sess, (m.group(0).strip() if m else text.strip().splitlines()[-1][:120] if text.strip() else "")

    @staticmethod
    def _pick_output(sess, preferred: str) -> str:
        names = [o.name for o in sess.get_outputs()]
        return preferred if preferred in names else names[0]

    @staticmethod
    def preprocess(rgb: np.ndarray) -> np.ndarray:
        """HxWx3 uint8 RGB -> 3x224x224 float32 (resize short side, centre crop, normalise)."""
        h, w = rgb.shape[:2]
        s = 224 / min(h, w)
        img = cv2.resize(rgb, (max(224, round(w * s)), max(224, round(h * s))), interpolation=cv2.INTER_CUBIC)
        h, w = img.shape[:2]
        y, x = (h - 224) // 2, (w - 224) // 2
        img = img[y:y + 224, x:x + 224].astype(np.float32) / 255.0
        return ((img - MEAN) / STD).transpose(2, 0, 1)

    def embed_images(self, rgbs: list[np.ndarray]) -> np.ndarray:
        if not rgbs:
            return np.zeros((0, 512), np.float16)
        batch = np.stack([self.preprocess(r) for r in rgbs])
        with self.lock:
            out = self.vision.run([self._v_out], {self._v_in: batch})[0]
        out = out.reshape(len(rgbs), -1)
        out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-8
        return out.astype(np.float16)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        outs = []
        names = {i.name for i in self.text.get_inputs()}
        for t in texts:
            ids = np.array([self.tok.encode(t).ids], np.int64)
            feed = {"input_ids": ids}
            if "attention_mask" in names:
                feed["attention_mask"] = np.ones_like(ids)
            with self.lock:
                e = self.text.run([self._t_out], feed)[0].reshape(-1)
            outs.append(e / (np.linalg.norm(e) + 1e-8))
        return np.stack(outs).astype(np.float32)


def scores(emb: np.ndarray, text_emb: np.ndarray, weights: np.ndarray,
           temperature: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    """emb: (n, 512) with NaN rows for no media. Returns (score per frame, best prompt index)."""
    e = np.nan_to_num(emb.astype(np.float32))
    logits = temperature * e @ text_emb.T
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    s = p @ weights
    best = p.argmax(axis=1)
    missing = ~np.isfinite(emb[:, 0].astype(np.float32))
    s[missing] = np.nan
    best[missing] = -1
    return s, best
