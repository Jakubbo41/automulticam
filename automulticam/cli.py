"""automulticam: auto-cut a synced multicam concert from a Premiere Pro XML export.

    automulticam concert.xml -o concert_auto.xml
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

from . import analyze, edit, notes as notes_mod, premiere_xml


def _parse_remap(items: list[str]) -> list[tuple[str, str]]:
    out = []
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--remap expects OLD=NEW, got {it!r}")
        old, new = it.split("=", 1)
        out.append((old.replace("\\", "/"), new.replace("\\", "/")))
    return out


def _bundled_ffmpeg() -> str | None:
    """ffmpeg shipped inside the venv by the imageio-ffmpeg package."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _find_winget_ffmpeg() -> str | None:
    """winget installs ffmpeg here; PATH only updates in newly opened terminals."""
    import glob
    base = os.environ.get("LOCALAPPDATA")
    if not base:
        return None
    hits = sorted(glob.glob(os.path.join(base, "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg*",
                                         "*", "bin", "ffmpeg.exe")))
    return hits[-1] if hits else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="automulticam", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xml", help="Final Cut Pro XML exported from Premiere (multicam source sequence)")
    ap.add_argument("-o", "--output", help="output XML (default: <input>_auto.xml)")
    ap.add_argument("--sequence", help="name of the multicam source sequence in the XML")
    ap.add_argument("--audio", help="audio file with the concert mix (default: audio from the sequence)")
    ap.add_argument("--audio-offset", type=float, default=0.0, help="timeline position of --audio (s)")
    ap.add_argument("--config", help="JSON settings file (see config.example.json)")
    ap.add_argument("--min-shot", type=float)
    ap.add_argument("--max-shot", type=float)
    ap.add_argument("--step", type=float, default=0.25, help="analysis step in seconds")
    ap.add_argument("--workers", type=int, default=0,
                    help="cameras analysed in parallel (default: one per drive)")
    ap.add_argument("--uwagi", help="text file with notes (default: uwagi.txt or <xml>_uwagi.txt next to the XML)")
    ap.add_argument("--bez-markerow", action="store_true", help="ignore Premiere sequence markers")
    ap.add_argument("--ai", action="store_true",
                    help="local AI model (CLIP) recognises what is in the shot; needs: pip install -e .[ai]")
    ap.add_argument("--bez-spiewu", action="store_true",
                    help="with --ai: skip face/mouth detection (who is singing)")
    ap.add_argument("--no-beats", action="store_true", help="ignore the music, cut on a time grid")
    ap.add_argument("--remap", action="append", metavar="OLD=NEW",
                    help="rewrite media path prefixes, e.g. D:/Footage=E:/Footage")
    ap.add_argument("--layout", choices=["stacked", "flat"], default="stacked",
                    help="stacked: each camera on its own track, unused shots disabled (default); "
                         "flat: chosen shots only, on V1")
    ap.add_argument("--ffmpeg", help="path to ffmpeg.exe if it is not on PATH")
    ap.add_argument("--clear-cache", action="store_true", help="delete the analysis cache first")
    ap.add_argument("--cache", help="cache dir for analysis (default: next to the output)")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # Polish characters on odd Windows code pages
        except Exception:
            pass

    t_start = time.time()
    settings = edit.Settings()
    if args.config:
        with open(args.config, encoding="utf-8") as fh:
            settings = edit.Settings.from_dict(json.load(fh))
    if args.min_shot is not None:
        settings.min_shot = args.min_shot
    if args.max_shot is not None:
        settings.max_shot = args.max_shot
    if settings.min_shot >= settings.max_shot:
        raise SystemExit("min_shot must be smaller than max_shot")

    out = args.output or os.path.splitext(args.xml)[0] + "_auto.xml"
    cache = args.cache or os.path.join(os.path.dirname(os.path.abspath(out)), ".automulticam_cache")
    if args.clear_cache and os.path.isdir(cache):
        shutil.rmtree(cache)
        print(f"Usunięto cache: {cache}")

    ffmpeg = (args.ffmpeg or os.environ.get("AUTOMULTICAM_FFMPEG") or _bundled_ffmpeg()
              or shutil.which("ffmpeg") or _find_winget_ffmpeg())
    if not ffmpeg or not (os.path.isfile(ffmpeg) or shutil.which(ffmpeg)):
        print("Błąd: nie znaleziono programu ffmpeg.\n"
              "W aktywnym venv wpisz: pip install imageio-ffmpeg  (ffmpeg zainstaluje się tylko w venv)\n"
              "Albo podaj ścieżkę ręcznie: automulticam plik.xml --ffmpeg \"C:\\ffmpeg\\bin\\ffmpeg.exe\"",
              file=sys.stderr)
        return 2
    analyze.FFMPEG = ffmpeg

    xml_path = os.path.abspath(args.xml)
    if not os.path.isfile(xml_path):
        print(f"Błąd: nie ma pliku {xml_path}\n"
              f"Jesteś teraz w folderze: {os.getcwd()}\n"
              "Podaj pełną ścieżkę do XML-a w cudzysłowie, np. "
              'automulticam "D:\\Koncerty\\koncert.xml", albo przejdź do jego folderu poleceniem cd.',
              file=sys.stderr)
        return 2
    try:
        src = premiere_xml.load_source_sequence(xml_path, args.sequence, _parse_remap(args.remap))
    except ET.ParseError as e:
        print(f"Błąd: {xml_path} nie jest poprawnym plikiem XML ({e}).\n"
              "Wyeksportuj sekwencję w Premiere przez File > Export > Final Cut Pro XML.", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"Błąd: {e}", file=sys.stderr)
        return 2
    dur_s = src.duration / src.rate.fps
    print(f"Sequence '{src.name}': {len(src.cameras)} video tracks, {dur_s / 60:.1f} min, "
          f"{src.rate.fps:.3f} fps")
    missing = [c.path for cam in src.cameras for c in cam.clips if not os.path.exists(c.path)]
    if missing:
        print("Media not found (use --remap OLD=NEW):", file=sys.stderr)
        for p in sorted(set(missing))[:10]:
            print("  " + p, file=sys.stderr)
        return 2

    model = None
    if args.ai:
        try:
            from . import vision
            print("Ładuję lokalny model AI (CLIP)...")
            model = vision.Clip()
            print(f"  model działa na: {model.device}")
            if model.device == "CPU" and model.gpu_error:
                hint = ("zaktualizuj sterownik NVIDIA (nvidia.com/drivers lub GeForce Experience) "
                        "i uruchom ponownie"
                        if any(c in model.gpu_error for c in ("801", " 35", "insufficient", "driver"))
                        else "sprawdź `nvidia-smi` albo użyj: pip install -e .[ai-dml] (patrz README)")
                print(f"  (karta graficzna nie ruszyła: {model.gpu_error}. Działa dalej na CPU, "
                      f"wolniej. Co zrobić: {hint})")
        except ImportError:
            print("Błąd: brak pakietów AI. W aktywnym venv wpisz:  pip install -e .[ai]\n"
                  "(z kartą NVIDIA:  pip install -e .[ai-gpu]). Wymaga Pythona 3.10–3.14.",
                  file=sys.stderr)
            return 2

    print("Analysing video...")
    face_factory = None
    if args.ai and not args.bez_spiewu:
        from . import faces
        faces.model_path()  # download once, before the worker threads start
        face_factory = lambda: faces.FaceTracker(analyze.W, analyze.H)  # noqa: E731
        print("  wykrywanie śpiewu (twarze + ruch ust): włączone")
    metrics, embs, face = analyze.analyze_video(src, step=args.step, cache_dir=cache,
                                                workers=args.workers, model=model,
                                                face_factory=face_factory)
    n_samples = metrics.shape[2]
    vis_score = labels = None
    sing = None
    if face is not None:
        sing = np.stack([faces.singing_score(face[c], args.step, settings.sing_threshold) for c in range(face.shape[0])])
    if model is not None:
        prompts = settings.vision_prompts or vision.DEFAULT_PROMPTS
        names = list(prompts)
        temb = model.embed_texts(names)
        w = np.array([prompts[k] for k in names], np.float32)
        every = max(1, int(round(vision.EVERY / args.step)))
        per = [vision.scores(e, temb, w) for e in embs]
        vis_score = edit.upsample([p[0] for p in per], n_samples, every)
        labels = (names, [p[1] for p in per], every)

    beats = np.zeros(0)
    if not args.no_beats:
        print("Detecting beats...")
        y = analyze.timeline_audio(src, args.audio, args.audio_offset)
        beats = analyze.detect_beats(y)
        if beats.size > 1:
            print(f"  {beats.size} beats, median {60 / np.median(np.diff(beats)):.0f} BPM")
        else:
            print("  no beats found, cutting on a time grid")

    # ---- user notes: uwagi.txt + Premiere markers
    notes = notes_mod.Notes()
    uw = args.uwagi
    if not uw:
        for cand in (os.path.splitext(xml_path)[0] + "_uwagi.txt",
                     os.path.join(os.path.dirname(xml_path), "uwagi.txt")):
            if os.path.isfile(cand):
                uw = cand
                break
    if uw:
        if not os.path.isfile(uw):
            print(f"Błąd: nie ma pliku z uwagami {uw}", file=sys.stderr)
            return 2
        with open(uw, encoding="utf-8-sig", errors="replace") as fh:
            notes_mod.parse_text(fh.read(), notes)
        print(f"Uwagi z pliku {os.path.basename(uw)}:")
    if not args.bez_markerow:
        before = len(notes.messages)
        notes_mod.parse_markers(src.element, src.rate.fps, dur_s, notes)
        if len(notes.messages) > before and not uw:
            print("Uwagi z markerów:")
    for m in notes.messages:
        print("  " + m)
    bias, rate = notes_mod.build_arrays(notes, len(src.cameras), n_samples, args.step)

    if notes.when_no_singing:
        if sing is None:
            print("  uwaga: reguła „gdy nikt nie śpiewa” działa tylko z --ai (pomijam ją)")
        else:
            s0 = np.nan_to_num(sing)
            for c, b in notes.when_no_singing.items():
                if 0 <= c < s0.shape[0]:
                    others = np.delete(s0, c, axis=0).max(axis=0) if s0.shape[0] > 1 else np.zeros(n_samples)
                    k = max(1, int(round(2.0 / args.step)))  # look at ~2 s, singers take breaths
                    singing_now = np.convolve(others, np.ones(k) / k, mode="same") > 0.3
                    bias[c] += np.where(singing_now, -b, b).astype(np.float32)
    if sing is not None:
        extra = settings.w_singing * np.nan_to_num(sing)
        vis_score = extra if vis_score is None else np.nan_to_num(vis_score) + extra
    q = edit.quality(metrics, settings, vis_score)
    shots = edit.choose_shots(q, args.step, dur_s, beats, settings, bias, rate)
    # share limits ("max 20%"): raise/lower a camera's score until its screen time fits
    if notes.share_max or notes.share_min:
        lam = np.zeros(len(src.cameras))
        for _ in range(12):
            share = np.zeros(len(src.cameras))
            for c, a, b in shots:
                share[c] += (b - a) / dur_s
            changed = False
            for c, mx in notes.share_max.items():
                if 0 <= c < len(lam) and share[c] > mx + 0.02:
                    lam[c] -= 0.5 + 4 * (share[c] - mx)
                    changed = True
            for c, mn in notes.share_min.items():
                if 0 <= c < len(lam) and share[c] < mn - 0.02:
                    lam[c] += 0.5 + 4 * (mn - share[c])
                    changed = True
            if not changed:
                break
            shots = edit.choose_shots(q, args.step, dur_s, beats, settings,
                                      bias + lam[:, None].astype(np.float32), rate)
    frames = edit.to_frames(shots, src.rate.fps)
    n = premiere_xml.write_cut_sequence(src, frames, out, layout=args.layout)

    report = os.path.splitext(out)[0] + "_shots.csv"
    with open(report, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["start_s", "end_s", "duration_s", "track", "camera", "mean_score", "ai_widac", "spiew"])
        for cam, a, b in shots:
            k0, k1 = int(a / args.step), max(int(a / args.step) + 1, int(b / args.step))
            ms = np.nanmean(q[cam, k0:k1]) if np.isfinite(q[cam, k0:k1]).any() else float("nan")
            seen = ""
            if labels:
                names, best, every = labels
                b_idx = best[cam][k0 // every: max(k0 // every + 1, k1 // every)]
                b_idx = b_idx[b_idx >= 0]
                if b_idx.size:
                    seen = vision.label_pl(names[int(np.bincount(b_idx).argmax())])
            sg = ""
            if sing is not None and np.isfinite(sing[cam, k0:k1]).any():
                sg = f"{np.nanmean(sing[cam, k0:k1]):.2f}"
            w.writerow([f"{a:.2f}", f"{b:.2f}", f"{b - a:.2f}", f"V{cam + 1}",
                        src.cameras[cam].name, f"{ms:.2f}", seen, sg])

    durs = np.array([b - a for _, a, b in shots])
    use = {src.cameras[c].name: 0.0 for c in range(len(src.cameras))}
    for c, a, b in shots:
        use[src.cameras[c].name] += b - a
    print(f"{len(shots)} shots (avg {durs.mean():.1f}s, min {durs.min():.1f}s, max {durs.max():.1f}s), "
          f"{n} visible clips ({args.layout} layout)")
    for name, t in use.items():
        print(f"  {name}: {100 * t / dur_s:.0f}%")
    print(f"Wrote {out}\n      {report}\nDone in {time.time() - t_start:.0f}s. "
          "In Premiere: File > Import the XML.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
