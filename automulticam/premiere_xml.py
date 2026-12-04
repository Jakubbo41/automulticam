"""Read and write Final Cut Pro 7 XML (xmeml), the format Premiere Pro exports
via File > Export > Final Cut Pro XML and imports via File > Import.

Only the subset needed for multicam auto-editing is handled.
"""
from __future__ import annotations

import copy
import os
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from urllib.parse import unquote, urlparse


@dataclass
class Rate:
    timebase: int
    ntsc: bool

    @property
    def fps(self) -> float:
        return self.timebase * 1000 / 1001 if self.ntsc else float(self.timebase)


@dataclass
class Clip:
    """One clip on a camera track, in sequence frames."""
    start: int          # timeline start (frames)
    end: int            # timeline end (frames, exclusive)
    in_: int            # source in point (frames)
    file_id: str
    path: str           # local filesystem path to the media
    name: str


@dataclass
class Camera:
    index: int          # 0-based video track index
    name: str
    clips: list[Clip] = field(default_factory=list)


@dataclass
class SourceSequence:
    name: str
    rate: Rate
    duration: int       # frames
    cameras: list[Camera]
    element: ET.Element  # the <sequence> element
    files: dict[str, ET.Element]  # file id -> full <file> definition


def pathurl_to_path(url: str) -> str:
    """Convert an xmeml pathurl (file://localhost/C%3a/...) to a local path."""
    if not url:
        return ""
    if not url.startswith("file:"):
        return unquote(url)
    p = unquote(urlparse(url).path)
    # Windows drive letter: /C:/foo -> C:/foo
    if re.match(r"^/[A-Za-z]:", p):
        p = p[1:]
    return p


def path_to_pathurl(path: str) -> str:
    from urllib.parse import quote
    p = path.replace("\\", "/")
    if re.match(r"^[A-Za-z]:", p):
        p = "/" + p
    return "file://localhost" + quote(p, safe="/")


def _int(el: ET.Element | None, tag: str, default: int = 0) -> int:
    if el is None:
        return default
    t = el.findtext(tag)
    try:
        return int(float(t)) if t is not None else default
    except ValueError:
        return default


def _rate(el: ET.Element | None) -> Rate:
    if el is None:
        return Rate(25, False)
    tb = _int(el, "timebase", 25)
    ntsc = (el.findtext("ntsc") or "FALSE").strip().upper() == "TRUE"
    return Rate(tb, ntsc)


def _collect_files(root: ET.Element) -> dict[str, ET.Element]:
    files: dict[str, ET.Element] = {}
    for f in root.iter("file"):
        fid = f.get("id")
        if fid and len(f) > 0 and fid not in files:
            files[fid] = f
    return files


def _video_tracks(seq: ET.Element) -> list[ET.Element]:
    video = seq.find("media/video")
    return [] if video is None else video.findall("track")


def _remap_path(path: str, remap: list[tuple[str, str]]) -> str:
    for old, new in remap:
        if path.lower().startswith(old.lower()):
            return new + path[len(old):]
    return path


def load_source_sequence(xml_path: str, sequence_name: str | None = None,
                         path_remap: list[tuple[str, str]] | None = None) -> SourceSequence:
    """Find the multicam source sequence (one camera per video track).

    If sequence_name is not given, the sequence with the most non-empty video
    tracks is used (this is the multicam source sequence in a typical export).
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    files = _collect_files(root)
    seqs = list(root.iter("sequence"))
    if not seqs:
        raise ValueError("No <sequence> found in XML")

    def nonempty_tracks(s: ET.Element) -> int:
        return sum(1 for t in _video_tracks(s) if t.find("clipitem") is not None)

    if sequence_name:
        cand = [s for s in seqs if (s.findtext("name") or "") == sequence_name]
        if not cand:
            names = sorted({s.findtext("name") or "?" for s in seqs})
            raise ValueError(f"Sequence {sequence_name!r} not found. Available: {names}")
        seq = cand[0]
    else:
        seq = max(seqs, key=nonempty_tracks)
    if nonempty_tracks(seq) < 2:
        raise ValueError(
            "Found fewer than 2 camera tracks. Premiere skips multicam clips in FCP XML export, "
            "so export the multicam SOURCE sequence (one camera per track), not the edit sequence. "
            "See README: 'Który plik eksportować'.")

    rate = _rate(seq.find("rate"))
    cameras: list[Camera] = []
    for ti, track in enumerate(_video_tracks(seq)):
        cam = Camera(index=ti, name=f"V{ti + 1}")
        for ci in track.findall("clipitem"):
            if (ci.findtext("enabled") or "TRUE").upper() == "FALSE":
                continue
            start, end = _int(ci, "start", -1), _int(ci, "end", -1)
            if start < 0 or end <= start:
                continue  # transitions etc. are not supported in the MVP
            fel = ci.find("file")
            fid = fel.get("id", "") if fel is not None else ""
            full = files.get(fid)
            if full is None:
                continue  # nested sequences / generators are skipped
            path = _remap_path(pathurl_to_path(full.findtext("pathurl") or ""), path_remap or [])
            cam.clips.append(Clip(start=start, end=end, in_=_int(ci, "in", 0),
                                  file_id=fid, path=path,
                                  name=ci.findtext("name") or os.path.basename(path)))
        if cam.clips:
            cam.name = cam.clips[0].name
        cam.clips.sort(key=lambda c: c.start)
        cameras.append(cam)

    duration = _int(seq, "duration", 0)
    if duration <= 0:
        duration = max((c.end for cam in cameras for c in cam.clips), default=0)
    return SourceSequence(name=seq.findtext("name") or "Sequence", rate=rate,
                          duration=duration, cameras=cameras, element=seq, files=files)


# --------------------------------------------------------------------------- writing

def _sub(parent: ET.Element, tag: str, text: str | int | None = None) -> ET.Element:
    el = ET.SubElement(parent, tag)
    if text is not None:
        el.text = str(text)
    return el


def _rate_el(parent: ET.Element, rate: Rate) -> None:
    r = _sub(parent, "rate")
    _sub(r, "timebase", rate.timebase)
    _sub(r, "ntsc", "TRUE" if rate.ntsc else "FALSE")


def write_cut_sequence(src: SourceSequence, edits: list[tuple[int, int, int]], out_path: str,
                       name: str | None = None, layout: str = "stacked") -> int:
    """Write a new sequence with the given cuts and the source audio tracks.

    edits: list of (camera_index, start_frame, end_frame) on the timeline.
    layout "flat": only the chosen shots, all on V1.
    layout "stacked": every camera stays on its own track, cut at the same points; the chosen
    shot is enabled and the others are disabled, so a shot can be swapped by toggling
    Enable (Shift+E) on two clips.
    Returns the number of enabled (visible) clipitems.
    """
    root = ET.Element("xmeml", version="4")
    seq = _sub(root, "sequence")
    seq.set("id", "sequence-auto-1")
    _sub(seq, "name", name or f"{src.name} AUTO")
    _sub(seq, "duration", src.duration)
    _rate_el(seq, src.rate)
    media = _sub(seq, "media")
    video = _sub(media, "video")
    fmt = src.element.find("media/video/format")
    if fmt is not None:
        video.append(copy.deepcopy(fmt))
    if layout not in ("flat", "stacked"):
        raise ValueError(f"unknown layout {layout!r}")

    n = 0
    uid = 0

    def emit(track_el: ET.Element, clip: Clip, a: int, b: int, enabled: bool) -> None:
        nonlocal uid
        uid += 1
        ci = _sub(track_el, "clipitem")
        ci.set("id", f"clipitem-auto-{uid}")
        _sub(ci, "name", clip.name)
        _sub(ci, "enabled", "TRUE" if enabled else "FALSE")
        _sub(ci, "duration", src.files[clip.file_id].findtext("duration") or (b - a))
        _rate_el(ci, src.rate)
        _sub(ci, "start", a)
        _sub(ci, "end", b)
        src_in = clip.in_ + (a - clip.start)
        _sub(ci, "in", src_in)
        _sub(ci, "out", src_in + (b - a))
        f = _sub(ci, "file")
        f.set("id", clip.file_id)

    def pieces(cam: Camera, s: int, e: int):
        for clip in cam.clips:
            a, b = max(s, clip.start), min(e, clip.end)
            if b > a:
                yield clip, a, b

    cams = {c.index: c for c in src.cameras}
    if layout == "flat":
        track = _sub(video, "track")
        for cam_idx, s, e in edits:
            for clip, a, b in pieces(cams[cam_idx], s, e):
                emit(track, clip, a, b, True)
                n += 1
    else:
        for cam in src.cameras:
            track = _sub(video, "track")
            for cam_idx, s, e in edits:
                for clip, a, b in pieces(cam, s, e):
                    on = cam_idx == cam.index
                    emit(track, clip, a, b, on)
                    n += on

    # Audio: copy the source sequence audio as-is (the concert mix).
    audio_src = src.element.find("media/audio")
    if audio_src is not None:
        audio = copy.deepcopy(audio_src)
        for parent in audio.iter():
            for link in parent.findall("link"):
                parent.remove(link)
        for i, ci in enumerate(audio.iter("clipitem"), 1):
            ci.set("id", f"clipitem-auto-a{i}")
        media.append(audio)

    _expand_file_refs(root, src.files)
    ET.indent(root)
    with open(out_path, "wb") as fh:
        fh.write(b'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n')
        fh.write(ET.tostring(root, encoding="utf-8"))
    return n


def _expand_file_refs(root: ET.Element, files: dict[str, ET.Element]) -> None:
    """First <file> with a given id must carry the full definition, later ones are refs."""
    seen: set[str] = set()
    for parent in list(root.iter()):
        for i, f in enumerate(list(parent)):
            if f.tag != "file":
                continue
            fid = f.get("id")
            if not fid:
                continue
            if fid in seen:
                if len(f) > 0:
                    parent[i] = ET.Element("file", id=fid)
            else:
                seen.add(fid)
                if len(f) == 0 and fid in files:
                    parent[i] = copy.deepcopy(files[fid])
