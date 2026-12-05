"""User notes ("uwagi") that steer the edit.

Two sources, same little language (Polish, case and accents don't matter):

uwagi.txt next to the XML, one rule per line:
    V1 = plan ogólny, max 20%
    V2 = wokalista, ulubiona
    V4 = słaba, tylko gdy nie ma innej
    12:30-13:10 V3            (only camera 3 in this range)
    20:00-21:15 bez V5
    35:10-36:00 bez cięć
    40:00-44:30 szybko        (or: wolno)
    # comment

Premiere sequence markers (exported in the XML): the marker name/comment holds the
command, the marker duration is the range. A marker without duration lasts until the
next marker (at most 30 s).
"""
from __future__ import annotations

import re
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

FORCE = 1000.0      # score per second that makes a camera practically forced / forbidden
FAST, SLOW = 1.6, 0.6


def _norm(text: str) -> str:
    t = unicodedata.normalize("NFKD", text.replace("ł", "l").replace("Ł", "L"))
    return "".join(ch for ch in t if not unicodedata.combining(ch)).lower().strip()


@dataclass
class RangeRule:
    t0: float
    t1: float
    only: list[int] = field(default_factory=list)
    exclude: list[int] = field(default_factory=list)
    bias: dict[int, float] = field(default_factory=dict)
    rate: float | None = None   # 0 = no cuts, >1 faster, <1 slower
    source: str = ""


@dataclass
class Notes:
    bias: dict[int, float] = field(default_factory=dict)
    share_max: dict[int, float] = field(default_factory=dict)
    share_min: dict[int, float] = field(default_factory=dict)
    rate: float = 1.0
    when_no_singing: dict[int, float] = field(default_factory=dict)  # needs --ai (singing detection)
    ranges: list[RangeRule] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)

    def empty(self) -> bool:
        return not (self.bias or self.share_max or self.share_min or self.ranges or self.rate != 1.0
                    or self.when_no_singing)


_CAM = r"v\s*(\d+)"
_TIME = r"(\d+(?::\d{1,2}){1,2}(?:[.,]\d+)?)"


def parse_time(s: str) -> float:
    parts = s.replace(",", ".").split(":")
    v = 0.0
    for p in parts:
        v = v * 60 + float(p)
    return v


def _parse_command(t: str, rule: RangeRule) -> bool:
    """Fill a range rule from command text. Returns True if anything was understood."""
    ok = False
    if re.search(r"bez\s+ciec|nie\s+tnij|bez\s+przelacz", t):
        rule.rate, ok = 0.0, True
    elif re.search(r"szybk|szybciej|dynamicz", t):
        rule.rate, ok = FAST, True
    elif re.search(r"woln|spokoj", t):
        rule.rate, ok = SLOW, True
    for m in re.finditer(r"bez\s+" + _CAM, t):
        rule.exclude.append(int(m.group(1)) - 1)
        ok = True
    t2 = re.sub(r"bez\s+" + _CAM, " ", t)
    for m in re.finditer(_CAM + r"\s*(\+\+|\+|--|-)", t2):
        rule.bias[int(m.group(1)) - 1] = {"++": 2.0, "+": 1.0, "-": -1.0, "--": -2.0}[m.group(2)]
        ok = True
    t3 = re.sub(_CAM + r"\s*(\+\+|\+|--|-)", " ", t2)
    for m in re.finditer(r"(?:tylko\s+)?" + _CAM, t3):
        rule.only.append(int(m.group(1)) - 1)
        ok = True
    return ok


def _parse_camera_line(cam: int, desc: str, notes: Notes, raw: str) -> None:
    understood = []
    b = 0.0
    if not desc.strip():
        return  # "V1:" with nothing after it
    if re.search(r"(gdy|kiedy|jak)\s+nie\s+(ma|slychac|spiewa)\w*\s*(wokal|spiew)|bez\s+(wokal|spiew)"
                 r"|(gdy|kiedy)\s+nikt\s+nie\s+spiewa", desc):
        notes.when_no_singing[cam] = 1.0
        understood.append("gdy nikt nie śpiewa (wymaga --ai)")
    if re.search(r"ulubion|najlepsz|glown|wiecej|czesciej", desc):
        b += 0.7
        understood.append("ulubiona")
    if re.search(r"tylko gdy nie ma innej|awaryjn|ostatecznosc", desc):
        b -= 3.0
        understood.append("awaryjna")
    elif re.search(r"slab|unikaj|mniej|gorsz|rzadz", desc):
        b -= 0.7
        understood.append("rzadziej")
    m = re.search(r"(?:^|\s)(\+\+|\+|--|-)(?:\s|$|,)", " " + desc + " ")
    if m:
        b += {"++": 1.4, "+": 0.7, "-": -0.7, "--": -1.4}[m.group(1)]
        understood.append(m.group(1))
    m = re.search(r"max\w*\s*(\d+)\s*%", desc)
    if m:
        notes.share_max[cam] = int(m.group(1)) / 100
        understood.append(f"max {m.group(1)}%")
    m = re.search(r"min\w*\s*(\d+)\s*%", desc)
    if m:
        notes.share_min[cam] = int(m.group(1)) / 100
        understood.append(f"min {m.group(1)}%")
    if b:
        notes.bias[cam] = notes.bias.get(cam, 0.0) + b
    if understood:
        notes.messages.append(f"V{cam + 1}: {', '.join(understood)}")
    else:
        notes.messages.append(f"V{cam + 1}: tylko opis, bez polecenia ({raw.strip()[:50]})")


def parse_text(text: str, notes: Notes | None = None) -> Notes:
    notes = notes or Notes()
    for raw in text.splitlines():
        line = _norm(raw.split("#", 1)[0])
        if not line:
            continue
        m = re.match(_TIME + r"\s*[-–—]\s*" + _TIME + r"\s*:?\s*(.*)$", line)
        if m:
            rule = RangeRule(parse_time(m.group(1)), parse_time(m.group(2)), source=raw.strip())
            if rule.t1 > rule.t0 and _parse_command(m.group(3), rule):
                notes.ranges.append(rule)
                notes.messages.append(f"{m.group(1)}-{m.group(2)}: {m.group(3).strip()}")
            else:
                notes.messages.append(f"NIE ROZUMIEM: {raw.strip()}")
            continue
        m = re.match(_CAM + r"\s*(?:[=:]\s*|\s+)(.*)$", line) or re.match(_CAM + r"\s*(\+\+|\+|--|-)\s*$", line)
        if m:
            _parse_camera_line(int(m.group(1)) - 1, m.group(2), notes, raw)
            continue
        if re.fullmatch(r"(caly koncert\s*:?\s*)?(szybk\w*|dynamiczn\w*)", line):
            notes.rate = FAST
            notes.messages.append("cały koncert: szybciej")
            continue
        if re.fullmatch(r"(caly koncert\s*:?\s*)?(woln\w*|spokojn\w*)", line):
            notes.rate = SLOW
            notes.messages.append("cały koncert: wolniej")
            continue
        notes.messages.append(f"NIE ROZUMIEM: {raw.strip()}")
    return notes


def parse_markers(seq: ET.Element, fps: float, duration_s: float, notes: Notes | None = None) -> Notes:
    """Sequence markers (direct children of <sequence>) with commands in name/comment."""
    notes = notes or Notes()
    marks = []
    for mk in seq.findall("marker"):
        text = " ".join(x for x in (mk.findtext("name"), mk.findtext("comment")) if x)
        try:
            a = int(mk.findtext("in") or -1)
            b = int(mk.findtext("out") or -1)
        except ValueError:
            continue
        if a < 0 or not text.strip():
            continue
        marks.append((a / fps, b / fps if b > a else None, text))
    marks.sort()
    for i, (t0, t1, text) in enumerate(marks):
        if t1 is None:
            nxt = marks[i + 1][0] if i + 1 < len(marks) else duration_s
            t1 = min(nxt, t0 + 30.0, duration_s)
        rule = RangeRule(t0, t1, source=f"marker: {text}")
        if _parse_command(_norm(text), rule):
            notes.ranges.append(rule)
            notes.messages.append(f"marker {_fmt(t0)}-{_fmt(t1)}: {text.strip()}")
    return notes


def _fmt(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


def build_arrays(notes: Notes, n_cams: int, n: int, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (bias per second (n_cams, n), time-rate (n,)) on the analysis sample grid."""
    bias = np.zeros((n_cams, n), np.float32)
    rate = np.full(n, notes.rate, np.float32)
    for c, b in notes.bias.items():
        if 0 <= c < n_cams:
            bias[c] += b
    for r in notes.ranges:
        k0, k1 = max(0, int(r.t0 / step)), min(n, int(np.ceil(r.t1 / step)))
        if k1 <= k0:
            continue
        if r.only:
            mask = np.ones(n_cams, bool)
            for c in r.only:
                if 0 <= c < n_cams:
                    mask[c] = False
            bias[mask, k0:k1] -= FORCE
        for c in r.exclude:
            if 0 <= c < n_cams:
                bias[c, k0:k1] -= FORCE
        for c, b in r.bias.items():
            if 0 <= c < n_cams:
                bias[c, k0:k1] += b
        if r.rate is not None:
            rate[k0:k1] = r.rate
        elif len(r.only) == 1:
            rate[k0:k1] = 0.0  # one camera only: hold it, however long the range is
    return bias, rate
