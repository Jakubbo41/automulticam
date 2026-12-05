import csv
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from automulticam import cli, edit, premiere_xml

from .make_fixture import make


def test_windows_pathurl():
    assert premiere_xml.pathurl_to_path("file://localhost/C%3a/Koncert/cam%201.mp4") == "C:/Koncert/cam 1.mp4"
    assert premiere_xml.path_to_pathurl("C:\\Koncert\\cam 1.mp4") == "file://localhost/C%3A/Koncert/cam%201.mp4"


def test_shot_lengths_and_gaps():
    rng = np.random.default_rng(1)
    step, dur = 0.25, 600.0
    q = rng.normal(0, 1, (5, int(dur / step))).astype(np.float32)
    q[2, :400] = np.nan  # camera 3 has no footage for the first 100 s
    st = edit.Settings()
    shots = edit.choose_shots(q, step, dur, np.arange(0.2, dur, 0.47), st)
    assert shots[0][1] == 0 and shots[-1][2] == dur
    for (c1, _, b1), (c2, a2, _) in zip(shots, shots[1:]):
        assert b1 == a2 and c1 != c2
    for c, a, b in shots[:-1]:
        assert st.min_shot - 1e-6 <= b - a <= st.max_shot + 1e-6
    assert not any(c == 2 and a < 100 for c, a, b in shots)


@pytest.fixture(scope="module")
def fixture_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("fx")
    make(str(d))
    return d


def test_end_to_end(fixture_dir):
    out = os.path.join(fixture_dir, "out.xml")
    assert cli.main([os.path.join(fixture_dir, "koncert.xml"), "-o", out, "--layout", "flat"]) == 0
    rows = list(csv.DictReader(open(os.path.join(fixture_dir, "out_shots.csv"))))
    for r in rows:
        s, e, cam = float(r["start_s"]), float(r["end_s"]), r["track"]
        assert not (cam == "V3" and s < 10 - 0.04), "cam3 has no footage before 10 s"
        assert not (cam == "V2" and s < 34 and e > 21), "cam2 is out of focus 20-35 s"
        assert not (cam == "V3" and s < 49 and e > 41), "cam3 is overexposed 40-50 s"
    # cuts land on the 120 BPM click (every 0.5 s) within one frame
    cuts = [float(r["start_s"]) for r in rows[1:]]
    assert all(min(c % 0.5, 0.5 - c % 0.5) < 0.04 for c in cuts)

    root = ET.parse(out).getroot()
    items = root.findall("sequence/media/video/track/clipitem")
    assert len(items) == len(rows)
    ends = [(int(i.findtext("start")), int(i.findtext("end"))) for i in items]
    assert ends[0][0] == 0 and ends[-1][1] == 1500
    assert all(a[1] == b[0] for a, b in zip(ends, ends[1:]))
    # every file id is defined exactly once with a pathurl
    defined = [f.get("id") for f in root.iter("file") if f.find("pathurl") is not None]
    assert len(defined) == len(set(defined))
    assert root.find("sequence/media/audio/track/clipitem") is not None
    assert not list(root.iter("link"))


def test_single_track_export_gives_clear_error(tmp_path):
    x = tmp_path / "edit.xml"
    x.write_text('<xmeml version="4"><sequence id="s"><name>Edit</name><duration>10</duration>'
                 '<rate><timebase>25</timebase><ntsc>FALSE</ntsc></rate><media><video><track/></video></media>'
                 '</sequence></xmeml>')
    with pytest.raises(ValueError, match="SOURCE sequence"):
        premiere_xml.load_source_sequence(str(x))


def test_stacked_layout(fixture_dir):
    out = os.path.join(fixture_dir, "stacked.xml")
    assert cli.main([os.path.join(fixture_dir, "koncert.xml"), "-o", out]) == 0
    rows = list(csv.DictReader(open(os.path.join(fixture_dir, "stacked_shots.csv"))))
    root = ET.parse(out).getroot()
    tracks = root.findall("sequence/media/video/track")
    assert len(tracks) == 3
    # exactly one enabled clip covers each frame, and it is on the chosen camera's track
    owner = np.zeros(1500, int)
    for ti, t in enumerate(tracks):
        for ci in t.findall("clipitem"):
            s, e = int(ci.findtext("start")), int(ci.findtext("end"))
            if ci.findtext("enabled") == "TRUE":
                owner[s:e] += 1
                row = next(r for r in rows if abs(float(r["start_s"]) * 25 - s) <= 1)
                assert row["track"] == f"V{ti + 1}"
    assert (owner == 1).all()
    # cam3 has no footage before 10 s, so its track has nothing there
    assert all(int(ci.findtext("start")) >= 250 for ci in tracks[2].findall("clipitem"))


def test_friendly_errors(tmp_path, capsys):
    assert cli.main([str(tmp_path / "brak.xml")]) == 2
    assert "nie ma pliku" in capsys.readouterr().err
    bad = tmp_path / "zly.xml"
    bad.write_text("to nie jest xml")
    assert cli.main([str(bad)]) == 2
    assert "nie jest poprawnym plikiem XML" in capsys.readouterr().err


def test_missing_ffmpeg(tmp_path, capsys):
    assert cli.main(["x.xml", "--ffmpeg", str(tmp_path / "nie_ma_ffmpeg.exe")]) == 2
    assert "nie znaleziono programu ffmpeg" in capsys.readouterr().err


def test_ai_mode_with_fake_model(fixture_dir, tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from automulticam import vision

    from .fake_clip import make as make_clip
    make_clip(str(tmp_path))
    monkeypatch.setattr(vision, "MODEL_DIR", tmp_path)
    from automulticam import faces

    class FakeTracker:  # pretends a face with a moving mouth is always visible
        def __init__(self, *a, **k):
            pass

        def update(self, rgb, gray):
            return 0.3, 0.5

    monkeypatch.setattr(faces, "model_path", lambda: None)
    monkeypatch.setattr(faces, "FaceTracker", FakeTracker)
    out = os.path.join(fixture_dir, "ai.xml")
    assert cli.main([os.path.join(fixture_dir, "koncert.xml"), "-o", out, "--ai",
                     "--cache", str(tmp_path / "cache")]) == 0
    rows = list(csv.DictReader(open(os.path.join(fixture_dir, "ai_shots.csv"))))
    assert rows and all(r["ai_widac"] for r in rows)
    assert all(float(r["spiew"]) > 0.9 for r in rows)
    assert list((tmp_path / "cache").glob("*_clip.npy"))
    assert list((tmp_path / "cache").glob("*_face.npy"))
    # second run comes from the cache (embeddings included), with a singing-dependent note
    uw = tmp_path / "u.txt"
    uw.write_text("V3: perkusja gdy nie ma wokalisty\n", encoding="utf-8")
    assert cli.main([os.path.join(fixture_dir, "koncert.xml"), "-o", out, "--ai", "--uwagi", str(uw),
                     "--cache", str(tmp_path / "cache")]) == 0


def test_parse_notes():
    from automulticam import notes
    n = notes.parse_text("""
        # komentarz
        V1 = plan ogólny, max 20%
        V2 = wokalista, ulubiona
        V4 = słaba, tylko gdy nie ma innej
        V3 +
        12:30-13:10 V3
        1:20:00 - 1:21:15 bez V5
        35:10-36:00 bez cięć
        40:00-44:30 SZYBKO
        co to jest
    """)
    assert n.share_max == {0: 0.2}
    assert n.bias[1] > 0 and n.bias[3] < -2 and n.bias[2] > 0
    r = {x.source.split()[0]: x for x in n.ranges}
    assert r["12:30-13:10"].only == [2] and r["12:30-13:10"].t0 == 750
    assert r["1:20:00"].exclude == [4] and r["1:20:00"].t0 == 4800
    assert r["35:10-36:00"].rate == 0
    assert r["40:00-44:30"].rate > 1
    assert any("NIE ROZUMIEM" in m for m in n.messages)


def test_notes_steer_the_edit(fixture_dir):
    uw = os.path.join(fixture_dir, "notes_test.txt")
    with open(uw, "w", encoding="utf-8") as fh:
        fh.write("V3 = max 20%\n0:20-0:30 V1\n0:40-0:52 bez cięć\n")
    out = os.path.join(fixture_dir, "notes.xml")
    assert cli.main([os.path.join(fixture_dir, "koncert.xml"), "-o", out, "--uwagi", uw]) == 0
    rows = [(float(r["start_s"]), float(r["end_s"]), r["track"])
            for r in csv.DictReader(open(os.path.join(fixture_dir, "notes_shots.csv")))]
    for a, b, cam in rows:
        if a < 29.9 and b > 20.1:
            assert cam == "V1"
        assert not (40.1 < a < 51.9), "no cut inside the no-cut range"
    share3 = sum(b - a for a, b, c in rows if c == "V3") / 60
    assert share3 <= 0.22


def test_markers(fixture_dir, tmp_path):
    src = open(os.path.join(fixture_dir, "koncert.xml"), encoding="utf-8").read()
    mk = ("<marker><name>bez V1</name><comment></comment><in>125</in><out>375</out></marker>"
          "<marker><name>V2</name><in>1000</in><out>1250</out></marker>")
    x = tmp_path / "m.xml"
    x.write_text(src.replace("</media></sequence>", "</media>" + mk + "</sequence>"), encoding="utf-8")
    out = str(tmp_path / "m_out.xml")
    assert cli.main([str(x), "-o", out, "--cache", os.path.join(fixture_dir, ".automulticam_cache")]) == 0
    for r in csv.DictReader(open(tmp_path / "m_out_shots.csv")):
        a, b, cam = float(r["start_s"]), float(r["end_s"]), r["track"]
        if a < 14.9 and b > 5.1:
            assert cam != "V1"
        if a < 49.9 and b > 40.1:
            assert cam == "V2"


def test_singing_score():
    from automulticam import faces
    n = 40
    face = np.zeros((2, n), np.float32)
    face[0] = 0.3
    face[1, 20:] = 0.5          # mouth starts moving half way
    face[:, :4] = np.nan        # no media at the start
    s = faces.singing_score(face, 0.25)
    assert np.isnan(s[:4]).all()
    assert np.nanmax(s[5:15]) == 0 and s[25:35].min() > 0.9


def test_face_tracker_with_fake_detector():
    from automulticam import faces

    class Det:
        def setInputSize(self, size):
            pass

        def detect(self, img):
            # x, y, w, h, right eye, left eye, nose, right mouth, left mouth, score
            return 1, np.array([[100, 40, 80, 100, 120, 75, 160, 75, 140, 100, 122, 115, 158, 115, 0.9]],
                               np.float32)

    tr = faces.FaceTracker(320, 180, detector=Det())
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (180, 320), dtype=np.uint8)
    rgb = np.stack([base] * 3, axis=2)
    size, act = tr.update(rgb, base)
    assert act == 0 and abs(size - 100 / 180) < 1e-6
    moved = base.copy()
    moved[105:140, 110:170] = rng.integers(0, 255, (35, 60), dtype=np.uint8)  # only the mouth changes
    _, act2 = tr.update(np.stack([moved] * 3, axis=2), moved)
    _, act3 = tr.update(np.stack([moved] * 3, axis=2), moved)  # nothing changes
    assert act2 > 0.3 and act3 == 0


def test_parse_kuba_notes():
    from automulticam import notes
    n = notes.parse_text("""v1:
v2:
v3:
v4: perkusksja gdy nie ma wokalisty, gdy nie slychac spiewu
v5:chcialbym aby ta kamera pojawiala sie rzadziej
""")
    assert n.when_no_singing == {3: 1.0}
    assert n.bias.get(4, 0) < 0
    assert not any("NIE ROZUMIEM" in m for m in n.messages)
