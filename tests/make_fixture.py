"""Generate a small synthetic 3-camera concert + Premiere-style xmeml for tests."""
from __future__ import annotations

import os
import subprocess
import sys

from automulticam.premiere_xml import path_to_pathurl

FPS = 25
DUR = 60


def ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def make(dirpath: str) -> str:
    os.makedirs(dirpath, exist_ok=True)
    p = lambda n: os.path.join(dirpath, n)
    src = f"testsrc2=size=640x360:rate={FPS}:duration={DUR}"
    ff("-f", "lavfi", "-i", src, "-c:v", "libx264", "-preset", "ultrafast", p("cam1.mp4"))
    ff("-f", "lavfi", "-i", src, "-vf", "boxblur=12:enable='between(t,20,35)'",
       "-c:v", "libx264", "-preset", "ultrafast", p("cam2.mp4"))
    # cam3 starts recording 10 s late and is blown out between 40-50 s of the timeline
    ff("-f", "lavfi", "-i", f"testsrc2=size=640x360:rate={FPS}:duration={DUR - 10}",
       "-vf", "eq=brightness=0.9:enable='between(t,30,40)'",
       "-c:v", "libx264", "-preset", "ultrafast", p("cam3.mp4"))
    ff("-f", "lavfi", "-i",
       f"aevalsrc='0.8*sin(2*PI*800*t)*lt(mod(t,0.5),0.03)':s=44100:d={DUR}",
       "-c:a", "pcm_s16le", p("mix.wav"))

    def file_el(fid, path, dur, kind="video"):
        return (f'<file id="{fid}"><name>{os.path.basename(path)}</name>'
                f'<pathurl>{path_to_pathurl(os.path.abspath(path))}</pathurl>'
                f'<rate><timebase>{FPS}</timebase><ntsc>FALSE</ntsc></rate>'
                f'<duration>{dur}</duration><media><{kind}/></media></file>')

    def clip(cid, name, fid, start, end, in_, full):
        f = full if full else f'<file id="{fid}"/>'
        return (f'<clipitem id="{cid}"><name>{name}</name><enabled>TRUE</enabled>'
                f'<duration>{end - start}</duration><rate><timebase>{FPS}</timebase><ntsc>FALSE</ntsc></rate>'
                f'<start>{start}</start><end>{end}</end><in>{in_}</in><out>{in_ + end - start}</out>{f}'
                f'<link><linkclipref>{cid}</linkclipref></link></clipitem>')

    n = DUR * FPS
    v = [
        clip("c1", "cam1.mp4", "file-1", 0, n, 0, file_el("file-1", p("cam1.mp4"), n)),
        clip("c2", "cam2.mp4", "file-2", 0, n, 0, file_el("file-2", p("cam2.mp4"), n)),
        clip("c3", "cam3.mp4", "file-3", 10 * FPS, n, 0, file_el("file-3", p("cam3.mp4"), n - 250)),
    ]
    a = clip("a1", "mix.wav", "file-4", 0, n, 0, file_el("file-4", p("mix.wav"), n, "audio"))
    xml = ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n<xmeml version="4">'
           '<project><name>test</name><children>'
           f'<sequence id="sequence-1"><name>Koncert MC</name><duration>{n}</duration>'
           f'<rate><timebase>{FPS}</timebase><ntsc>FALSE</ntsc></rate><media><video>'
           '<format><samplecharacteristics><width>640</width><height>360</height></samplecharacteristics></format>'
           + "".join(f"<track>{c}</track>" for c in v)
           + f'</video><audio><track>{a}</track></audio></media></sequence>'
           '</children></project></xmeml>')
    out = p("koncert.xml")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(xml)
    return out


if __name__ == "__main__":
    print(make(sys.argv[1] if len(sys.argv) > 1 else "fixture"))
