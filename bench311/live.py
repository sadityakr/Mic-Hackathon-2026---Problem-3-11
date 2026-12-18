"""Watch one 3.11 run live: the twin's own page runs in YOUR browser (through an SSH tunnel) instead of headless Chromium.

    python -m bench311.slot python -m bench311.live --sample MgO_small_cubes --seed 201

What happens:
  1. a twin starts without a browser and serves its page on 127.0.0.1:<page port> (link port + 1);
  2. this script prints the SSH tunnel line and the address to open, and waits until a browser opens the page;
     that page IS the microscope (the same page the scored runs use headless), so keep the tab open;
  3. the official prepare() loads the specimen and solution.py runs, through bench311 --twin external, so it is
     scored by the official scorer like any bench run; you watch stage, lenses and camera images change in the page;
  4. the score table is printed and the twin is stopped (after --linger seconds, so you can look around).

With --record no one needs to open the page: this script opens it in headless Chromium itself and records it,
with a caption naming the stage the solution is in, to run.mp4 (real time) and run_4x.mp4 in the results folder:

    python -m bench311.slot python -m bench311.live --sample MgO_small_cubes --seed 201 --record

This is a demonstration, not a benchmark: the physics runs on the viewer's computer, so wall time and the time
factor of the score are not comparable to bench311 runs.  Results go to tmp/live/<sample>_s<seed>_<time>/."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import twin
from .__main__ import CFG, forbidden

WT = Path(__file__).resolve().parents[1]


def commit():
    """Short commit of the checkout and whether it has uncommitted changes."""
    git = lambda *a: subprocess.run(["git", "-C", str(WT), *a], capture_output=True, text=True).stdout.strip()
    return git("rev-parse", "--short", "HEAD") + ("+dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def page_events(log_path):
    """(connections, closes) of twin pages so far, from the twin log."""
    try:
        txt = Path(log_path).read_bytes()
    except OSError:
        return 0, 0
    return txt.count(b"Twin page connected"), txt.count(b"Twin page connection closed")


# Captions for the video, in microscope terms; a stage not listed is shown by its name.
STAGES = {
    "S0_reset": "Resetting stage and optics to a known start",
    "S1_height": "Finding eucentric height",
    "S2_survey": "Low-magnification survey: looking for particles",
    "S3_centre": "Centring a particle",
    "S4_beam_tilt": "Checking beam tilt",
    "S5_diff_setup": "Setting up diffraction (beam stop, camera length)",
    "S6_orientation": "Tilting the particle onto a zone axis",
    "S6b_scorer_offset": "Correction for the challenge scorer",
    "S7_focus": "Focusing at high magnification",
    "S8_hrtem": "Taking the final HRTEM image",
}
BAND_PX = 90                                            # white caption band added below the page in the video


def ass_time(t):
    t = max(0.0, t)
    return "%d:%02d:%05.2f" % (t // 3600, t % 3600 // 60, t % 60)


def write_captions(timeline, path, size):
    """ASS subtitles for the band below the page: (seconds into the video, text) entries, each shown until the next.
    Burned in by ffmpeg, so captions never cover any part of the page, whatever the layout."""
    w, h = size
    head = ("[Script Info]\nScriptType: v4.00+\nPlayResX: %d\nPlayResY: %d\n\n[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, BackColour, Bold, Alignment, MarginV, BorderStyle, Outline, Shadow\n"
            "Style: Band,DejaVu Sans,27,&H00111111,&H00FFFFFF,0,2,10,1,0,0\n\n[Events]\n"
            "Format: Layer, Start, End, Style, Text\n" % (w, h + BAND_PX))
    ev = []
    for i, (t, text) in enumerate(timeline):
        end = timeline[i + 1][0] if i + 1 < len(timeline) else 359999.0
        ev.append("Dialogue: 0,%s,%s,Band,%s" % (ass_time(t), ass_time(end), text.replace("\n", "\\N")))
    Path(path).write_text(head + "\n".join(ev) + "\n")


def stage_caption(trace_path):
    """What the solution is doing now, from the last stage event in its trace."""
    try:
        lines = Path(trace_path).read_text().splitlines()
    except OSError:
        return "Loading the specimen (official prepare)"
    for line in reversed(lines):
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("event") == "stage_start":
            return STAGES.get(e["stage"], e["stage"])
        if e.get("event") == "run_end" or e.get("event") == "stage_end" and e.get("stage") == "S8_hrtem":
            return "Run finished; the official scorer is scoring it"
    return "Starting the solution"


class Recorder(threading.Thread):
    """The twin page in headless Chromium, recorded to <out>/run.webm; once a second it notes what the solution is
    doing (self.timeline: seconds into the video, caption), for the caption band encode() burns in."""

    def __init__(self, url, page_port, out, trace_path, header, size=(1440, 1000)):
        super().__init__(daemon=True)
        self.url, self.page_port, self.out, self.trace, self.header, self.size = \
            url, page_port, Path(out), trace_path, header, size
        self.final, self.error, self.video = None, None, None
        self.timeline = []
        self.stop_ = threading.Event()

    def run(self):
        try:
            from playwright.sync_api import sync_playwright
            os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", twin.ENV["PLAYWRIGHT_BROWSERS_PATH"])
            while not twin.port_open(self.page_port) and not self.stop_.is_set():
                time.sleep(0.5)
            w, h = self.size
            with sync_playwright() as p:
                browser = p.chromium.launch()
                ctx = browser.new_context(viewport={"width": w, "height": h}, record_video_dir=str(self.out),
                                          record_video_size={"width": w, "height": h})
                t0 = time.time()                           # the video starts with the page
                page = ctx.new_page()
                page.goto(self.url)
                while True:
                    text = self.header + "\n" + (self.final or stage_caption(self.trace))
                    if not self.timeline or self.timeline[-1][1] != text:
                        self.timeline.append((time.time() - t0, text))
                    if self.stop_.wait(1.0):
                        break
                raw = page.video.path()
                ctx.close()                                # writes the video
                browser.close()
                self.video = self.out / "run.webm"
                shutil.move(raw, self.video)
        except Exception as ex:                            # reported by main; the run itself goes on
            self.error = "%s: %s" % (type(ex).__name__, ex)


CARD_S = 8.0                                            # seconds the final-image card stays on screen (both videos)


def final_frame(run_dir):
    """(pixels, trace frame event, frames summed) of the run's HRTEM final frame, or None."""
    run_dir = Path(run_dir)
    try:
        import numpy as np
        tr = [json.loads(l) for l in (run_dir / "trace.jsonl").read_text().splitlines() if l.strip()]
        f = [e for e in tr if e.get("event") == "frame" and e.get("purpose") == "HRTEM final"][-1]
        img = np.load(run_dir / f["stored"])["pixels"].astype(float)
    except (OSError, ValueError, KeyError, IndexError):
        return None
    n = 1
    summed = [e for e in tr if e.get("event") == "note" and "final frames summed" in str(e.get("text", e.get("msg", "")))]
    saved = sorted(run_dir.glob("hrtem_*.npy"))
    if summed and saved:                                # the showcase saves the SUM of several final frames
        try:
            img = np.load(saved[-1]).astype(float)
            n = int(summed[-1].get("frames", 1))
        except (OSError, ValueError):
            pass
    return img, f, n


def end_card(run_dir, path, size, caption=""):
    """A still for the end of the video: the final HRTEM image the solution SAVED (as saved, and lightly smoothed),
    because the twin page never shows it: its large panel is the page's own ~0.1 s live preview (noise at HRTEM
    magnification) and its thumbnails are single frames. Returns the path, or None without a final frame."""
    ff = final_frame(run_dir)
    if ff is None:
        return None
    img, f, n = ff
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from scipy import ndimage as ndi
    except ImportError:
        return None
    w, h = size
    fig = plt.figure(figsize=(w / 100.0, h / 100.0), dpi=100, facecolor="white")
    px = float(f["sampling"]["pixel"])
    for k, (x, t) in enumerate([(img, "as saved"), (ndi.gaussian_filter(img, 2.0), "lightly smoothed (2 px)")]):
        ax = fig.add_axes([0.03 + 0.485 * k, 0.17, 0.455, 0.66])
        lo, hi = np.percentile(x, [0.5, 99.5])
        ax.imshow(x, cmap="gray", vmin=lo, vmax=hi)
        ax.set_title(t, fontsize=17)
        ax.axis("off")
        bar = 5.0 / px                                  # 5 nm scale bar
        ax.plot([20, 20 + bar], [x.shape[0] - 25] * 2, color="white", lw=4)
        ax.text(20 + bar / 2, x.shape[0] - 38, "5 nm", color="white", ha="center", fontsize=13)
    expo = ("%d x %.0f s summed" % (n, f["exposure_s"])) if n > 1 else ("%.2f s" % f["exposure_s"])
    fig.text(0.5, 0.93, "The final HRTEM image the solution saved", ha="center", fontsize=26, weight="bold")
    fig.text(0.5, 0.875, "Ceta camera, %.0f kx, %s, %.0f counts per pixel"
             % (float(f.get("meta", {}).get("nominal_magnification", 0)) / 1e3, expo, float(img.mean())),
             ha="center", fontsize=17)
    fig.text(0.5, 0.095, "The large panel in the microscope page is its own live preview (~0.1 s per frame): at this "
             "magnification it shows noise,\nwhatever the solution acquires. This is the image the run produced.",
             ha="center", fontsize=14, color="#444444")
    if caption:
        fig.text(0.5, 0.03, caption, ha="center", fontsize=15)
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)
    return path


def encode(webm, timeline=(), size=(1440, 1000), card=None):
    """run.mp4 (real time) and run_4x.mp4 next to the webm, with the captions burned into a band below the page,
    if ffmpeg is installed (the webm is then deleted); with ``card`` (a PNG of the padded frame size), both end with
    it held CARD_S seconds. Returns the video files left."""
    ff = shutil.which("ffmpeg")
    if not ff:
        return [webm]
    band = ""
    if timeline:
        write_captions(timeline, webm.with_name("captions.ass"), size)
        band = "pad=iw:ih+%d:0:0:white,ass=captions.ass," % BAND_PX
    outs = []
    for name, vf in (("run.mp4", band + "fps=25"), ("run_4x.mp4", band + "setpts=PTS/4,fps=25")):
        dst = webm.with_name(name)
        if card is not None:
            args = ["-i", webm.name, "-loop", "1", "-t", str(CARD_S), "-i", str(card), "-filter_complex",
                    "[0:v]%s,format=yuv420p,setsar=1[a];[1:v]scale=%d:%d,fps=25,format=yuv420p,setsar=1[b];"
                    "[a][b]concat=n=2:v=1[v]" % (vf, size[0], size[1] + (BAND_PX if band else 0)), "-map", "[v]"]
        else:
            args = ["-i", webm.name, "-vf", vf]
        r = subprocess.run([ff, "-y", "-loglevel", "error"] + args + ["-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "23", "-movflags", "+faststart", "-an", dst.name],
                           capture_output=True, text=True, cwd=webm.parent)
        if r.returncode == 0:
            outs.append(dst)
        else:
            print("ffmpeg failed for %s: %s" % (name, r.stderr.strip()[:300]))
    if outs:
        webm.unlink()                                   # the raw recording is larger than both mp4 files together
    return outs or [webm]


def final_caption(results_json):
    """The official score in one line, for the end of the video."""
    try:
        o = json.loads(Path(results_json).read_text())["runs"][0]["official"]
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return "Run finished (no official score: see results)"
    mis = o.get("misorientation_mrad")
    return ("Finished · official score %.3f · particle found: %s · %s from zone axis · focus %.2f · camera %.0f · %.0f s"
            % (o.get("score") or 0, "yes" if o.get("found") else "no",
               "%.2f mrad" % mis if mis is not None else "n/a", o.get("focus") or 0, o.get("camera") or 0,
               o.get("seconds") or 0))


def review(run_dir):
    """What a microscopist would check beyond the score: each stage's status, and the final image itself
    (exposure, counts per pixel, signal-to-noise); writes final_image.png (as saved, smoothed, FFT) into run_dir.
    The official scorer judges the final state from the twin's ground truth, not from the image."""
    run_dir = Path(run_dir)
    lines = ["Review of %s" % run_dir.name]
    try:
        tr = [json.loads(l) for l in (run_dir / "trace.jsonl").read_text().splitlines() if l.strip()]
    except (OSError, ValueError):
        return "\n".join(lines + ["  no trace"])
    ends = [e for e in tr if e.get("event") == "stage_end"]
    lines.append("  stages: " + ", ".join("%s %s" % (e["stage"], e.get("status", "?")) for e in ends))
    failed = [e for e in tr if e.get("event") == "note" and e.get("ok") is False]
    for e in failed:
        lines.append("  not done: %s (%s)" % (e.get("text"), e.get("reason", "")))
    finals = [e for e in tr if e.get("event") == "frame" and e.get("purpose") == "HRTEM final"]
    if not finals:
        return "\n".join(lines + ["  no final HRTEM frame"])
    ff = final_frame(run_dir)                           # the saved image (a sum of several frames in the showcase)
    if ff is None:
        return "\n".join(lines + ["  final frame not readable"])
    import numpy as np
    img, f, n = ff
    mean, std = float(img.mean()), float(img.std())
    lines.append("  final image: %s, %.1f counts/px on average, mean/std %.2f, %.3f nm/px%s"
                 % ("%d x %.0f s summed" % (n, f["exposure_s"]) if n > 1 else "%.2f s exposure" % f["exposure_s"],
                    mean, mean / std if std else 0, f["sampling"]["pixel"],
                    "  -> shot-noise dominated: expect no visible particle or lattice" if mean < 50 else ""))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy import ndimage as ndi
        fft = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(img - mean))))
        fig, ax = plt.subplots(1, 3, figsize=(15, 5.4))
        for k, (x, t) in enumerate([(img, "final image as saved"), (ndi.gaussian_filter(img, 2), "smoothed (2 px)"),
                                    (fft, "FFT (lattice = sharp spots)")]):
            lo, hi = np.percentile(x, [1, 99.5])
            ax[k].imshow(x, cmap="gray", vmin=lo, vmax=hi)
            ax[k].set_title(t)
            ax[k].axis("off")
        fig.suptitle("%s: %s, %.1f counts/px" % (run_dir.name, "%d x %.0f s" % (n, f["exposure_s"]) if n > 1
                                                    else "%.2f s" % f["exposure_s"], mean))
        fig.tight_layout()
        fig.savefig(run_dir / "final_image.png", dpi=80)
        plt.close(fig)
        lines.append("  picture: %s" % (run_dir / "final_image.png"))
    except Exception as ex:
        lines.append("  no picture: %s" % ex)
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample", choices=CFG["specimens"])
    ap.add_argument("--seed", type=int, default=201)
    ap.add_argument("--solution", default=str(WT / "solution.py"))
    ap.add_argument("--page-port", type=int, help="port of the twin page (default: link port + 1)")
    ap.add_argument("--wait", type=float, default=900, help="seconds to wait for a browser to open the page")
    ap.add_argument("--linger", type=float, default=120, help="seconds the twin stays up after the run")
    ap.add_argument("--timeout", type=float, default=CFG["timeout_s"])
    ap.add_argument("--skin", choices=["tfs", "twin", "jeol", "hitachi", "zeiss", "nion"], default="tfs",
                    help="page layout: Thermo-like (default, live image in front), the twin's own, or another vendor-like one")
    ap.add_argument("--record", action="store_true",
                    help="open the page here in headless Chromium and record a video instead of waiting for a viewer")
    ap.add_argument("--review", metavar="RUN_DIR",
                    help="only review a finished run (stages, final image); RUN_DIR holds its trace.jsonl")
    ap.add_argument("--host-name", default=socket.getfqdn(), help="host name for the printed SSH line")
    a = ap.parse_args(argv)
    if a.review:
        print(review(a.review))
        return 0
    if not a.sample:
        ap.error("--sample is required (or --review RUN_DIR)")

    if forbidden(a.seed) or a.seed in CFG["seeds"]["heldout"]:
        raise SystemExit("seed %d is reserved (100-199, 865-876 and the held-out seeds); pick another, e.g. 201"
                         % a.seed)
    port, link, _ = twin.configure()
    page = a.page_port or link + 1
    if twin.port_open(page):
        raise SystemExit("page port %d is in use; pass --page-port" % page)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = WT / "tmp" / "live" / ("%s_s%d_%s" % (a.sample, a.seed, stamp))
    out.mkdir(parents=True)
    log_path = out / "twin.log"
    log_path.touch()

    print("\n== Live run: %s, seed %d, solution %s at %s ==" % (a.sample, a.seed, Path(a.solution).name, commit()))
    url = "http://127.0.0.1:%d/" % page + ("" if a.skin == "twin" else "?skin=" + a.skin)
    rec = None
    if a.record:
        a.linger = min(a.linger, 5)                     # a few seconds of the final state in the video
        header = "%s · seed %d · solution %s" % (a.sample, a.seed, commit())
        rec = Recorder(url, page, out, out / "bench" / ("%s_s%d" % (a.sample, a.seed)) / "trace.jsonl", header)
        rec.start()
        print("Recording the twin page to %s (no browser of yours needed) ..." % out, flush=True)
    else:
        print("On your laptop, open a tunnel (one line, keep it open):\n")
        print("    ssh -N -L %d:127.0.0.1:%d -L %d:127.0.0.1:%d %s\n" % (page, page, link, link, a.host_name))
        print("then open in your browser:  %s\n" % url)
        print("Keep that tab open and in front: it is the microscope.  Waiting up to %.0f s ..." % a.wait, flush=True)

    rc = 1
    try:
        twin.start(log_path, extra_args=["--page-port", str(page)], timeout=a.wait, headless=False)
        t0 = time.time()
        while page_events(log_path)[0] == 0:
            if time.time() - t0 > a.wait:
                raise SystemExit("no browser opened the page within %.0f s" % a.wait)
            time.sleep(1)
        print("Page connected; the run starts in 5 s.", flush=True)
        time.sleep(5)                                   # the page applies its startup settings on connect
        seen = page_events(log_path)
        if seen != (1, 0):
            # Only the FIRST page gets the start-up state (HT on, column ready); a newer page takes over as the
            # microscope without it, and the run images nothing.  An old twin tab reconnecting does exactly this.
            raise SystemExit("%d twin pages connected (%d closed): close EVERY twin tab, then start again"
                             % seen)
        cmd = [twin.PY, "-m", "bench311", a.solution, "--samples", a.sample, "--seeds", str(a.seed),
               "--twin", "external", "--out", str(out / "bench"), "--label", "live-demo", "--timeout", str(a.timeout)]
        bench = subprocess.Popen(cmd, cwd=WT, env=twin.env())
        while bench.poll() is None:
            if page_events(log_path) != seen:          # the page that is the microscope was replaced or closed
                print("\n!! RUN STOPPED: a twin page connected or was closed during the run, so the microscope "
                      "state was lost.  Keep exactly one twin tab open and start again.\n", flush=True)
                bench.terminate()
                bench.wait()
                break
            time.sleep(1)
        rc = bench.returncode
        if rec is not None:
            rec.final = final_caption(out / "bench" / "results.json")
        md = out / "bench" / "results.md"
        if md.exists():
            print("\n" + md.read_text())
        print(review(out / "bench" / ("%s_s%d" % (a.sample, a.seed))) + "\n")
        print("Frames and trace:  %s" % (out / "bench" / ("%s_s%d" % (a.sample, a.seed))))
        print("Stage by stage:    python -m emloop.trace_view %s"
              % (out / "bench" / ("%s_s%d" % (a.sample, a.seed)) / "trace.jsonl"))
        if a.linger > 0:
            print("The twin stays up %.0f s more so you can look around in the page." % a.linger, flush=True)
            time.sleep(a.linger)
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        if rec is not None:                             # stop recording before the twin goes away
            rec.stop_.set()
            rec.join(60)
        twin.stop()
        print("Twin stopped.")
    if rec is not None:
        if rec.video is None:
            print("No video: %s" % (rec.error or "the recorder did not finish"))
        else:
            w, h = rec.size
            card = end_card(out / "bench" / ("%s_s%d" % (a.sample, a.seed)), rec.video.with_name("final_card.png"),
                            (w, h + BAND_PX), rec.final or "")
            for f in encode(rec.video, rec.timeline, rec.size, card=card):
                print("Video: %s" % f)
    return rc


if __name__ == "__main__":
    sys.exit(main())
