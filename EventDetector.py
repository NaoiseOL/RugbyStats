#!/usr/bin/env python3
"""Set-piece / stoppage detector for the RugbyStats project (frames only, no audio).

Needs LineDetector.py and BallFinder.py in the same folder, and:  pip install ultralytics

What it does
  Pass 1 (slow, cached)  YOLO finds people in every Nth frame. For each person it stores the box, the
                         feet position, the shirt colour, whether they are on the pitch, how far they are
                         from the pitch edge (touchline), and how much the frame moved (activity).
  Teams                  Shirt colours (grass pixels removed) are clustered into two teams; anyone far from
                         both (referee, coaches) is "other". Look at team_samples.jpg, then name the teams:
                         --names "Monivea,Ballyhaunis" (biggest cluster first), or use --swap-teams.
  Pass 2 (fast)          For each frame, players are grouped by distance (measured in "body heights", so it
                         works at any zoom) and classified:
                           scrum      tight pack of 9+ players, both teams, compact, standing still
                           lineout    two lines of players near the touchline, running away from it, still
                           kickoff    two parallel lines of players across the pitch, still
                           stoppage   everyone standing about, no formation (penalty / free kick candidate,
                                      but also injuries, water breaks, conversions...)
                           play       anything else
                         Consecutive frames with the same label are merged into events (with a minimum
                         duration), and each event gets a team where that can be worked out:
                           lineout   team of the player nearest the touchline (the thrower)
                           scrum     team of the nearest player outside the pack (scrum-half)
                           kickoff   team of the lone player between the two lines (the kicker)
                           stoppage  team whose players stand closer to the middle (awarded side)
                         A kick-off after a long stoppage is flagged as a restart after a score, and the
                         scoring team is the one RECEIVING the kick-off.
  Every attribution is a heuristic. Check the review images and treat counts as estimates.

Outputs (under data/events/<match>/):
  people.json        cached detections (delete or use --redetect to recompute)
  events.json        every event: type, start/end frame and time, team, confidence, details
  events.csv         the same, flat
  summary.json       counts per event type per team
  teams.png          the two team colours found (as the camera sees them)
  team_samples.jpg   example player crops per team / other: check the clustering is right
  review/*.jpg       one annotated frame per event (boxes coloured by team) to check by eye

Usage
    python EventDetector.py --match "Monivea Vs Ballyhaunis 200926" --every 10 --fps 25
    python EventDetector.py --match "..." --names "Monivea,Ballyhaunis"      # re-uses people.json
    python EventDetector.py --match "..." --recolour                         # new colour method, no YOLO
Tuning (check review images first)
    nothing detected / too few  -> lower --scrum-min / --lineout-min, raise --link, raise --still-thr
    too many set pieces         -> lower --still-thr, raise the --*-secs minimums
    lineouts missed             -> try --lineout-angle 60, raise --lineout-edge
    foreshortening wrong        -> --stretch (how much a step in depth is compressed in the image; 2-5)
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from BallFinder import compensate, frame_index, pan_shift
from LineDetector import adapt_grass, odd, pitch_roi

ROOT = Path(__file__).resolve().parent
FRAMES_DIR = ROOT / "data" / "frames"
OUT_DIR = ROOT / "data" / "events"
IMG_EXTS = {".jpg", ".jpeg", ".png"}
LABEL_ORDER = ("scrum", "lineout", "kickoff", "stoppage", "play")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detect lineouts, scrums, kick-offs and stoppages.")
    p.add_argument("--match", type=str, default=None, help="Only this match folder")
    p.add_argument("--every", type=int, default=10, help="Use every Nth extracted frame (default 10)")
    p.add_argument("--fps", type=float, default=25.0, help="Video frame rate, to convert frame numbers to seconds")
    p.add_argument("--width", type=int, default=1280, help="Working width for pitch/activity (default 1280)")
    p.add_argument("--first", type=int, default=None,
                   help="Only analyse the first N frames (after --every): a quick trial before a long run")
    p.add_argument("--redetect", action="store_true", help="Ignore people.json and run YOLO again")
    p.add_argument("--no-review", action="store_true", help="Don't write review images")

    # YOLO
    p.add_argument("--model", type=str, default="yolov8s.pt", help="YOLO weights (default yolov8s.pt)")
    p.add_argument("--imgsz", type=int, default=1280, help="YOLO inference size (default 1280)")
    p.add_argument("--conf", type=float, default=0.25, help="YOLO confidence (default 0.25)")
    p.add_argument("--device", type=str, default=None, help="e.g. cpu, 0 (default: automatic)")
    p.add_argument("--min-h", type=float, default=14.0, help="Ignore people shorter than this, px (default 14)")

    # Pitch (same meaning as LineDetector)
    p.add_argument("--hue-lo", type=int, default=22)
    p.add_argument("--hue-hi", type=int, default=95)
    p.add_argument("--sat-min", type=int, default=40)
    p.add_argument("--val-min", type=int, default=40)
    p.add_argument("--margin-h", type=int, default=10)
    p.add_argument("--margin-s", type=int, default=40)
    p.add_argument("--margin-v", type=int, default=15)
    p.add_argument("--no-adaptive", action="store_true")

    # Teams
    p.add_argument("--kits", type=str, default=None,
                   help='Kit colours as the CAMERA sees them (copy them from teams.png, not the club colours), '
                        'e.g. "Monivea=#412a1a,Ballyhaunis=#8c6436". Default: automatic clustering')
    p.add_argument("--names", type=str, default=None,
                   help='Name the automatic clusters, biggest first: --names "Monivea,Ballyhaunis". '
                        'Look at team_samples.jpg to see which cluster is which team.')
    p.add_argument("--kit-tol", type=float, default=70.0,
                   help="Max colour distance to a given kit before a player counts as 'other' (default 70)")
    p.add_argument("--other-tol", type=float, default=None,
                   help="Colour distance from both teams beyond which a person is 'other' (referee...). "
                        "Default: automatic. Raise it if players are wrongly 'other', lower it if the referee isn't.")
    p.add_argument("--recolour", action="store_true",
                   help="Recompute shirt colours for the cached detections (re-reads frames, no YOLO)")
    p.add_argument("--swap-teams", action="store_true", help="Swap the automatic team_1 / team_2 labels")

    # Geometry
    p.add_argument("--stretch", type=float, default=3.0,
                   help="How much to stretch image-vertical distances so they match sideways ones "
                        "(camera is raised: depth is squashed). Default 3")
    p.add_argument("--link", type=float, default=1.3, help="Players closer than this many body heights are grouped (default 1.3)")
    p.add_argument("--still-pct", type=float, default=None,
                   help="Use this percentile of the match's activity as the 'standing still' limit "
                        "(default: split still from moving automatically with Otsu's method)")
    p.add_argument("--still-thr", type=float, default=None, help="Fixed activity threshold (overrides the above)")
    p.add_argument("--max-gap-secs", type=float, default=3.0,
                   help="Movement can only be judged between analysed frames at most this many seconds apart "
                        "(default 3). Use a smaller --every if your frames are further apart than this.")

    # Formation thresholds
    p.add_argument("--scrum-min", type=int, default=9, help="Min players in a scrum pack (default 9)")
    p.add_argument("--scrum-elong", type=float, default=2.4, help="Max elongation of a scrum (default 2.4)")
    p.add_argument("--scrum-extent", type=float, default=7.0, help="Max scrum size in body heights (default 7)")
    p.add_argument("--lineout-min", type=int, default=6, help="Min players in a lineout (default 6)")
    p.add_argument("--lineout-max", type=int, default=18, help="Max players in a lineout (default 18)")
    p.add_argument("--lineout-elong", type=float, default=2.2, help="Min elongation of a lineout (default 2.2)")
    p.add_argument("--lineout-angle", type=float, default=45.0,
                   help="Max angle (deg) between the lineout's line and 'straight away from the touchline' (default 45)")
    p.add_argument("--lineout-edge", type=float, default=9.0, help="Max distance from the touchline, body heights (default 9)")
    p.add_argument("--kickoff-min", type=int, default=5, help="Min players in each kick-off line (default 6)")
    p.add_argument("--stop-min", type=int, default=6, help="Min players on the pitch for a stoppage (default 6)")
    p.add_argument("--stop-spread", type=float, default=1.2,
                   help="Stoppage: median nearest-neighbour distance at least this, body heights (default 1.2)")

    # Events
    p.add_argument("--gap-secs", type=float, default=3.0, help="Bridge breaks up to this long inside an event (default 3)")
    p.add_argument("--scrum-secs", type=float, default=5.0)
    p.add_argument("--lineout-secs", type=float, default=4.0)
    p.add_argument("--kickoff-secs", type=float, default=3.0)
    p.add_argument("--stop-secs", type=float, default=10.0)
    p.add_argument("--score-stop-secs", type=float, default=20.0,
                   help="A kick-off preceded by a stoppage this long is treated as a restart after a score (default 20)")
    return p.parse_args(argv)


# --------------------------------------------------------------------------------------
# Pass 1: people
# --------------------------------------------------------------------------------------

def pitch_mask(bgr: np.ndarray, a: argparse.Namespace):
    """Pitch region at working size, plus the scale used."""
    h0, w0 = bgr.shape[:2]
    scale = min(1.0, a.width / w0)
    img = cv2.resize(bgr, (round(w0 * scale), round(h0 * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    broad = cv2.inRange(hsv, (a.hue_lo, a.sat_min, a.val_min), (a.hue_hi, 255, 255))
    grass, _ = (broad, None) if a.no_adaptive else adapt_grass(hsv, broad, a)
    roi = pitch_roi(grass, odd(w * 0.04), odd(w * 0.012))
    return roi, img, scale, grass


def torso_lab(lab_img: np.ndarray, grass: np.ndarray, x1, y1, x2, y2):
    """Shirt colour of one player (Lab), or None if there isn't enough shirt to judge.

    Takes the upper-middle of the box, throws away grass pixels (boxes include a lot of background at
    this size) and, when the kit is clearly coloured, keeps only the more saturated half of what is left,
    so black hoops / shadow / skin don't drag a yellow or maroon shirt towards grey-brown."""
    h, w = lab_img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    xa, xb = int(max(0, x1 + 0.2 * bw)), int(min(w, x2 - 0.2 * bw))
    ya, yb = int(max(0, y1 + 0.15 * bh)), int(min(h, y1 + 0.55 * bh))
    if xb - xa < 1 or yb - ya < 1:
        return None
    patch = lab_img[ya:yb, xa:xb].reshape(-1, 3).astype(np.float64)
    keep = patch[~(grass[ya:yb, xa:xb] > 0).reshape(-1)]
    if len(keep) < 0.3 * len(patch) or len(keep) < 6:
        return None
    chroma = np.hypot(keep[:, 1] - 128, keep[:, 2] - 128)
    if np.median(chroma) > 12:
        keep = keep[chroma >= np.median(chroma)]
    return [int(v) for v in np.median(keep, axis=0)]


def detect_frame(model, bgr, a, idx):
    """One frame -> record with persons (activity is filled in later, see compute_activity)."""
    roi, img, scale, grass = pitch_mask(bgr, a)
    hw, ww = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    roi_d = cv2.dilate(roi, np.ones((odd(ww * 0.015),) * 2, np.uint8)) > 0

    res = model.predict(bgr, imgsz=a.imgsz, conf=a.conf, classes=[0], verbose=False, device=a.device)[0]
    xyxy = res.boxes.xyxy.cpu().numpy().astype(np.float64)   # float64: float32 can't be written to JSON
    conf = res.boxes.conf.cpu().numpy().astype(np.float64)

    # column-wise pitch top / bottom edge (working px)
    has = roi.any(axis=0)
    ytop = np.where(has, roi.argmax(axis=0), -1)
    ybot = np.where(has, hw - 1 - roi[::-1].argmax(axis=0), -1)

    persons = []
    for (x1, y1, x2, y2), c in zip(xyxy, conf):
        h_px = float(y2 - y1)
        if h_px < a.min_h:
            continue
        fx, fy = (x1 + x2) / 2.0, float(y2)
        wx, wy = int(np.clip(fx * scale, 0, ww - 1)), int(np.clip(fy * scale, 0, hw - 1))
        on = bool(roi_d[wy, wx])
        d_top = d_bot = None
        if ytop[wx] >= 0:
            d_top = max(0.0, (wy - ytop[wx]) / scale)
            if ybot[wx] < hw - 4:
                d_bot = max(0.0, (ybot[wx] - wy) / scale)
        persons.append({"x1": round(float(x1), 1), "y1": round(float(y1), 1), "x2": round(float(x2), 1),
                        "y2": round(float(y2), 1), "conf": round(float(c), 2), "fx": round(fx, 1),
                        "fy": round(fy, 1), "h": round(h_px, 1), "on_pitch": on,
                        "d_top": None if d_top is None else round(d_top, 1),
                        "d_bot": None if d_bot is None else round(d_bot, 1),
                        "lab": torso_lab(lab, grass, x1 * scale, y1 * scale, x2 * scale, y2 * scale)})
    return {"idx": idx, "size": [bgr.shape[1], bgr.shape[0]], "activity": None, "persons": persons}


def recolour(mdir: Path, data: dict, a: argparse.Namespace):
    """Recompute shirt colours for cached detections without running YOLO."""
    for name, rec in tqdm(data.items(), desc="recolouring", unit="frame"):
        bgr = cv2.imread(str(mdir / name))
        if bgr is None:
            continue
        _, img, scale, grass = pitch_mask(bgr, a)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        for p in rec["persons"]:
            p["lab"] = torso_lab(lab, grass, p["x1"] * scale, p["y1"] * scale, p["x2"] * scale, p["y2"] * scale)


def compute_activity(mdir: Path, frames, data: dict, a: argparse.Namespace):
    """Fill in `activity` for each analysed frame: how much the players' boxes changed since the previous
    ANALYSED frame (camera pan removed). Low = standing still. Cached per (frame, previous frame), so
    changing --every only recomputes what changed."""
    todo = [i for i in range(1, len(frames)) if frames[i].name in data and frames[i - 1].name in data
            and data[frames[i].name].get("act_prev") != frames[i - 1].name]
    if not todo:
        return

    def load(path):
        bgr = cv2.imread(str(path))
        if bgr is None:
            return None, 1.0
        scale = min(1.0, a.width / bgr.shape[1])
        img = cv2.resize(bgr, (round(bgr.shape[1] * scale), round(bgr.shape[0] * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else bgr
        return cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0), scale

    prev_i, prev_gray = None, None
    for i in tqdm(todo, desc=f"{mdir.name} movement", unit="frame"):
        if prev_i != i - 1:
            prev_gray, _ = load(frames[i - 1])
        gray, scale = load(frames[i])
        rec = data[frames[i].name]
        rec["act_prev"] = frames[i - 1].name
        i0, i1 = frame_index(frames[i - 1]), frame_index(frames[i])
        rec["act_gap_s"] = None if i0 is None or i1 is None else round((i1 - i0) / a.fps, 2)
        rec["activity"] = None
        if prev_gray is not None and gray is not None and prev_gray.shape == gray.shape:
            diff = cv2.absdiff(gray, compensate(prev_gray, gray, pan_shift(prev_gray, gray)))
            acts = [float(diff[int(p["y1"] * scale):int(p["y2"] * scale) + 1,
                               int(p["x1"] * scale):int(p["x2"] * scale) + 1].mean())
                    for p in rec["persons"] if p["on_pitch"]]
            rec["activity"] = float(np.median(acts)) if acts else None
        prev_i, prev_gray = i, gray


def usable_activity(rec, a: argparse.Namespace):
    """Activity of a frame, or None if the previous analysed frame was too far away to compare."""
    gap = rec.get("act_gap_s")
    if rec.get("activity") is None or (gap is not None and gap > a.max_gap_secs):
        return None
    return rec["activity"]


def run_detection(mdir: Path, out_dir: Path, a: argparse.Namespace):
    frames = sorted(p for p in mdir.iterdir() if p.suffix.lower() in IMG_EXTS)[::max(1, a.every)]
    if a.first:
        frames = frames[:a.first]
    cache = out_dir / "people.json"
    data = {}
    if cache.is_file() and not a.redetect:
        data = json.load(open(cache))
    if a.recolour and data:
        recolour(mdir, data, a)
        json.dump(data, open(cache, "w"))
    todo = [f for f in frames if f.name not in data]
    if todo:
        try:
            from ultralytics import YOLO
        except ImportError:
            print("This needs ultralytics:  pip install ultralytics", file=sys.stderr)
            sys.exit(1)
        model = YOLO(a.model)
        for n, f in enumerate(tqdm(todo, desc=f"{mdir.name} people", unit="frame")):
            bgr = cv2.imread(str(f))
            if bgr is None:
                continue
            data[f.name] = detect_frame(model, bgr, a, frame_index(f))
            if n % 100 == 99:
                json.dump(data, open(cache, "w"))
        json.dump(data, open(cache, "w"))
    compute_activity(mdir, frames, data, a)
    json.dump(data, open(cache, "w"))
    return [(f.name, data[f.name]) for f in frames if f.name in data]


# --------------------------------------------------------------------------------------
# Teams
# --------------------------------------------------------------------------------------

LAB_W = np.array([0.5, 1.0, 1.0])  # lightness counts less: shadows/sun change it


def hex_to_lab(hexstr: str):
    h = hexstr.lstrip("#")
    bgr = np.uint8([[[int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)]]])
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float64)


def lab_to_hex(lab):
    bgr = cv2.cvtColor(np.uint8([[np.clip(lab, 0, 255)]]), cv2.COLOR_LAB2BGR)[0, 0]
    return "#%02x%02x%02x" % (int(bgr[2]), int(bgr[1]), int(bgr[0]))


def build_team_model(frames, a: argparse.Namespace):
    """Returns (names, centres_lab, tol): one centre per team; players farther than `tol` from every
    centre (referee, coaches, odd detections) are 'other'."""
    if a.kits:
        names, cent = [], []
        for part in a.kits.split(","):
            n, hx = part.split("=")
            names.append(n.strip())
            cent.append(hex_to_lab(hx.strip()))
        return names, np.array(cent), a.kit_tol
    cols = np.array([p["lab"] for _, r in frames for p in r["persons"] if p["on_pitch"] and p["lab"]], np.float32)
    names = [n.strip() for n in a.names.split(",")] if a.names else ["team_1", "team_2"]
    if len(cols) < 12:
        return names, np.array([[128, 128, 128]] * 2, np.float64), None
    w = LAB_W.astype(np.float32)
    _, lab_, cen = cv2.kmeans(cols * w, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5),
                              8, cv2.KMEANS_PP_CENTERS)
    order = np.argsort(-np.bincount(lab_.ravel(), minlength=2))  # biggest cluster first
    cen = (cen / w)[order].astype(np.float64)
    if a.swap_teams:
        cen = cen[::-1].copy()
    d = np.min(np.linalg.norm((cols[:, None, :] - cen[None].astype(np.float32)) * w, axis=2), axis=1)
    tol = a.other_tol if a.other_tol is not None else max(28.0, 2.0 * float(np.percentile(d, 75)))
    return names, cen, tol


def assign_teams(frames, names, cent, tol):
    for _, r in frames:
        for p in r["persons"]:
            if not p["on_pitch"] or not p["lab"]:
                p["team"] = "other"
                continue
            d = np.linalg.norm((cent - np.array(p["lab"], np.float64)) * LAB_W, axis=1)
            j = int(d.argmin())
            if tol is not None and d[j] > tol:
                p["team"] = "other"
            else:
                p["team"] = names[j]


def write_swatches(out_dir: Path, names, cent):
    img = np.full((90, 130 * len(names), 3), 255, np.uint8)
    for i, (n, c) in enumerate(zip(names, cent)):
        bgr = cv2.cvtColor(np.uint8([[np.clip(c, 0, 255)]]), cv2.COLOR_LAB2BGR)[0, 0]
        img[:60, i * 130:(i + 1) * 130] = bgr
        cv2.putText(img, f"{n} {lab_to_hex(c)}", (i * 130 + 4, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_dir / "teams.png"), img)


def write_samples(out_dir: Path, mdir: Path, frames, names, per_team: int = 14):
    """team_samples.jpg: example player crops per team (and 'other'), so you can see what each cluster holds."""
    rng = np.random.default_rng(0)
    rows = []
    for team in list(names[:2]) + ["other"]:
        pool = [(n, p) for n, r in frames for p in r["persons"] if p["on_pitch"] and p.get("team") == team and p["h"] >= 24]
        if not pool:
            continue
        pick = [pool[i] for i in rng.choice(len(pool), min(per_team, len(pool)), replace=False)]
        cache, tiles = {}, []
        for n, p in pick:
            if n not in cache:
                cache[n] = cv2.imread(str(mdir / n))
            im = cache[n]
            if im is None:
                continue
            pad = 0.15 * p["h"]
            crop = im[int(max(0, p["y1"] - pad)):int(p["y2"] + pad), int(max(0, p["x1"] - pad)):int(p["x2"] + pad)]
            if crop.size == 0:
                continue
            tile = cv2.resize(crop, (56, 96), interpolation=cv2.INTER_CUBIC)
            tiles.append(tile)
        if tiles:
            row = np.hstack(tiles + [np.full((96, 56, 3), 255, np.uint8)] * (per_team - len(tiles)))
            cv2.putText(row, f"{team} ({len(pool)} players)", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(row, f"{team} ({len(pool)} players)", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            rows.append(row)
    if rows:
        cv2.imwrite(str(out_dir / "team_samples.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


# --------------------------------------------------------------------------------------
# Pass 2: formations
# --------------------------------------------------------------------------------------

def components(D: np.ndarray, eps: float):
    n = len(D)
    seen = np.zeros(n, bool)
    comps = []
    for s in range(n):
        if seen[s]:
            continue
        stack, comp = [s], []
        seen[s] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.where((D[u] <= eps) & ~seen)[0]:
                seen[v] = True
                stack.append(v)
        comps.append(comp)
    return comps


def shape(X: np.ndarray):
    """PCA of points (body-height units). Returns (axis, elongation, extent, perp_std)."""
    c = X.mean(0)
    Y = X - c
    if len(X) < 3:
        return np.array([0.0, 1.0]), 1.0, 0.0, 0.0
    w, v = np.linalg.eigh(np.cov(Y.T))
    axis = v[:, 1]
    proj = Y @ axis
    return axis, float(np.sqrt(max(w[1], 1e-9) / max(w[0], 1e-6))), float(proj.max() - proj.min()), float(np.sqrt(max(w[0], 0)))


def fit_line(X: np.ndarray, band: float = 1.2):
    """Largest straight line of points (two PCA passes). Returns (idx, axis, centre) or None."""
    idx = np.arange(len(X))
    for _ in range(2):
        if len(idx) < 3:
            return None
        c = X[idx].mean(0)
        axis, *_ = shape(X[idx])
        perp = np.abs((X - c) @ np.array([-axis[1], axis[0]]))
        idx = np.where(perp <= band)[0]
    if len(idx) < 3:
        return None
    c = X[idx].mean(0)
    axis, elong, ext, pstd = shape(X[idx])
    return idx, axis, c, elong, ext, pstd


def analyse_frame(r: dict, still: bool, a: argparse.Namespace):
    """Label one frame. Returns dict(label, team, info)."""
    P = [p for p in r["persons"] if p["on_pitch"]]
    out = {"label": "play", "team": None, "n": len(P), "info": {}}
    if len(P) < min(a.stop_min, a.lineout_min) or not still:
        return out
    G = np.array([[p["fx"], p["fy"] * a.stretch] for p in P])
    H = np.array([p["h"] for p in P])
    D = np.hypot(G[:, None, 0] - G[None, :, 0], G[:, None, 1] - G[None, :, 1]) / ((H[:, None] + H[None, :]) / 2)
    np.fill_diagonal(D, np.inf)
    teams = np.array([str(p["team"]) for p in P], dtype=object)
    tnames = sorted(set(str(t) for t in teams if t != "other"))
    hm = float(np.median(H))
    Xall = G / hm

    best = None
    for comp in components(D, a.link):
        n = len(comp)
        if n < 5:
            continue
        idx = np.array(comp)
        X = Xall[idx]
        axis, elong, extent, _ = shape(X)
        sub = D[np.ix_(idx, idx)]
        nn = float(np.mean(sub.min(axis=1)))
        cnt = Counter(str(t) for t in teams[idx])
        n1, n2 = (sorted((cnt.get(t, 0) for t in tnames), reverse=True) + [0, 0])[:2]
        edge = []
        for j in idx:
            for d in (P[j]["d_top"], P[j]["d_bot"]):
                if d is not None:
                    edge.append(d * a.stretch / P[j]["h"])
        edge_d = min(edge) if edge else None
        angle = float(np.degrees(np.arccos(min(1.0, abs(axis[1])))))  # 0 = straight up/down the image
        info = {"n": n, "elong": round(elong, 2), "extent": round(extent, 1), "nn": round(nn, 2),
                "edge": None if edge_d is None else round(edge_d, 1), "angle": round(angle, 0), "teams": dict(cnt)}

        if n >= a.scrum_min and n1 >= 3 and n2 >= 3 and elong <= a.scrum_elong and extent <= a.scrum_extent and nn <= 0.9:
            cen = X.mean(0)
            outside = [j for j in range(len(P)) if j not in comp and P[j]["team"] != "other"]
            feeder = None
            if outside:
                j = min(outside, key=lambda j: np.hypot(*(Xall[j] - cen)))
                if np.hypot(*(Xall[j] - cen)) <= 4.0:
                    feeder = P[j]["team"]
            cand = {"label": "scrum", "team": feeder, "info": info, "score": n}
            if best is None or cand["score"] > best["score"]:
                best = cand
        elif (a.lineout_min <= n <= a.lineout_max and n1 >= 2 and n2 >= 2 and elong >= a.lineout_elong
              and extent >= 3.5 and angle <= a.lineout_angle and edge_d is not None and edge_d <= a.lineout_edge):
            cen = X.mean(0)
            near = [j for j in range(len(P)) if np.hypot(*(Xall[j] - cen)) <= max(extent, 3.0) / 2 + 2.5
                    and P[j]["team"] != "other"]
            thrower = None
            if near:
                def ed(j):
                    ds = [d * a.stretch / P[j]["h"] for d in (P[j]["d_top"], P[j]["d_bot"]) if d is not None]
                    return min(ds) if ds else 99.0
                thrower = P[min(near, key=ed)]["team"]
            cand = {"label": "lineout", "team": thrower, "info": info, "score": n}
            if best is None or best["label"] != "scrum":
                best = cand if best is None or cand["score"] > best["score"] else best
    if best:
        return {"label": best["label"], "team": best["team"], "n": len(P), "info": best["info"]}

    # kick-off: two parallel still lines of ~a team each
    if len(tnames) >= 2:
        lines = {}
        for t in tnames[:2]:
            ti = np.where(teams == t)[0]
            if len(ti) >= a.kickoff_min:
                fl = fit_line(Xall[ti])
                if fl is not None:
                    idx, axis, c, elong, ext, pstd = fl
                    if len(idx) >= a.kickoff_min and elong >= 3.5 and ext >= 6.0:
                        lines[t] = (ti[idx], axis, c)
        if len(lines) == 2:
            (t1, (i1, ax1, c1)), (t2, (i2, ax2, c2)) = list(lines.items())
            ang = float(np.degrees(np.arccos(min(1.0, abs(float(ax1 @ ax2))))))
            sep = abs(float((c2 - c1) @ np.array([-ax1[1], ax1[0]])))
            if ang <= 25 and sep >= 2.5:
                taken = set(i1) | set(i2)
                kicker = None
                mid = (c1 + c2) / 2
                for j in range(len(P)):
                    if j in taken or P[j]["team"] == "other":
                        continue
                    others = np.delete(np.arange(len(P)), j)
                    if D[j, others].min() >= 3.0 and abs(float((Xall[j] - mid) @ np.array([-ax1[1], ax1[0]]))) <= sep / 2 + 1.0:
                        kicker = P[j]["team"]
                        break
                return {"label": "kickoff", "team": kicker, "n": len(P),
                        "info": {"lines": {t1: len(i1), t2: len(i2)}, "separation": round(sep, 1), "angle": round(ang, 0)}}

    # stoppage: nobody moving, nobody in a formation, players spread out
    if len(P) >= a.stop_min:
        nn_med = float(np.median(D.min(axis=1)))
        biggest = max((len(c) for c in components(D, a.link)), default=0)
        if nn_med >= a.stop_spread and biggest <= 5:
            mid = np.median(Xall, axis=0)
            dist = {t: float(np.mean(np.hypot(*(Xall[teams == t] - mid).T))) for t in tnames if (teams == t).any()}
            awarded = min(dist, key=dist.get) if len(dist) == 2 else None
            return {"label": "stoppage", "team": awarded, "n": len(P),
                    "info": {"nn_median": round(nn_med, 2), "team_dist": {k: round(v, 1) for k, v in dist.items()}}}
    return out


# --------------------------------------------------------------------------------------
# Events
# --------------------------------------------------------------------------------------

def build_events(frames, labels, a: argparse.Namespace):
    T = len(frames)
    idxs = [r["idx"] if r["idx"] is not None else i for i, (_, r) in enumerate(frames)]
    secs = lambda i0, i1: (i1 - i0) / a.fps
    min_secs = {"scrum": a.scrum_secs, "lineout": a.lineout_secs, "kickoff": a.kickoff_secs, "stoppage": a.stop_secs}
    events = []
    for lab in ("scrum", "lineout", "kickoff", "stoppage"):
        on = [t for t in range(T) if labels[t]["label"] == lab]
        if lab == "stoppage":
            # Frames that fall inside another event (e.g. kick-off frames where the lines were only
            # partly detected) are not stoppage: trim around them rather than drop the whole stoppage.
            spans = [(e["start_frame"], e["end_frame"]) for e in events]
            on = [t for t in on if not any(s0 <= idxs[t] <= e0 for s0, e0 in spans)]
        runs, cur = [], []
        for t in on:
            if cur and secs(idxs[cur[-1]], idxs[t]) > a.gap_secs:
                runs.append(cur)
                cur = []
            cur.append(t)
        if cur:
            runs.append(cur)
        for run in runs:
            s, e = run[0], run[-1]
            dur = secs(idxs[s], idxs[e])
            if dur < min_secs[lab]:
                continue
            votes = Counter(labels[t]["team"] for t in run if labels[t]["team"])
            team, conf = (votes.most_common(1)[0][0], votes.most_common(1)[0][1] / max(1, sum(votes.values()))) if votes else (None, 0.0)
            span = e - s + 1
            events.append({"type": lab, "start_frame": idxs[s], "end_frame": idxs[e],
                           "start_s": round(idxs[s] / a.fps, 1), "end_s": round(idxs[e] / a.fps, 1),
                           "duration_s": round(dur, 1), "team": team, "team_confidence": round(conf, 2),
                           "label_support": round(len(run) / span, 2),
                           "mid_file": frames[run[len(run) // 2]][0], "details": labels[run[len(run) // 2]]["info"]})
    events.sort(key=lambda e: e["start_frame"])

    # kick-offs after a long stoppage = restart after a score; the RECEIVING team scored
    for i, e in enumerate(events):
        if e["type"] != "kickoff":
            continue
        prev = next((p for p in reversed(events[:i]) if p["type"] == "stoppage"), None)
        e["restart_after_score"] = bool(prev and (e["start_frame"] - prev["end_frame"]) / a.fps <= 60
                                        and prev["duration_s"] >= a.score_stop_secs)
        teams = [t for t in e["details"].get("lines", {}) if t]
        recv = [t for t in teams if t != e["team"]]
        e["score_for"] = recv[0] if (e["restart_after_score"] and e["team"] and recv) else None
        if i == 0:
            e["note"] = "first kick-off in the data (probably the start of the match)"
    return events


def summarise(events, names):
    teams = [n for n in names if n != "other"] + ["unattributed"]
    out = {}
    for typ in ("lineout", "scrum", "kickoff", "stoppage"):
        c = Counter((e["team"] or "unattributed") if (e["team"] in teams) else "unattributed" for e in events if e["type"] == typ)
        out[typ] = {t: c.get(t, 0) for t in teams} | {"total": sum(c.values())}
    sc = Counter(e["score_for"] for e in events if e["type"] == "kickoff" and e.get("score_for"))
    out["scores_from_restarts"] = {t: sc.get(t, 0) for t in teams if t != "unattributed"}
    return out


def draw_review(bgr, frame_rec, label, colours):
    out = bgr.copy()
    for p in frame_rec["persons"]:
        if not p["on_pitch"]:
            continue
        col = colours.get(p["team"], (160, 160, 160))
        cv2.rectangle(out, (int(p["x1"]), int(p["y1"])), (int(p["x2"]), int(p["y2"])), col, 2)
    cv2.putText(out, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------------------

def otsu_threshold(v) -> float:
    """Threshold that best splits a list of values into a low group and a high group."""
    v = np.asarray(v, dtype=np.float64)
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-9:
        return hi
    u8 = np.clip((v - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8).reshape(-1, 1)
    t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return lo + float(t) / 255.0 * (hi - lo)


def smooth_activity(frames, a):
    """Median of each frame's activity with its neighbours (ignores unknowns)."""
    raw = [usable_activity(r, a) for _, r in frames]
    out = []
    for i in range(len(raw)):
        w = [x for x in raw[max(0, i - 1):i + 2] if x is not None]
        out.append(float(np.median(w)) if w and raw[i] is not None else None)
    return out


def analyse(frames, names, a):
    """Teams -> labels -> events -> summary for already-detected frames."""
    names, cent, tol = build_team_model(frames, a)
    assign_teams(frames, names, cent, tol)
    act = smooth_activity(frames, a)
    known = [x for x in act if x is not None]
    if a.still_thr is not None:
        thr = a.still_thr
    elif not known:
        thr = -1.0
    elif a.still_pct is not None:
        thr = float(np.percentile(known, a.still_pct))
    else:
        thr = otsu_threshold(known)
    labels = [analyse_frame(r, x is not None and x <= thr, a) for (_, r), x in zip(frames, act)]
    events = build_events(frames, labels, a)
    return names, cent, thr, labels, events, summarise(events, names)


def main() -> int:
    a = parse_args()
    if not FRAMES_DIR.is_dir():
        print(f"Frames folder not found: {FRAMES_DIR}", file=sys.stderr)
        return 1
    matches = sorted(d for d in FRAMES_DIR.iterdir() if d.is_dir())
    if a.match:
        matches = [d for d in matches if d.name == a.match]
    if not matches:
        print("No match folders found.", file=sys.stderr)
        return 1

    for mdir in matches:
        out_dir = OUT_DIR / mdir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        frames = run_detection(mdir, out_dir, a)
        if not frames:
            continue
        names, cent, thr, labels, events, summary = analyse(frames, None, a)
        write_swatches(out_dir, names, cent)
        write_samples(out_dir, mdir, frames, names)

        json.dump(events, open(out_dir / "events.json", "w"), indent=1)
        json.dump(summary, open(out_dir / "summary.json", "w"), indent=1)
        with open(out_dir / "events.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["type", "start_s", "end_s", "duration_s", "team", "team_confidence", "start_frame",
                        "end_frame", "restart_after_score", "score_for", "frame_file"])
            for e in events:
                w.writerow([e["type"], e["start_s"], e["end_s"], e["duration_s"], e["team"], e["team_confidence"],
                            e["start_frame"], e["end_frame"], e.get("restart_after_score", ""), e.get("score_for", ""),
                            e["mid_file"]])

        if not a.no_review:
            rdir = out_dir / "review"
            rdir.mkdir(exist_ok=True)
            palette = {names[0]: (60, 60, 230), names[1]: (230, 160, 40), "other": (160, 160, 160)}
            lookup = dict(frames)
            counters = Counter()
            for e in events:
                counters[e["type"]] += 1
                bgr = cv2.imread(str(mdir / e["mid_file"]))
                if bgr is None:
                    continue
                label = f'{e["type"]} #{counters[e["type"]]} | {e["team"] or "team ?"} | {e["start_s"]}s-{e["end_s"]}s'
                cv2.imwrite(str(rdir / f'{e["type"]}_{counters[e["type"]]:03d}_{e["start_frame"]}.jpg'),
                            draw_review(bgr, lookup[e["mid_file"]], label, palette), [cv2.IMWRITE_JPEG_QUALITY, 88])

        idxs = [r["idx"] for _, r in frames if r["idx"] is not None]
        spacing = float(np.median(np.diff(idxs))) / a.fps if len(idxs) > 1 else None
        n_act = sum(usable_activity(r, a) is not None for _, r in frames)
        print(f"\n{mdir.name}: {len(frames)} frames analysed | still threshold (activity) {thr:.2f}")
        if spacing is not None:
            print(f"frame spacing: {spacing:.1f} s between analysed frames (file numbers / --fps {a.fps:g}); "
                  f"movement measured for {n_act}/{len(frames)} frames")
            if spacing > a.max_gap_secs:
                print(f"  PROBLEM: frames are further apart than --max-gap-secs ({a.max_gap_secs:g} s), so movement can't "
                      f"be judged and nothing can be classed as a set piece.\n"
                      f"  Use a smaller --every (about {max(1, int(a.every * 2.0 / spacing))} for 2 s spacing), or check that "
                      f"--fps matches how your frame numbers count.", file=sys.stderr)
            elif spacing > 2.5:
                print("  note: frames are quite far apart for set pieces that last 5-20 s; a smaller --every will be more reliable.")
        print("team colours:", ", ".join(f"{n} {lab_to_hex(c)}" for n, c in zip(names, cent)), "(see teams.png)")
        for typ, row in summary.items():
            if typ == "scores_from_restarts":
                print("scores inferred from kick-off restarts:", row)
            else:
                print(f"  {typ:9s}", "  ".join(f"{k} {v}" for k, v in row.items()))
        print(f"  -> {out_dir}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())