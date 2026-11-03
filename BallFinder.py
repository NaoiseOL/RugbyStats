#!/usr/bin/env python3
"""Classical ball finder for the RugbyStats project.

Needs LineDetector.py in the same folder (re-uses its grass / pitch-region code).

The ball is tiny in panoramic footage (roughly 4-12 px across at 1280 px width), so a single frame
rarely tells you which bright speck is the ball: white socks, boots, shirts and chalk look similar.
So this is done in two stages:

  Stage 1 - candidates, per frame
    1. Downscale to a working width, grass -> pitch region of interest (ROI), same as LineDetector.
    2. Small white top-hat (keeps bright specks smaller than the kernel), threshold, connected blobs.
    3. Keep blobs that are ball-sized and compact (area, size, aspect ratio, fill).
    4. Score each blob: contrast, paleness vs the grass, isolation (a ball in open grass has a clear
       ring around it; a sock next to a leg or a chalk dash inside a line does not), roundness and,
       when the previous frame is close in time, motion (after compensating the camera pan).
  Stage 2 - tracking, per match
    Viterbi over the candidates of consecutive frames: the best path favours high-scoring blobs that
    move at a plausible speed, and may declare the ball "not found" (occluded, in a ruck, off-screen)
    rather than force a wrong pick. Frames whose index gap is large (e.g. --sample) are not linked.

Outputs (under data/ball/<match>/):
  ball.json            per frame: status (detected / interpolated / occluded / lost), ball (x, y, score)
                       or null, last_seen (while occluded), plus the top candidates, all in ORIGINAL pixels
  <frame>_ball.jpg     (with --overlays) green = detected ball, yellow = other candidates, grey = ignored
                       (touching a player), orange = interpolated, magenta ring = last seen while occluded

Usage:
    python BallFinder.py --image data/frames/match1/match1_0001500.jpg      # one frame, candidates only
    python BallFinder.py --match match1 --sample 0 --overlays              # every frame + tracking
    python BallFinder.py                                                    # 40 evenly spaced frames per match

Tuning (look at the overlays first; yellow = candidates that were considered):
    ball not among candidates -> lower --contrast, raise --ball-max, lower --min-score
    too many socks/chalk      -> raise --contrast / --min-score, raise --isolation weight via --w-iso
    wrong picks while tracked -> lower --max-speed, raise --miss-score (prefers "not found")
    ball often "not found"    -> lower --miss-score
    ball kicked above the pitch (against trees/sky) -> --search-all (noisier)
"""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from LineDetector import adapt_grass, odd, pitch_roi

ROOT = Path(__file__).resolve().parent
FRAMES_DIR = ROOT / "data" / "frames"
OUT_DIR = ROOT / "data" / "ball"
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Find the ball in extracted frames.")
    p.add_argument("--match", type=str, default=None, help="Only this match folder")
    p.add_argument("--image", type=Path, default=None, help="Process a single image (candidates only, no tracking)")
    p.add_argument("--sample", type=int, default=40,
                   help="Frames per match, evenly spaced (default 40; 0 = all frames, needed for tracking)")
    p.add_argument("--overlays", action="store_true", help="Save an overlay image per frame")
    p.add_argument("--width", type=int, default=1280, help="Working width in px (default 1280)")

    # Grass / pitch (same meaning as LineDetector)
    p.add_argument("--hue-lo", type=int, default=22)
    p.add_argument("--hue-hi", type=int, default=95)
    p.add_argument("--sat-min", type=int, default=40)
    p.add_argument("--val-min", type=int, default=40)
    p.add_argument("--margin-h", type=int, default=10)
    p.add_argument("--margin-s", type=int, default=40)
    p.add_argument("--margin-v", type=int, default=15)
    p.add_argument("--no-adaptive", action="store_true")
    p.add_argument("--air", type=float, default=0.08,
                   help="Also search this fraction of the frame height ABOVE the pitch edge, for balls in flight "
                        "(default 0.08; raise for high kicks, 0 = pitch only)")
    p.add_argument("--no-watermark-mask", action="store_true",
                   help="Don't ignore the bottom-right corner (where the Veo logo sits)")
    p.add_argument("--search-all", action="store_true",
                   help="Search the whole frame, not just the pitch (finds kicked balls, much noisier)")

    # Candidate blobs (sizes in working px at --width)
    p.add_argument("--contrast", type=int, default=30,
                   help="Min brightness above local background (small top-hat) (default 30)")
    p.add_argument("--ball-min", type=float, default=3.0, help="Min blob size (longest side, px) (default 3)")
    p.add_argument("--ball-max", type=float, default=14.0, help="Max blob size (longest side, px) (default 14)")
    p.add_argument("--max-aspect", type=float, default=3.0, help="Max long/short side ratio (default 3)")
    p.add_argument("--min-fill", type=float, default=0.35, help="Min blob area / bounding-box area (default 0.35)")
    p.add_argument("--min-score", type=float, default=0.35, help="Min candidate score to keep (default 0.35)")
    p.add_argument("--top-k", type=int, default=8, help="Candidates kept per frame (default 8)")
    # Score weights
    p.add_argument("--w-contrast", type=float, default=0.35)
    p.add_argument("--w-pale", type=float, default=0.25)
    p.add_argument("--w-iso", type=float, default=0.25)
    p.add_argument("--w-round", type=float, default=0.15)
    p.add_argument("--player-pen", type=float, default=0.7,
                   help="0-1: how strongly to penalise blobs touching players (socks, shorts, boots) "
                        "on the pitch (default 0.7; 0 = off)")
    p.add_argument("--w-size", type=float, default=0.30,
                   help="Weight of the size prior: blobs of ~6+ px beat 3 px specks (default 0.30)")
    p.add_argument("--w-motion", type=float, default=0.35, help="Extra score for blobs that moved (default 0.35)")
    p.add_argument("--motion-gap", type=int, default=3,
                   help="Use motion only if the previous frame is at most this many frame indices away (default 3)")

    # Tracking
    p.add_argument("--no-track", action="store_true", help="Skip tracking; just take the best candidate per frame")
    p.add_argument("--max-speed", type=float, default=35.0,
                   help="Max ball speed in working px per frame index (default 35)")
    p.add_argument("--link-gap", type=int, default=15,
                   help="Frames further apart than this (in frame indices) are not linked (default 15)")
    p.add_argument("--miss-score", type=float, default=0.40,
                   help="Value of declaring 'not found' for a frame; candidates must beat this (default 0.40)")
    p.add_argument("--no-static-filter", action="store_true",
                   help="Don't discard candidates that stay fixed in the scene across neighbouring frames")
    p.add_argument("--static-window", type=int, default=10,
                   help="Frames each side checked for a candidate that never moves (default 10)")
    p.add_argument("--static-frac", type=float, default=0.5,
                   help="A candidate present at the same scene position in at least this fraction of the "
                        "neighbouring frames is background clutter (default 0.5)")
    p.add_argument("--static-r", type=float, default=3.0,
                   help="Match radius in working px, after pan compensation (default 3)")
    # Ball in hand / hidden
    p.add_argument("--contact-grass", type=float, default=0.55,
                   help="A pitch blob with less than this fraction of grass around it is 'touching a player' "
                        "(default 0.55)")
    p.add_argument("--contact-motion", type=float, default=0.5,
                   help="Blobs touching a player are ignored unless their motion score is at least this "
                        "(0-1, needs consecutive frames; default 0.5)")
    p.add_argument("--interp-gap", type=int, default=12,
                   help="Fill a gap between two detections by interpolation if it spans at most this many "
                        "frame indices (default 12)")
    p.add_argument("--hold-gap", type=int, default=60,
                   help="After the last detection, report 'occluded' (probably in hand / hidden) for this many "
                        "frame indices, then 'lost' (default 60)")
    p.add_argument("--min-track", type=int, default=3,
                   help="Detections in a run shorter than this are dropped as flicker, when neighbouring "
                        "frames exist (default 3)")
    return p.parse_args()


# --------------------------------------------------------------------------------------
# Stage 1: candidates
# --------------------------------------------------------------------------------------

def frame_index(path: Path):
    """Trailing number in the file name (match1_0001500 -> 1500), or None."""
    m = re.search(r"(\d+)$", path.stem)
    return int(m.group(1)) if m else None


def pan_shift(prev_gray: np.ndarray, gray: np.ndarray):
    """(dx, dy): how far the picture content moved from prev_gray to gray (camera pan, translation only)."""
    (dx, dy), _ = cv2.phaseCorrelate(prev_gray.astype(np.float32), gray.astype(np.float32))
    return float(dx), float(dy)


def compensate(prev_gray: np.ndarray, gray: np.ndarray, shift=None) -> np.ndarray:
    """Shift prev_gray to line up with gray (translation only: enough for a slowly panning camera)."""
    dx, dy = shift if shift is not None else pan_shift(prev_gray, gray)
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(prev_gray, m, (gray.shape[1], gray.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def find_candidates(bgr: np.ndarray, a: argparse.Namespace, prev_gray=None):
    """Returns (candidates, work_img, gray_blur, roi, scale). Candidate coords are ORIGINAL pixels."""
    h0, w0 = bgr.shape[:2]
    scale = min(1.0, a.width / w0)
    img = cv2.resize(bgr, (round(w0 * scale), round(h0 * scale)), interpolation=cv2.INTER_AREA) \
        if scale < 1.0 else bgr
    h, w = img.shape[:2]

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    broad = cv2.inRange(hsv, (a.hue_lo, a.sat_min, a.val_min), (a.hue_hi, 255, 255))
    grass, _ = (broad, None) if a.no_adaptive else adapt_grass(hsv, broad, a)
    roi = pitch_roi(grass, odd(w * 0.04), odd(w * 0.012))
    pitch_only = roi > 0
    if a.search_all or not roi.any():
        roi = np.full_like(roi, 255)
    elif a.air > 0:
        # Extend the search region upwards only (a ball in flight is above the grass it was kicked from).
        m = max(1, int(a.air * h))
        roi = cv2.dilate(roi, np.ones((m + 1, 1), np.uint8), anchor=(0, 0))
    grass_sat = float(np.median(hsv[..., 1][(roi > 0) & (grass > 0)])) if ((roi > 0) & (grass > 0)).any() else 128.0

    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    k = odd(a.ball_max + 4)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    inroi = roi > 0
    if not a.no_watermark_mask:
        inroi[int(0.86 * h):, int(0.86 * w):] = False  # Veo logo
    # Grass with small gaps closed (markings, texture); used to see whether a blob is surrounded by
    # open grass or touching players.
    grass_c = cv2.morphologyEx(cv2.medianBlur(grass, 5), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0

    # Motion map: camera-pan-compensated difference to the previous frame.
    motion, shift = None, None
    if prev_gray is not None:
        shift = pan_shift(prev_gray, gray)
        motion = cv2.GaussianBlur(cv2.absdiff(gray, compensate(prev_gray, gray, shift)), (5, 5), 0)

    bright = (tophat > a.contrast * 0.6).astype(np.uint8)
    cands = []
    # Several thresholds: a bright ball merges with textured surroundings (dry grass, hedge) at the
    # base threshold and comes out too big, but separates cleanly at a higher one. A dim ball only
    # exists at the base threshold. Each level's blobs are tested; duplicates are merged afterwards.
    for level in (1.0, 1.7, 2.7, 4.0):
        thr = a.contrast * level
        mask = ((tophat > thr) & inroi).astype(np.uint8)
        n, lab, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            x, y, bw, bh, area = st[i]
            long_s, short_s = max(bw, bh), max(1, min(bw, bh))
            if long_s < a.ball_min or long_s > a.ball_max:
                continue
            if long_s / short_s > a.max_aspect or area / float(bw * bh) < a.min_fill:
                continue

            m = lab[y:y + bh, x:x + bw] == i
            peak_th = float(tophat[y:y + bh, x:x + bw][m].max())
            contrast = float(np.clip(peak_th / 200.0, 0, 1))
            sat = float(hsv[y:y + bh, x:x + bw, 1][m].mean())
            # Paleness vs the blob's own surroundings (a ring), so it works over grass, hedge or sky.
            r = int(max(6, 2.5 * long_s))
            x0, y0, x1, y1 = max(0, x - r), max(0, y - r), min(w, x + bw + r), min(h, y + bh + r)
            self_win = lab[y0:y1, x0:x1] == i
            ring_sat = float(np.median(hsv[y0:y1, x0:x1, 1][~self_win]))
            pale = float(np.clip((max(ring_sat, grass_sat * 0.5) - sat) / max(ring_sat, 1.0), 0, 1))
            roundness = float(np.clip(1.0 - (long_s / short_s - 1.0) / (a.max_aspect - 1.0), 0, 1))

            # Isolation: other bright pixels around the blob (socks beside legs, chalk dashes, ...).
            # "Bright" is relative to this blob (half its own peak), so textured areas don't count as
            # bright clutter. A lone ball has few similar-looking pixels nearby; socks/shorts/boots have
            # shirts, other socks and chalk right next to them.
            rel = tophat[y0:y1, x0:x1] > max(0.5 * peak_th, a.contrast)
            others = float(rel[~self_win].sum())
            iso = float(np.clip(1.0 - others / (2.0 * area + 1e-6), 0, 1))

            # Size prior: a ball is several px long; 3 px specks (grass, hedge, noise) are far commoner.
            size_term = float(np.clip((long_s - 2.0) / 5.0, 0, 1))
            score = (a.w_contrast * contrast + a.w_pale * pale + a.w_iso * iso
                     + a.w_round * roundness + a.w_size * size_term)
            # Players: on the pitch, a ball in open grass has grass all round it; a sock or white
            # short has a leg or body beside it. (Above the pitch edge we can't tell, so no penalty.)
            gf = None
            cx_i, cy_i = int(round(cen[i][0])), int(round(cen[i][1]))
            if a.player_pen > 0 and pitch_only[min(h - 1, cy_i), min(w - 1, cx_i)]:
                yy, xx = np.ogrid[y0:y1, x0:x1]
                dd = np.hypot(xx - cen[i][0], yy - cen[i][1])
                ring = (dd > 0.5 * long_s + 2) & (dd <= 0.5 * long_s + 2 + max(5.0, 1.5 * long_s))
                gf = float(grass_c[y0:y1, x0:x1][ring].mean()) if ring.any() else 1.0
                score *= 1.0 - a.player_pen * (1.0 - float(np.clip(gf / 0.8, 0, 1)))
            mot = 0.0
            if motion is not None:
                mx0, my0, mx1, my1 = max(0, x - 3), max(0, y - 3), min(w, x + bw + 3), min(h, y + bh + 3)
                mot = float(np.clip(motion[my0:my1, mx0:mx1].max() / 40.0, 0, 1))
                score += a.w_motion * mot
            score /= (a.w_contrast + a.w_pale + a.w_iso + a.w_round + a.w_size
                      + (a.w_motion if motion is not None else 0.0))
            if score < a.min_score:
                continue
            cx, cy = cen[i]
            cands.append({"x": float(cx), "y": float(cy), "score": float(score),
                          "size": float(long_s), "motion": mot,
                          "contact": gf is not None and gf < a.contact_grass,
                          "f": {"contrast": round(contrast, 2), "pale": round(pale, 2), "iso": round(iso, 2),
                                "round": round(roundness, 2), "peak": int(gray[y:y + bh, x:x + bw][m].max()),
                                "ring_gray": int(np.median(gray[y0:y1, x0:x1][~self_win])),
                                "grass_frac": None if gf is None else round(gf, 2)}})

    # Merge duplicates found at different levels (keep the best-scoring one).
    cands.sort(key=lambda c: -c["score"])
    uniq = []
    for c in cands:
        if all(np.hypot(c["x"] - u["x"], c["y"] - u["y"]) > 4.0 for u in uniq):
            uniq.append(c)
    cands = uniq
    cands.sort(key=lambda c: -c["score"])
    cands = cands[:a.top_k]
    for c in cands:  # report in ORIGINAL pixels (keep working coords for tracking under "wx"/"wy")
        c["wx"], c["wy"] = c["x"], c["y"]
        c["x"], c["y"] = round(c["x"] / scale, 1), round(c["y"] / scale, 1)
        c["score"], c["motion"] = round(c["score"], 3), round(c["motion"], 2)
    return cands, img, gray, roi, scale, shift


# --------------------------------------------------------------------------------------
# Stage 2: tracking
# --------------------------------------------------------------------------------------

def track(frames_cands, idxs, a: argparse.Namespace):
    """Viterbi over per-frame candidates (+ a 'none' state). Returns chosen candidate index or -1 per frame."""
    T = len(frames_cands)
    if T == 0:
        return []
    # state 0 = not found, state j>0 = candidate j-1
    emis = [np.array([a.miss_score] + [c["score"] for c in cs]) for cs in frames_cands]
    best = [emis[0].copy()]
    back = [None]
    for t in range(1, T):
        prev_n, cur_n = len(emis[t - 1]), len(emis[t])
        gap = max(1, (idxs[t] - idxs[t - 1]) if idxs[t] is not None and idxs[t - 1] is not None else 1)
        trans = np.zeros((prev_n, cur_n))
        if gap <= a.link_gap:
            allowed = a.max_speed * gap
            for i, ci in enumerate(frames_cands[t - 1], start=1):
                for j, cj in enumerate(frames_cands[t], start=1):
                    d = np.hypot(ci["wx"] - cj["wx"], ci["wy"] - cj["wy"])
                    # Plausible jump: small bonus for continuity. Impossible jump: penalty growing with excess.
                    trans[i, j] = 0.15 if d <= allowed else -1.0 * (d - allowed) / allowed - 0.3
        tot = best[-1][:, None] + trans
        arg = tot.argmax(axis=0)
        best.append(tot[arg, np.arange(cur_n)] + emis[t])
        back.append(arg)
    state = int(best[-1].argmax())
    path = [state]
    for t in range(T - 1, 0, -1):
        state = int(back[t][state])
        path.append(state)
    path.reverse()
    return [s - 1 for s in path]  # -1 = not found


def mark_static(all_c, shifts, a: argparse.Namespace):
    """Flag candidates that stay put in the SCENE across neighbouring frames (grass flecks, hedge
    specks, hoarding corners, a flag): follow each candidate through +-N frames, moving it with the
    camera pan, and see whether a candidate is still there. A ball in play moves, so it isn't.
    Needs consecutive frames (shift is None across big gaps, which stops the scan)."""
    T = len(all_c)
    pts = [np.array([[c["wx"], c["wy"]] for c in cs], dtype=np.float64).reshape(-1, 2) for cs in all_c]
    for t in range(T):
        for c in all_c[t]:
            c["static"] = False
        if a.no_static_filter:
            continue
        for c in all_c[t]:
            hits = scanned = 0
            for direction in (1, -1):
                p = np.array([c["wx"], c["wy"]])
                for k in range(1, a.static_window + 1):
                    u = t + direction * k
                    if u < 0 or u >= T:
                        break
                    sh = shifts[u] if direction == 1 else shifts[u + 1]
                    if sh is None:
                        break
                    p = p + np.array(sh) if direction == 1 else p - np.array(sh)
                    scanned += 1
                    if len(pts[u]) and np.min(np.hypot(pts[u][:, 0] - p[0], pts[u][:, 1] - p[1])) <= a.static_r:
                        hits += 1
            if scanned >= 4 and hits / scanned >= a.static_frac:
                c["static"] = True


def mark_ignored(cands, a: argparse.Namespace):
    """Candidates that can't be the ball for tracking purposes: static clutter, and anything touching a
    player (almost always white kit) unless it is clearly moving (motion needs consecutive frames)."""
    for c in cands:
        c["ignored"] = bool(c.get("static") or (c.get("contact") and c["motion"] < a.contact_motion))


def finalise(all_c, chosen, idxs, sizes, a: argparse.Namespace):
    """Turn per-frame picks into an honest per-frame result.

    status:  detected      ball seen in this frame
             interpolated  not seen, but seen shortly before AND after: position is interpolated
             occluded      not seen, seen recently before: probably hidden / in a player's hands.
                           `last_seen` gives where it was last seen
             lost          not seen for a long time
    Also removes flicker: runs of detections shorter than --min-track (where neighbouring frames exist).
    Returns (infos, final_chosen).
    """
    T = len(all_c)
    pos = list(range(T)) if any(i is None for i in idxs) else list(idxs)
    det = [c >= 0 for c in chosen]

    # 1) flicker removal (only where frames are close in time, so sparse sampling is left alone)
    t = 0
    while t < T:
        if not det[t]:
            t += 1
            continue
        s0 = t
        while t + 1 < T and det[t + 1] and pos[t + 1] - pos[t] <= a.link_gap:
            t += 1
        e0 = t
        linked = (s0 > 0 and pos[s0] - pos[s0 - 1] <= a.link_gap) or \
                 (e0 < T - 1 and pos[e0 + 1] - pos[e0] <= a.link_gap)
        if e0 - s0 + 1 < a.min_track and linked:
            for k in range(s0, e0 + 1):
                det[k] = False
        t += 1

    # 2) nearest detection before / after each frame
    prev_d, nxt_d = [None] * T, [None] * T
    last = None
    for t in range(T):
        if det[t]:
            last = t
        prev_d[t] = last
    last = None
    for t in range(T - 1, -1, -1):
        if det[t]:
            last = t
        nxt_d[t] = last

    infos, final = [], []
    for t in range(T):
        if det[t]:
            c = all_c[t][chosen[t]]
            infos.append({"status": "detected", "ball": {"x": c["x"], "y": c["y"], "score": c["score"]},
                          "last_seen": None})
            final.append(chosen[t])
            continue
        final.append(-1)
        p, n = prev_d[t], nxt_d[t]
        info = {"status": "lost", "ball": None, "last_seen": None}
        if p is not None:
            cp = all_c[p][chosen[p]]
            span = pos[n] - pos[p] if n is not None else None
            if n is not None and span <= a.interp_gap:
                cn = all_c[n][chosen[n]]
                s_px = min(1.0, a.width / sizes[t][0])
                reachable = np.hypot(cn["x"] - cp["x"], cn["y"] - cp["y"]) <= a.max_speed / s_px * span
                if reachable:
                    f = (pos[t] - pos[p]) / span
                    info = {"status": "interpolated", "last_seen": None,
                            "ball": {"x": round(cp["x"] + f * (cn["x"] - cp["x"]), 1),
                                     "y": round(cp["y"] + f * (cn["y"] - cp["y"]), 1), "score": None}}
            if info["status"] == "lost" and pos[t] - pos[p] <= a.hold_gap:
                info = {"status": "occluded", "ball": None,
                        "last_seen": {"x": cp["x"], "y": cp["y"], "frames_ago": pos[t] - pos[p]}}
        infos.append(info)
    return infos, final


# --------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------

def draw(img: np.ndarray, cands, chosen, scale: float, info=None) -> np.ndarray:
    """green = detected ball, yellow = other candidates, grey = ignored (static clutter / touching a player),
    orange = interpolated position, magenta ring = last-seen position while occluded."""
    out = img.copy()
    for j, c in enumerate(cands):
        p = (round(c["x"] * scale), round(c["y"] * scale))
        if j == chosen:
            cv2.circle(out, p, 14, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.circle(out, p, 14, (0, 255, 0), 2, cv2.LINE_AA)
        elif c.get("ignored"):
            cv2.circle(out, p, 7, (160, 160, 160), 1, cv2.LINE_AA)
        else:
            cv2.circle(out, p, 9, (0, 220, 255), 1, cv2.LINE_AA)
    status = (info or {}).get("status", "detected" if chosen >= 0 else "lost")
    label = {"detected": "ball: found", "lost": "ball: not found"}.get(status, f"ball: {status}")
    if status == "interpolated":
        b = info["ball"]
        p = (round(b["x"] * scale), round(b["y"] * scale))
        cv2.circle(out, p, 14, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.circle(out, p, 14, (0, 140, 255), 2, cv2.LINE_AA)
    elif status == "occluded":
        b = info["last_seen"]
        p = (round(b["x"] * scale), round(b["y"] * scale))
        cv2.circle(out, p, 14, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.circle(out, p, 14, (255, 0, 255), 2, cv2.LINE_AA)
        label += f" (last seen {b['frames_ago']} frames ago)"
    label += f" | {len(cands)} candidates"
    cv2.putText(out, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def strip_work_keys(c):
    return {k: v for k, v in c.items() if k not in ("wx", "wy")}


def main() -> int:
    a = parse_args()

    if a.image:
        if not a.image.is_file():
            print(f"Image not found: {a.image}", file=sys.stderr)
            return 1
        bgr = cv2.imread(str(a.image))
        if bgr is None:
            print("Could not read the image.", file=sys.stderr)
            return 1
        cands, img, _, _, scale, _ = find_candidates(bgr, a)
        out_dir = OUT_DIR / "_single"
        out_dir.mkdir(parents=True, exist_ok=True)
        mark_ignored(cands, a)
        best = next((j for j, c in enumerate(cands) if not c["ignored"]), -1)
        cv2.imwrite(str(out_dir / f"{a.image.stem}_ball.jpg"), draw(img, cands, best, scale),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(json.dumps([strip_work_keys(c) for c in cands], indent=2))
        print(f"\nSaved to {out_dir}  (single image: best-scoring candidate shown, no tracking)")
        return 0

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
        frames = sorted(p for p in mdir.iterdir() if p.suffix.lower() in IMG_EXTS)
        if not frames:
            continue
        if a.sample and a.sample < len(frames):
            idx = np.unique(np.linspace(0, len(frames) - 1, a.sample).round().astype(int))
            frames = [frames[i] for i in idx]

        out_dir = OUT_DIR / mdir.name
        out_dir.mkdir(parents=True, exist_ok=True)

        names, idxs, all_c, sizes, paths, shifts = [], [], [], [], [], []
        # Overlays are drawn after tracking (the chosen ball isn't known until then). Only the file
        # paths are kept; each frame is re-read when its overlay is drawn, so memory stays flat.
        prev_gray, prev_idx = None, None
        for f in tqdm(frames, desc=f"{mdir.name} candidates", unit="frame"):
            bgr = cv2.imread(str(f))
            if bgr is None:
                continue
            fi = frame_index(f)
            use_prev = prev_gray is not None and fi is not None and prev_idx is not None \
                and 0 < fi - prev_idx <= a.motion_gap
            cands, _img, gray, _, scale, shift = find_candidates(bgr, a, prev_gray if use_prev else None)
            shifts.append(shift)
            names.append(f.name)
            paths.append(f)
            idxs.append(fi)
            all_c.append(cands)
            sizes.append(bgr.shape[1::-1])
            prev_gray, prev_idx = gray, fi

        mark_static(all_c, shifts, a)
        for cs in all_c:
            mark_ignored(cs, a)
        elig = [[j for j, c in enumerate(cs) if not c["ignored"]] for cs in all_c]
        sub = [[cs[j] for j in e] for cs, e in zip(all_c, elig)]
        if a.no_track:
            picks = [0 if e else -1 for e in elig]
        else:
            picks = track(sub, idxs, a)
        chosen = [e[p] if p >= 0 else -1 for e, p in zip(elig, picks)]
        infos, chosen = finalise(all_c, chosen, idxs, sizes, a)

        results = {}
        for name, cs, ch, im_size, path, info in tqdm(list(zip(names, all_c, chosen, sizes, paths, infos)),
                                                      desc=f"{mdir.name} output", unit="frame",
                                                      disable=not a.overlays):
            results[name] = {"image_size": list(im_size), "status": info["status"], "ball": info["ball"],
                             "last_seen": info["last_seen"],
                             "candidates": [strip_work_keys(c) for c in cs]}
            if a.overlays:
                bgr = cv2.imread(str(path))
                if bgr is None:
                    continue
                s = min(1.0, a.width / im_size[0])
                img = cv2.resize(bgr, (round(im_size[0] * s), round(im_size[1] * s)),
                                 interpolation=cv2.INTER_AREA) if s < 1.0 else bgr
                cv2.imwrite(str(out_dir / f"{Path(name).stem}_ball.jpg"), draw(img, cs, ch, s, info),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])

        with open(out_dir / "ball.json", "w") as fh:
            json.dump(results, fh, indent=1)

        from collections import Counter
        cnt = Counter(r["status"] for r in results.values())
        n_fr = max(1, len(results))
        print(f"{mdir.name}: {len(results)} frames | " + " | ".join(
            f"{k} {cnt.get(k, 0)} ({cnt.get(k, 0) / n_fr:.0%})"
            for k in ("detected", "interpolated", "occluded", "lost")))
        if a.sample and len(frames) > 1:
            print("  note: --sample spaces frames out, so motion and tracking are mostly inactive; "
                  "use --sample 0 on consecutive frames for the full pipeline.")
        print(f"  -> {out_dir}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())