#!/usr/bin/env python3
"""Classical pitch-line detector for the RugbyStats project.

Pipeline per frame (no training needed):
  1. Downscale to a working width (faster, and makes thresholds resolution-independent).
  2. Grass mask in HSV -> close + fill holes -> pitch region of interest (ROI).
     Players and lines are "holes" in the grass mask, so closing/filling puts them back in.
  3. Line pixels. Two detectors (--detector):
       ridge   (default) Oriented ridge filter. A bank of long, thin, line-shaped kernels (bright
               centre, darker flanks) is run at many angles and the best response is kept. Averaging
               along ~30 px of line makes faint, blurry, low-contrast markings (typical for Veo-style
               panoramic footage, where chalk is barely lighter than the grass and still fairly
               green) stand out from grass texture. Followed by non-max suppression and hysteresis
               thresholding relative to the frame's own texture noise.
       tophat  The original white top-hat + low-saturation check. Fine for bright, crisp chalk,
               but it misses faint lines (their pixels are neither bright enough nor "white").
  4. Restrict to the ROI, drop small blobs, run probabilistic Hough on what's left.
  5. Merge near-collinear segments (including dashed lines) into one long line each.
  6. Keep only lines that are ON the pitch: the grass colour range is first narrowed to this
     pitch's own colours (so green banks/clothing don't count as grass), then each line must
     have grass on BOTH sides along most of its length. Railings, fences, boards and stand
     edges fail this. Rejected lines are drawn black/white in the debug panel.

Outputs (under data/lines/<match>/):
  <frame>_lines.jpg    overlay of detected lines on the frame
  <frame>_debug.jpg    (with --debug) original | grass ROI | line mask | overlay
  lines.json           detected lines per frame, in ORIGINAL pixel coordinates

Usage:
    python LineDetector.py                          # 40 evenly spaced frames per match
    python LineDetector.py --match match1 --sample 100
    python LineDetector.py --match match1 --sample 0   # every frame
    python LineDetector.py --image data/frames/match1/match1_0001500.jpg   # one frame, with debug panel

Tuning (the defaults are a starting point; check the debug panel first):
    grass not covered      -> adjust --hue-lo / --hue-hi / --sat-min / --val-min
    faint lines missed     -> lower --ridge-hi / --ridge-lo (try 4.0 / 2.5)
    too much grass noise   -> raise --ridge-hi / --ridge-lo, or raise --ridge-len
    lines look thick       -> raise --ridge-width
    (tophat detector only) lower --contrast, raise --white-sat-max, or raise --tophat
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
FRAMES_DIR = ROOT / "data" / "frames"
OUT_DIR = ROOT / "data" / "lines"
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detect pitch lines in extracted frames.")
    p.add_argument("--match", type=str, default=None, help="Only this match folder")
    p.add_argument("--image", type=Path, default=None, help="Process a single image (implies --debug)")
    p.add_argument("--sample", type=int, default=40,
                   help="Frames per match, evenly spaced (default 40; 0 = all frames)")
    p.add_argument("--debug", action="store_true", help="Also save the 4-panel debug image")

    p.add_argument("--width", type=int, default=1280, help="Working width in px (default 1280)")
    # Grass (OpenCV hue scale is 0-179; green is around 60, dry grass drifts towards 25-35)
    p.add_argument("--hue-lo", type=int, default=22)
    p.add_argument("--hue-hi", type=int, default=95)
    p.add_argument("--sat-min", type=int, default=40)
    p.add_argument("--val-min", type=int, default=40)
    # Line pixels: detector choice
    p.add_argument("--detector", choices=("ridge", "tophat"), default="ridge",
                   help="ridge = oriented ridge filter, copes with faint lines (default); "
                        "tophat = original white top-hat")
    # Ridge detector
    p.add_argument("--ridge-width", type=float, default=1.6,
                   help="Ridge filter sigma ACROSS the line, working px (default 1.6; raise for thick lines)")
    p.add_argument("--ridge-len", type=float, default=14.0,
                   help="Ridge filter sigma ALONG the line, working px (default 14; longer = more noise "
                        "rejection but worse on curves)")
    p.add_argument("--ridge-angles", type=int, default=36, help="Number of orientations tested (default 36)")
    p.add_argument("--ridge-hi", type=float, default=5.0,
                   help="Strong-ridge threshold, in multiples of the frame's median ridge response (default 5.0)")
    p.add_argument("--ridge-lo", type=float, default=3.0,
                   help="Weak-ridge threshold; weak ridges are kept only if connected to a strong one (default 3.0)")
    p.add_argument("--min-bright", type=float, default=0.7,
                   help="Ridge detector: min fraction of a line brighter than both its flanks (default 0.7)")
    p.add_argument("--max-asym", type=float, default=0.8,
                   help="Ridge detector: max left/right flank imbalance relative to line contrast; "
                        "rejects shadow edges and boards (default 0.8)")
    p.add_argument("--roi-erode", type=float, default=0.012,
                   help="Shrink the pitch ROI by this fraction of width before looking for lines, so the "
                        "pitch edge / touchline boards aren't picked up (default 0.012)")
    # Top-hat detector
    p.add_argument("--tophat", type=int, default=15,
                   help="Top-hat kernel in working px; must be wider than the thickest line (default 15)")
    p.add_argument("--contrast", type=int, default=25,
                   help="Min brightness above local background to count as line (default 25)")
    p.add_argument("--white-sat-max", type=int, default=90,
                   help="Max saturation for a 'white' pixel (default 90)")
    p.add_argument("--no-white", action="store_true", help="Skip the whiteness check")
    # Hough + merging (lengths are fractions of working width)
    p.add_argument("--hough-votes", type=int, default=40)
    p.add_argument("--min-len", type=float, default=0.06, help="Min final line length (default 0.06)")
    p.add_argument("--gap", type=float, default=0.02, help="Max gap bridged inside a line (default 0.02)")
    p.add_argument("--merge-angle", type=float, default=3.0, help="Merge angle tolerance in degrees")
    p.add_argument("--merge-dist", type=float, default=10.0, help="Merge distance tolerance in working px")
    # Keeping only lines that are ON the pitch
    p.add_argument("--no-adaptive", action="store_true",
                   help="Don't narrow the grass colour to this pitch (use the broad HSV range as-is)")
    p.add_argument("--margin-h", type=int, default=10, help="Hue margin around the pitch's own hue (default 10)")
    p.add_argument("--margin-s", type=int, default=40, help="Saturation margin (default 40)")
    p.add_argument("--margin-v", type=int, default=15, help="Brightness margin (default 15; raise for patchy/shaded pitches)")
    p.add_argument("--side-offset", type=float, default=10.0,
                   help="How far (working px) either side of a line to look for grass (default 10; must clear the line's half-width)")
    p.add_argument("--side-frac", type=float, default=0.6,
                   help="Min fraction of a line that must have grass on both sides (default 0.6)")
    p.add_argument("--no-side-check", action="store_true", help="Disable the grass-on-both-sides check")
    p.add_argument("--show-rejected", action="store_true",
                   help="Draw rejected (off-pitch) lines on the *_lines.jpg overlays too (always shown in debug panels)")
    return p.parse_args()


def odd(n: int) -> int:
    n = max(3, int(n))
    return n if n % 2 else n + 1


def adapt_grass(hsv: np.ndarray, broad: np.ndarray, a: argparse.Namespace):
    """Narrow the grass colour range to THIS pitch.

    The broad HSV range also matches banks, trees, green signage and spectators' clothing.
    Take the biggest grass region as "the pitch" and keep only the colours it actually contains
    (median +/- a robust spread, at least the margin), so look-alike greens drop out.
    Returns (mask, window) where window is the H/S/V range used (None if it fell back to broad).
    """
    h, w = broad.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(w * 0.02), odd(w * 0.02)))
    closed = cv2.morphologyEx(broad, cv2.MORPH_CLOSE, k)
    n, lab, st, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if n <= 1:
        return broad, None
    main = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    sel = (lab == main) & (broad > 0)
    if sel.sum() < 0.02 * broad.size:
        return broad, None

    lo, hi = [], []
    for ch, margin in enumerate((a.margin_h, a.margin_s, a.margin_v)):
        v = hsv[..., ch][sel].astype(np.float64)
        # Median +/- a robust spread: a small look-alike region (a darker bank, say) can't drag the
        # window towards itself the way percentiles would. Mowing stripes widen the spread, so
        # both stripe tones stay inside. `margin` is the minimum half-width.
        med = float(np.median(v))
        spread = 1.4826 * float(np.median(np.abs(v - med)))
        half = max(float(margin), 2.0 * spread)
        lo.append(max(0, int(round(med - half))))
        hi.append(min(255, int(round(med + half))))
    # Never wider than the broad limits.
    lo[0], hi[0] = max(lo[0], a.hue_lo), min(hi[0], a.hue_hi)
    lo[1], lo[2] = max(lo[1], a.sat_min), max(lo[2], a.val_min)
    narrow = cv2.inRange(hsv, tuple(lo), tuple(hi))
    return narrow, {"H": [lo[0], hi[0]], "S": [lo[1], hi[1]], "V": [lo[2], hi[2]]}


def pitch_roi(grass: np.ndarray, close_k: int, open_k: int) -> np.ndarray:
    """Close gaps in the grass mask, keep the pitch region, fill interior holes, trim thin bridges."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    closed = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, kernel)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if n <= 1:
        return np.zeros_like(grass)
    areas = stats[1:, cv2.CC_STAT_AREA]
    valid = np.zeros(n, dtype=bool)
    # Keep the pitch (largest region) and anything comparable to it; drop small green bits
    # elsewhere in the frame (clothing, trees, signage).
    valid[1:] = (areas >= 0.02 * closed.size) & (areas >= 0.25 * areas.max())
    roi = valid[lab].astype(np.uint8) * 255

    # Fill holes: flood the outside from a padded corner, whatever stays 0 is a hole.
    padded = cv2.copyMakeBorder(roi, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)
    cv2.floodFill(padded, flood_mask, (0, 0), 255)
    holes = padded[1:-1, 1:-1] == 0
    roi[holes] = 255

    # Opening removes thin bridges that the closing built towards stray green pixels outside the pitch.
    if open_k > 1:
        roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)))
    return roi


# --------------------------------------------------------------------------------------
# Line-pixel detectors
# --------------------------------------------------------------------------------------

def ridge_response(gray: np.ndarray, sigma_w: float, sigma_l: float, n_angles: int):
    """Oriented ridge filter. Returns (best response over all angles, index of best angle).

    Kernel = (inverted 2nd derivative of a Gaussian across the line) x (Gaussian along the line):
    positive for a thin bright strip, negative on both flanks, zero-mean so flat areas give 0.
    Using a long kernel averages ~4*sigma_l px of line, which is what lifts a faint chalk line
    above per-pixel grass texture that a short top-hat kernel can't separate it from.
    """
    f = gray.astype(np.float32)
    half = int(round(3 * sigma_l))
    ys, xs = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
    best = np.full(f.shape, -1e9, np.float32)
    arg = np.zeros(f.shape, np.int16)
    for i in range(n_angles):
        th = np.pi * i / n_angles
        u = xs * np.cos(th) + ys * np.sin(th)       # along the line
        v = -xs * np.sin(th) + ys * np.cos(th)      # across the line
        prof = (1.0 - v ** 2 / sigma_w ** 2) * np.exp(-v ** 2 / (2 * sigma_w ** 2))
        k = prof * np.exp(-u ** 2 / (2 * sigma_l ** 2))
        k -= k.mean()
        k /= np.abs(k).sum()
        r = cv2.filter2D(f, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
        m = r > best
        best[m] = r[m]
        arg[m] = i
    return np.maximum(best, 0.0), arg


def ridge_nms(resp: np.ndarray, arg: np.ndarray, n_angles: int) -> np.ndarray:
    """Keep only pixels that are the local maximum across the line (thins ridges to ~1 px)."""
    keep = np.zeros(resp.shape, bool)
    for i in range(n_angles):
        sel = arg == i
        if not sel.any():
            continue
        th = np.pi * i / n_angles
        dx, dy = -np.sin(th), np.cos(th)            # unit normal to the line
        a = np.roll(resp, (-int(round(dy)), -int(round(dx))), axis=(0, 1))
        b = np.roll(resp, (int(round(dy)), int(round(dx))), axis=(0, 1))
        keep |= sel & (resp >= a) & (resp >= b)
    return keep


def ridge_mask(gray: np.ndarray, roi: np.ndarray, grass: np.ndarray, a: argparse.Namespace, w: int) -> np.ndarray:
    """Binary mask of line pixels from the ridge filter (NMS + hysteresis, noise-relative)."""
    resp, arg = ridge_response(gray, a.ridge_width, a.ridge_len, a.ridge_angles)

    # Only look well inside the pitch so touchline boards, fences and the tree/stand edge
    # (which give huge ridge responses) can't leak in.
    ek = odd(w * a.roi_erode * 2)
    inner = cv2.erode(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ek, ek))) > 0
    # Also stay clear of anything that is not (this pitch's) grass: players, their shadows, the
    # watermark, boards. Their edges and limbs look like short bright/dark strips to the filter.
    # Erode by the side-check offset so a marking's own pixels are never closer than that to "non-grass".
    gk = odd(2 * a.side_offset)
    # Close first: a faint marking is often outside the (narrow) grass colour window, and without
    # this the markings themselves would count as non-grass and cut holes in the mask.
    ck = odd(max(9, w * 0.008))
    grass_c = cv2.morphologyEx(cv2.medianBlur(grass, 5), cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck)))
    solid = cv2.erode(grass_c, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gk, gk)))
    inner &= solid > 0
    if not inner.any():
        return np.zeros(gray.shape, np.uint8)

    # Express the response in units of this frame's typical grass-texture ridge response, so one
    # pair of thresholds works for sharp and soft footage alike. Median is robust to the lines
    # themselves and to players (a small fraction of the ROI).
    noise = max(float(np.median(resp[inner])), 1e-3)
    z = resp / noise
    thin = ridge_nms(resp, arg, a.ridge_angles)

    weak = ((z > a.ridge_lo) & thin & inner).astype(np.uint8)
    strong = ((z > a.ridge_hi) & thin & inner).astype(np.uint8)
    # NMS leaves 1-px curves that can have tiny gaps; a 3x3 dilation reconnects them.
    weak = cv2.dilate(weak, np.ones((3, 3), np.uint8))
    strong = cv2.dilate(strong, np.ones((3, 3), np.uint8))

    # Hysteresis: keep weak components only if they touch a strong pixel.
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    has_strong = np.zeros(n, bool)
    has_strong[np.unique(lab[strong > 0])] = True
    has_strong[0] = False
    return has_strong[lab].astype(np.uint8) * 255


def tophat_mask(gray: np.ndarray, hsv: np.ndarray, roi: np.ndarray, a: argparse.Namespace) -> np.ndarray:
    """Original detector: white top-hat (+ low saturation) restricted to the ROI."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(a.tophat), odd(a.tophat)))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    mask = tophat > a.contrast
    if not a.no_white:
        mask &= hsv[..., 1] < a.white_sat_max
    mask &= roi > 0
    return mask.astype(np.uint8) * 255


def flank_score(grass: np.ndarray, p1, p2, d: float, step: float = 6.0) -> float:
    """Fraction of points along a line that have grass on BOTH sides (d px either side).

    A pitch marking is a thin white strip inside grass. Railings, fences, boards and stand edges
    have something else (concrete, people, signage, a different surface) on at least one side.
    A side that falls outside the image is treated as unknown and not penalised.
    """
    h, w = grass.shape
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    length = float(np.linalg.norm(p2 - p1))
    if length < 1e-6:
        return 0.0
    t = np.linspace(0.0, 1.0, max(3, int(length / step)))[:, None]
    pts = p1 + t * (p2 - p1)
    v = (p2 - p1) / length
    nrm = np.array([-v[1], v[0]])

    ok = np.ones(len(pts), dtype=bool)
    seen = np.zeros(len(pts), dtype=bool)
    for sign in (1.0, -1.0):
        q = np.rint(pts + sign * d * nrm).astype(int)
        inside = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
        hit = np.zeros(len(pts), dtype=bool)
        hit[inside] = grass[q[inside, 1], q[inside, 0]] > 0
        ok &= hit | ~inside
        seen |= inside
    return float(ok[seen].mean()) if seen.any() else 0.0


def profile_check(gray: np.ndarray, p1, p2, d: float = 6.0, step: float = 3.0):
    """Cross-section test for a candidate line. Returns (frac_bright, asym_ratio).

    frac_bright: fraction of points where the line centre is brighter than the mean of the two
                 flanks (d px either side). A chalk line is lighter than the grass around it;
                 a shadow band or a dark gap between players and their shadows is not.
    asym_ratio:  median |left - right| flank difference divided by the median centre contrast.
                 Grass is the same on both sides of a marking, but a shadow edge, a bank or a
                 board has light on one side and dark on the other, so the ratio is large.
    The centre is taken as the best of +/-2 px across the line to tolerate a slightly off fit.
    """
    h, w = gray.shape
    g = gray.astype(np.float32)
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    length = float(np.linalg.norm(p2 - p1))
    if length < 1e-6:
        return 0.0, 99.0
    t = np.linspace(0.0, 1.0, max(3, int(length / step)))[:, None]
    pts = p1 + t * (p2 - p1)
    v = (p2 - p1) / length
    nrm = np.array([-v[1], v[0]])

    def at(q):
        q = np.rint(q).astype(int)
        q[:, 0] = q[:, 0].clip(0, w - 1)
        q[:, 1] = q[:, 1].clip(0, h - 1)
        return g[q[:, 1], q[:, 0]]

    left, right = at(pts + d * nrm), at(pts - d * nrm)
    centre = np.max([at(pts + o * nrm) for o in (-2.0, -1.0, 0.0, 1.0, 2.0)], axis=0)
    con = centre - (left + right) / 2.0
    frac = float((con > 1.0).mean())
    asym = float(np.median(np.abs(left - right)) / max(float(np.median(con)), 1.0))
    return frac, asym


def merge_segments(segs, ang_tol_deg: float, dist_tol: float, min_len: float):
    """Greedy merge of near-collinear segments into one long line per physical line."""
    if len(segs) == 0:
        return []
    segs = np.asarray(segs, dtype=np.float64).reshape(-1, 4)
    lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    cos_tol = np.cos(np.deg2rad(ang_tol_deg))

    def dist(px, py, x0, y0, vx, vy):
        return abs((px - x0) * vy - (py - y0) * vx)

    clusters = []  # each: {"rep": (x0, y0, vx, vy), "members": [idx]}
    for i in np.argsort(-lens):  # longest first, so the longest segment defines the cluster
        if lens[i] < 1e-6:
            continue
        x1, y1, x2, y2 = segs[i]
        vx, vy = (x2 - x1) / lens[i], (y2 - y1) / lens[i]
        for c in clusters:
            rx, ry, rvx, rvy = c["rep"]
            if abs(vx * rvx + vy * rvy) < cos_tol:
                continue
            if dist(x1, y1, rx, ry, rvx, rvy) <= dist_tol and dist(x2, y2, rx, ry, rvx, rvy) <= dist_tol:
                c["members"].append(i)
                break
        else:
            clusters.append({"rep": (x1, y1, vx, vy), "members": [i]})

    out = []
    for c in clusters:
        idx = c["members"]
        m = segs[idx]
        pts = np.concatenate([m[:, :2], m[:, 2:]]).astype(np.float32)
        # float() so the results are plain Python floats (numpy float32 isn't JSON serializable)
        vx, vy, x0, y0 = (float(v) for v in cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten())
        t = (pts[:, 0] - x0) * vx + (pts[:, 1] - y0) * vy
        t0, t1 = float(t.min()), float(t.max())
        if t1 - t0 < min_len:
            continue
        out.append({
            "p1": (x0 + t0 * vx, y0 + t0 * vy),
            "p2": (x0 + t1 * vx, y0 + t1 * vy),
            "support": float(lens[idx].sum()),
            "n_segments": len(idx),
        })
    out.sort(key=lambda d: -d["support"])
    return out


def detect_lines(bgr: np.ndarray, a: argparse.Namespace):
    """Returns (lines, work_img, roi, line_mask, scale). Line coords are in ORIGINAL pixels."""
    h0, w0 = bgr.shape[:2]
    scale = min(1.0, a.width / w0)
    img = cv2.resize(bgr, (round(w0 * scale), round(h0 * scale)), interpolation=cv2.INTER_AREA) \
        if scale < 1.0 else bgr
    h, w = img.shape[:2]

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    broad = cv2.inRange(hsv, (a.hue_lo, a.sat_min, a.val_min), (a.hue_hi, 255, 255))
    grass, window = (broad, None) if a.no_adaptive else adapt_grass(hsv, broad, a)
    roi = pitch_roi(grass, odd(w * 0.04), odd(w * 0.012))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)
    if a.detector == "ridge":
        mask = ridge_mask(gray_blur, roi, grass, a, w)
        # Hysteresis already enforced; just drop short fragments.
        min_blob = 0.03 * w
    else:
        mask = tophat_mask(gray_blur, hsv, roi, a)
        # Keep the threshold small: dashed lines (5m / 15m) are made of short dashes that must
        # survive until Hough bridges them.
        min_blob = 0.012 * w

    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    valid = np.zeros(n, dtype=bool)
    valid[1:] = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) >= min_blob
    mask = valid[lab].astype(np.uint8) * 255

    min_len_px = a.min_len * w
    hough = cv2.HoughLinesP(mask, 1, np.pi / 180, a.hough_votes,
                            minLineLength=min_len_px, maxLineGap=a.gap * w)
    segs = [] if hough is None else hough.reshape(-1, 4)
    merged = merge_segments(segs, a.merge_angle, a.merge_dist, min_len_px)

    # Keep only lines with grass on both sides (real markings); everything else is off-pitch.
    flank = cv2.medianBlur(grass, 5)
    lines, rejected = [], []
    for m in merged:
        (x1, y1), (x2, y2) = m["p1"], m["p2"]
        score = 1.0 if a.no_side_check else flank_score(flank, m["p1"], m["p2"], a.side_offset)
        keep = score >= a.side_frac
        extra = {}
        if a.detector == "ridge":
            frac, asym = profile_check(gray_blur, m["p1"], m["p2"])
            keep = keep and frac >= a.min_bright and asym <= a.max_asym
            extra = {"bright_frac": round(frac, 2), "asymmetry": round(asym, 2)}
        rec = {
            **extra,
            "x1": round(x1 / scale, 1), "y1": round(y1 / scale, 1),
            "x2": round(x2 / scale, 1), "y2": round(y2 / scale, 1),
            "length": round(float(np.hypot(x2 - x1, y2 - y1)) / scale, 1),
            "support": round(m["support"] / scale, 1),
            "pitch_score": round(score, 2),
        }
        (lines if keep else rejected).append(rec)
    return lines, rejected, img, roi, mask, scale, window


def draw_overlay(img: np.ndarray, lines, scale: float, rejected=()) -> np.ndarray:
    out = img.copy()
    for l in rejected:  # black-and-white thin line so it shows on any background
        p1 = (round(l["x1"] * scale), round(l["y1"] * scale))
        p2 = (round(l["x2"] * scale), round(l["y2"] * scale))
        cv2.line(out, p1, p2, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.line(out, p1, p2, (255, 255, 255), 1, cv2.LINE_AA)
    palette = [(0, 0, 255), (255, 0, 0), (0, 200, 255), (255, 0, 255),
               (0, 255, 0), (255, 255, 0), (0, 128, 255), (180, 0, 255)]
    for i, l in enumerate(lines):
        p1 = (round(l["x1"] * scale), round(l["y1"] * scale))
        p2 = (round(l["x2"] * scale), round(l["y2"] * scale))
        cv2.line(out, p1, p2, palette[i % len(palette)], 2, cv2.LINE_AA)
    label = f"{len(lines)} lines" + (f" ({len(rejected)} off-pitch rejected)" if len(rejected) else "")
    cv2.putText(out, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def debug_panel(img, roi, mask, overlay) -> np.ndarray:
    h, w = img.shape[:2]
    tint = img.copy()
    tint[roi > 0] = (0.6 * tint[roi > 0] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    tiles = [cv2.resize(t, (w // 2, h // 2)) for t in (img, tint, mask_bgr, overlay)]
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


def process_image(path: Path, out_dir: Path, a: argparse.Namespace, debug: bool):
    bgr = cv2.imread(str(path))
    if bgr is None:
        return None
    lines, rejected, img, roi, mask, scale, window = detect_lines(bgr, a)
    overlay = draw_overlay(img, lines, scale, rejected if a.show_rejected else ())
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{path.stem}_lines.jpg"), overlay, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if debug:
        dbg_overlay = draw_overlay(img, lines, scale, rejected)
        cv2.imwrite(str(out_dir / f"{path.stem}_debug.jpg"), debug_panel(img, roi, mask, dbg_overlay),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {
        "image_size": [bgr.shape[1], bgr.shape[0]],
        "grass_coverage": round(float((roi > 0).mean()), 3),
        "grass_window_hsv": window,
        "rejected_off_pitch": len(rejected),
        "lines": lines,
        "rejected": rejected,
    }


def main() -> int:
    a = parse_args()

    if a.image:
        if not a.image.is_file():
            print(f"Image not found: {a.image}", file=sys.stderr)
            return 1
        res = process_image(a.image, OUT_DIR / "_single", a, debug=True)
        if res is None:
            print("Could not read the image.", file=sys.stderr)
            return 1
        print(json.dumps(res, indent=2))
        print(f"\nSaved to {OUT_DIR / '_single'}")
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
        results = {}
        for f in tqdm(frames, desc=mdir.name, unit="frame"):
            res = process_image(f, out_dir, a, debug=a.debug)
            if res is not None:
                results[f.name] = res

        with open(out_dir / "lines.json", "w") as fh:
            json.dump(results, fh, indent=1)

        counts = np.array([len(r["lines"]) for r in results.values()])
        cover = np.array([r["grass_coverage"] for r in results.values()])
        rej = np.array([r["rejected_off_pitch"] for r in results.values()])
        print(f"{mdir.name}: {len(results)} frames | mean lines {counts.mean():.1f} "
              f"(+{rej.mean():.1f} rejected as off-pitch) | "
              f"frames with <2 lines {int((counts < 2).sum())} | mean grass coverage {cover.mean():.0%}")
        if cover.mean() < 0.15:
            print("  WARNING: little grass detected. Adjust --hue-lo/--hue-hi/--sat-min/--val-min "
                  "(use --image with the debug panel).", file=sys.stderr)
        print(f"  -> {out_dir}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())