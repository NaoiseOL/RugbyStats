#!/usr/bin/env python3
"""Batch frame extractor for the RugbyStats project.

Layout (paths are relative to this file, so it works from any directory):

    RugbyStats/
      FrameExtractor.py
      data/
        matches/            <- put match videos here
          match1.mp4
          match2.mp4
        frames/             <- output, one folder per match
          match1/
            match1_0000000.jpg
            ...
            manifest.csv

Usage:
    python FrameExtractor.py                     # all matches, 1 fps
    python FrameExtractor.py --fps 2             # different sampling rate
    python FrameExtractor.py --match match1      # a single match (file stem)
    python FrameExtractor.py --width 1920        # downscale (default: original size)
    python FrameExtractor.py --overwrite         # redo matches already extracted

Matches that already have a manifest.csv in their frames folder are skipped,
so you can re-run the script safely after adding new videos.
"""

import argparse
import csv
import queue
import shutil
import sys
import threading
from pathlib import Path

import cv2
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
MATCHES_DIR = ROOT / "data" / "matches"
FRAMES_DIR = ROOT / "data" / "frames"
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract frames from every match video.")
    p.add_argument("--fps", type=float, default=1.0, help="Frames per second to save (default: 1)")
    p.add_argument("--match", type=str, default=None,
                   help="Only process this match (file name without extension)")
    p.add_argument("--width", type=int, default=None,
                   help="Resize to this width, keeping aspect ratio (default: original size)")
    p.add_argument("--quality", type=int, default=95, help="JPEG quality 1-100 (default: 95)")
    p.add_argument("--workers", type=int, default=4, help="Writer threads (default: 4)")
    p.add_argument("--overwrite", action="store_true",
                   help="Re-extract matches that already have frames")
    return p.parse_args()


def extract_video(video: Path, out_dir: Path, fps: float, width: int | None,
                  quality: int, workers: int) -> int:
    """Extract frames from one video into out_dir. Returns number of frames saved."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"  Could not open {video.name}, skipping.", file=sys.stderr)
        return 0

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if src_fps <= 0:
        print(f"  Could not read FPS for {video.name}, skipping.", file=sys.stderr)
        cap.release()
        return 0

    # Step in source frames between saved frames (e.g. 25 fps source, 1 fps target -> 25).
    step = max(1, round(src_fps / fps))

    out_dir.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality]

    # Bounded queue so 4K frames can't exhaust RAM if the disk is slow.
    q: queue.Queue = queue.Queue(maxsize=workers * 4)
    errors: list[str] = []

    def worker() -> None:
        while True:
            item = q.get()
            if item is None:
                q.task_done()
                return
            path, frame = item
            if not cv2.imwrite(str(path), frame, params):
                errors.append(str(path))
            q.task_done()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
    for t in threads:
        t.start()

    rows = []
    idx = 0
    saved = 0
    bar = tqdm(total=total or None, unit="frame", desc=f"  {video.name}", leave=False)

    try:
        while True:
            if not cap.grab():  # advance without converting the frame
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                if width and frame.shape[1] != width:
                    h = round(frame.shape[0] * width / frame.shape[1])
                    frame = cv2.resize(frame, (width, h), interpolation=cv2.INTER_AREA)
                name = f"{video.stem}_{idx:07d}.jpg"
                q.put((out_dir / name, frame))
                rows.append((name, idx, round(idx / src_fps, 3)))
                saved += 1
            idx += 1
            bar.update(1)
    finally:
        bar.close()
        cap.release()
        for _ in threads:
            q.put(None)
        for t in threads:
            t.join()

    if errors:
        print(f"  WARNING: {len(errors)} frames failed to write (e.g. {errors[0]}). "
              "Not writing manifest, so this match will be retried next run.", file=sys.stderr)
        return saved

    # The manifest is written last: its presence marks the match as fully extracted.
    with open(out_dir / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "frame_index", "timestamp_s"])
        w.writerows(rows)

    return saved


def main() -> int:
    args = parse_args()

    if not MATCHES_DIR.is_dir():
        print(f"Matches folder not found: {MATCHES_DIR}", file=sys.stderr)
        return 1

    videos = sorted(p for p in MATCHES_DIR.iterdir()
                    if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    if args.match:
        videos = [v for v in videos if v.stem == args.match]

    if not videos:
        print(f"No matching videos found in {MATCHES_DIR}.", file=sys.stderr)
        return 1

    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(videos)} match video(s). Sampling at {args.fps} fps.\n")

    total_saved = 0
    for video in videos:
        out_dir = FRAMES_DIR / video.stem

        if (out_dir / "manifest.csv").exists() and not args.overwrite:
            print(f"{video.name}: already extracted, skipping (use --overwrite to redo).")
            continue

        if out_dir.exists():  # partial or overwritten run: start clean
            shutil.rmtree(out_dir)

        print(f"{video.name} -> {out_dir.relative_to(ROOT)}")
        n = extract_video(video, out_dir, args.fps, args.width, args.quality, args.workers)
        print(f"  saved {n} frames\n")
        total_saved += n

    print(f"Done. {total_saved} frames saved in total.")
    return 0


if __name__ == "__main__":
    sys.exit(main())