"""Fast, resumable, multi-threaded video type classifier for G:\\CatalogScanner.

Classifies all .mp4/.mov clips into supported ACNH scan modes, known unsupported
ACNH screens (Wardell, Workbench, Kitchen, Nook Miles catalog), unknown, or
unreadable — storing results in SQLite (WAL) with periodic checkpointing.

Usage:
    python tools/classify_archive.py --root G:\\CatalogScanner --db G:\\CatalogScanner\\video_categories.db --workers 24
"""

import argparse
import concurrent.futures
import os
import sqlite3
import sys
import time
from collections import Counter

# Ensure repo root is importable when run as tools/classify_archive.py.
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

import cv2

import achievements
import catalog
import critters
import music
import reactions
import recipes
import storage

VIDEO_EXTS = {'.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v'}

DETECTORS = (
    ('achievements', achievements.detect),
    ('catalog', catalog.detect),
    ('recipes', recipes.detect),
    ('critters', critters.detect),
    ('reactions', reactions.detect),
    ('music', music.detect),
    ('storage', storage.detect),
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    rel_path TEXT PRIMARY KEY,
    folder TEXT NOT NULL,
    category TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    duration_s REAL NOT NULL DEFAULT 0.0,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    probed_frames INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_videos_category ON videos(category);
CREATE INDEX IF NOT EXISTS idx_videos_folder ON videos(folder);
"""


def _classify_unsupported(msg: str) -> str:
    low = (msg or '').lower()
    if 'wardell' in low:
        return 'unsupported_wardell'
    if 'nook miles catalog' in low:
        return 'unsupported_nook_miles_catalog'
    if 'workbench' in low:
        return 'unsupported_workbench'
    if 'kitchen' in low:
        return 'unsupported_kitchen'
    return 'unsupported_other'


def classify_one(task: tuple[str, str, str, int]) -> tuple:
    full_path, rel_path, folder, size_bytes = task
    cap = cv2.VideoCapture(full_path)
    if not cap.isOpened():
        return (rel_path, folder, 'unreadable', 'failed_to_open', 0, 0, 0.0, size_bytes, 0)
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        nframes = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        duration_s = round(nframes / fps, 2) if fps > 0 and nframes > 0 else 0.0

        first_err_cat = None
        first_err_msg = ''
        probed = 0
        for _ in range(12):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            probed += 1
            for name, fn in DETECTORS:
                try:
                    if fn(frame):
                        return (rel_path, folder, name, '', width, height, duration_s, size_bytes, probed)
                except AssertionError as exc:
                    if not first_err_cat:
                        first_err_msg = str(exc)
                        first_err_cat = _classify_unsupported(first_err_msg)
            # Skip ~0.5s (14 frames) without full decode before next probe.
            for _ in range(14):
                if not cap.grab():
                    break

        if probed == 0:
            return (rel_path, folder, 'unreadable', 'no_frames', width, height, duration_s, size_bytes, 0)
        if first_err_cat:
            return (rel_path, folder, first_err_cat, first_err_msg, width, height, duration_s, size_bytes, probed)
        return (rel_path, folder, 'unknown', '', width, height, duration_s, size_bytes, probed)
    except Exception as exc:
        return (rel_path, folder, 'unreadable', str(exc)[:200], 0, 0, 0.0, size_bytes, 0)
    finally:
        cap.release()


def iter_videos(root_dir: str, done_set: set[str]):
    root_norm = os.path.abspath(root_dir)
    for dirpath, dirnames, filenames in os.walk(root_norm):
        dirnames.sort()
        filenames.sort()
        rel_dir = os.path.relpath(dirpath, root_norm)
        top_folder = '' if rel_dir == '.' else rel_dir.split(os.sep)[0]
        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in VIDEO_EXTS:
                continue
            rel_path = fname if rel_dir == '.' else os.path.join(rel_dir, fname)
            if rel_path in done_set:
                continue
            full_path = os.path.join(dirpath, fname)
            try:
                sz = os.path.getsize(full_path)
            except OSError:
                sz = 0
            yield (full_path, rel_path, top_folder, sz)


def print_summary(conn: sqlite3.Connection) -> None:
    total = conn.execute('SELECT COUNT(*) FROM videos').fetchone()[0]
    print(f'\n=== FINAL SUMMARY ({total:,} videos classified) ===', flush=True)
    for cat, cnt, total_gb in conn.execute(
        """
        SELECT category, COUNT(*), ROUND(SUM(size_bytes) / 1073741824.0, 2)
        FROM videos
        GROUP BY category
        ORDER BY COUNT(*) DESC
        """
    ):
        pct = (cnt / total * 100.0) if total else 0.0
        print(f'  {cat:32s} {cnt:8,d} ({pct:5.2f}%)  {total_gb:6.2f} GB', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description='Classify all ACNH videos in an archive directory.')
    parser.add_argument('--root', default=r'G:\CatalogScanner', help='Root archive directory')
    parser.add_argument('--db', default=r'G:\CatalogScanner\video_categories.db', help='Output SQLite DB path')
    parser.add_argument('--workers', type=int, default=24, help='Worker thread count')
    parser.add_argument('--batch', type=int, default=500, help='SQLite commit batch size')
    args = parser.parse_args()

    # Keep OpenCV single-threaded per worker so threads don't contend.
    cv2.setNumThreads(1)
    # Silence noisy FFmpeg stderr spam on corrupt clips.
    os.environ.setdefault('OPENCV_FFMPEG_LOGLEVEL', '-8')
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    except Exception:
        pass

    conn = sqlite3.connect(args.db, timeout=30.0)
    conn.execute('PRAGMA journal_mode=WAL;')
    conn.execute('PRAGMA synchronous=NORMAL;')
    conn.executescript(_SCHEMA)
    conn.commit()

    done_set = {row[0] for row in conn.execute('SELECT rel_path FROM videos')}
    print(f'Scanning {args.root} -> {args.db} (workers={args.workers}, already_done={len(done_set):,})', flush=True)

    t_enum = time.perf_counter()
    pending = list(iter_videos(args.root, done_set))
    total_pending = len(pending)
    print(f'Found {total_pending:,} pending videos in {time.perf_counter() - t_enum:.1f}s', flush=True)

    if total_pending == 0:
        print_summary(conn)
        conn.close()
        return

    t0 = time.perf_counter()
    counts = Counter()
    buf = []
    processed = 0

    insert_sql = """
        INSERT OR REPLACE INTO videos
        (rel_path, folder, category, detail, width, height, duration_s, size_bytes, probed_frames)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for row in ex.map(classify_one, pending, chunksize=8):
            buf.append(row)
            counts[row[2]] += 1
            processed += 1
            if len(buf) >= args.batch:
                conn.executemany(insert_sql, buf)
                conn.commit()
                buf.clear()
            if processed % 2500 == 0 or processed == total_pending:
                dt = max(0.001, time.perf_counter() - t0)
                rate = processed / dt
                eta_min = (total_pending - processed) / max(0.1, rate) / 60.0
                top3 = ', '.join(f'{k}={v}' for k, v in counts.most_common(4))
                print(
                    f'[{processed:,}/{total_pending:,} ({processed/total_pending*100:5.1f}%)] '
                    f'{rate:6.1f} vid/s | ETA {eta_min:5.1f}m | {top3}',
                    flush=True,
                )

    if buf:
        conn.executemany(insert_sql, buf)
        conn.commit()

    print_summary(conn)
    conn.close()


if __name__ == '__main__':
    main()
