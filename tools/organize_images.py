"""Classify, deduplicate, and move leftover archive screenshots in G:\\CatalogScanner.

Only processes raw archive folders (numbered folders 1..20, other, more) — explicitly
leaving training harvests (l1_harvest, storage_harvest), cdnnooklol.github.io, ftp,
and tweets untouched.
"""

import argparse
import concurrent.futures
import hashlib
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict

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

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
ARCHIVE_FOLDERS = {str(i) for i in range(1, 25)} | {'other', 'more'}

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
CREATE TABLE IF NOT EXISTS images (
    rel_path TEXT PRIMARY KEY,
    folder TEXT NOT NULL,
    category TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    size_bytes INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_images_category ON images(category);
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


def target_folder_for(category: str) -> str:
    return category[len('unsupported_'):] if category.startswith('unsupported_') else category


def classify_one(task: tuple[str, str, str, int]) -> tuple:
    full_path, rel_path, folder, size_bytes = task
    try:
        img = cv2.imread(full_path)
        if img is None:
            return (full_path, rel_path, folder, 'unreadable', 'failed_to_read', 0, 0, size_bytes)
        h, w = img.shape[:2]
        first_err_cat = None
        first_err_msg = ''
        for name, fn in DETECTORS:
            try:
                if fn(img):
                    return (full_path, rel_path, folder, name, '', w, h, size_bytes)
            except AssertionError as exc:
                if not first_err_cat:
                    first_err_msg = str(exc)
                    first_err_cat = _classify_unsupported(first_err_msg)
        if first_err_cat:
            return (full_path, rel_path, folder, first_err_cat, first_err_msg, w, h, size_bytes)
        return (full_path, rel_path, folder, 'unknown', '', w, h, size_bytes)
    except Exception as exc:
        return (full_path, rel_path, folder, 'unreadable', str(exc)[:200], 0, 0, size_bytes)


def sha256_file(full_path: str) -> tuple[str, str]:
    h = hashlib.sha256()
    try:
        with open(full_path, 'rb') as fp:
            while True:
                chunk = fp.read(262144)
                if not chunk:
                    break
                h.update(chunk)
        return full_path, h.hexdigest()
    except OSError:
        return full_path, ''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=r'G:\CatalogScanner')
    parser.add_argument('--db', default=r'G:\CatalogScanner\video_categories.db')
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()

    cv2.setNumThreads(1)
    root = os.path.abspath(args.root)

    tasks = []
    source_folders = []
    for entry in sorted(os.listdir(root)):
        if entry not in ARCHIVE_FOLDERS:
            continue
        p = os.path.join(root, entry)
        if not os.path.isdir(p):
            continue
        source_folders.append(entry)
        for dp, dns, fns in os.walk(p):
            dns.sort()
            fns.sort()
            for f in fns:
                if os.path.splitext(f)[1].lower() not in IMG_EXTS:
                    continue
                fp = os.path.join(dp, f)
                rp = os.path.relpath(fp, root)
                try:
                    sz = os.path.getsize(fp)
                except OSError:
                    sz = 0
                tasks.append((fp, rp, entry, sz))

    print(f'Found {len(tasks):,} archive images across {len(source_folders)} folders (skipping harvests/site dirs).', flush=True)
    if not tasks:
        return

    # 1. Classify
    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(classify_one, tasks, chunksize=16), 1):
            results.append(res)
            if i % 5000 == 0 or i == len(tasks):
                dt = max(0.001, time.perf_counter() - t0)
                print(f'  classified {i:,}/{len(tasks):,} ({i/dt:.1f} img/s)', flush=True)

    # 2. Exact byte deduplication (size_bytes -> SHA-256)
    by_size: dict[int, list[tuple]] = defaultdict(list)
    for r in results:
        if r[7] > 0:
            by_size[r[7]].append(r)
    cand = [r for grp in by_size.values() if len(grp) > 1 for r in grp]
    print(f'Hashing {len(cand):,} same-size image candidates for exact dedupe...', flush=True)
    hashes: dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fp, hx in ex.map(sha256_file, [r[0] for r in cand], chunksize=16):
            if hx:
                hashes[fp] = hx

    by_full: dict[tuple[int, str], list[tuple]] = defaultdict(list)
    for r in cand:
        hx = hashes.get(r[0], '')
        if hx:
            by_full[(r[7], hx)].append(r)

    dupes: set[str] = set()
    dup_bytes = 0
    for grp in by_full.values():
        if len(grp) <= 1:
            continue
        grp_sorted = sorted(grp, key=lambda r: r[1])
        for dup in grp_sorted[1:]:
            dupes.add(dup[1])
            dup_bytes += dup[7]

    deleted = 0
    for r in results:
        if r[1] in dupes:
            try:
                os.unlink(r[0])
                deleted += 1
            except OSError as exc:
                print(f'  WARN delete failed {r[1]}: {exc}', flush=True)
    print(f'Deleted {deleted:,} exact duplicate images ({dup_bytes / 1048576.0:.1f} MB freed).', flush=True)

    # 3. Move unique images into category folders
    kept = [r for r in results if r[1] not in dupes]
    target_dirs = {target_folder_for(r[3]) for r in kept}
    for td in sorted(target_dirs):
        os.makedirs(os.path.join(root, td), exist_ok=True)

    moved = 0
    collisions = 0
    errors = 0
    db_rows = []
    for full_path, rel_path, _, cat, detail, w, h, sz in kept:
        dest_folder = target_folder_for(cat)
        base = os.path.basename(rel_path)
        dest_rel = os.path.join(dest_folder, base)
        dest_full = os.path.join(root, dest_rel)
        if os.path.exists(dest_full):
            stem, ext = os.path.splitext(base)
            n = 2
            while True:
                dest_rel = os.path.join(dest_folder, f'{stem}_{n}{ext}')
                dest_full = os.path.join(root, dest_rel)
                if not os.path.exists(dest_full):
                    break
                n += 1
            collisions += 1
        try:
            os.replace(full_path, dest_full)
            moved += 1
            db_rows.append((dest_rel, dest_folder, cat, detail, w, h, sz))
        except OSError as exc:
            errors += 1
            if errors <= 10:
                print(f'  WARN move failed {rel_path} -> {dest_rel}: {exc}', flush=True)

    print(f'Moved {moved:,} unique images (collisions_renamed={collisions:,}, errors={errors:,}).', flush=True)

    # 4. Save into video_categories.db (images table)
    conn = sqlite3.connect(args.db, timeout=30.0)
    conn.execute('PRAGMA journal_mode=WAL;')
    conn.executescript(_SCHEMA)
    conn.executemany(
        'INSERT OR REPLACE INTO images (rel_path, folder, category, detail, width, height, size_bytes) VALUES (?, ?, ?, ?, ?, ?, ?)',
        db_rows,
    )
    conn.commit()
    conn.close()

    # 5. Remove completely empty source folders
    removed_dirs = []
    for sf in source_folders:
        sf_path = os.path.join(root, sf)
        if not os.path.isdir(sf_path):
            continue
        for dp, _, _ in os.walk(sf_path, topdown=False):
            try:
                if not os.listdir(dp):
                    os.rmdir(dp)
                    if dp == sf_path:
                        removed_dirs.append(sf)
            except OSError:
                pass
    print(f'Removed {len(removed_dirs)} empty archive folders: {removed_dirs}', flush=True)

    # Summary
    counts = Counter(r[1] for r in db_rows)
    sizes = defaultdict(int)
    for r in db_rows:
        sizes[r[1]] += r[6]
    print(f'\n=== FINAL IMAGES SUMMARY ({len(db_rows):,} unique images) ===', flush=True)
    for folder_name, cnt in counts.most_common():
        pct = cnt / len(db_rows) * 100.0
        mb = sizes[folder_name] / 1048576.0
        print(f'  G:\\CatalogScanner\\{folder_name:24s} {cnt:8,d} ({pct:5.2f}%)  {mb:7.1f} MB', flush=True)


if __name__ == '__main__':
    main()
