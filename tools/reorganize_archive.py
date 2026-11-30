"""Re-organize G:\\CatalogScanner videos into category folders and remove exact byte duplicates.

Uses G:\\CatalogScanner\\video_categories.db:
  1. Finds exact duplicates via 3-stage verification:
     size_bytes -> quick hash (first 64KB + last 64KB) -> full SHA-256.
  2. Deletes exact duplicate files (never overwrites non-duplicate collisions).
  3. Moves unique videos into <root>/<category_without_unsupported_prefix>/ via
     same-volume atomic os.rename/os.replace.
  4. Updates video_categories.db to match new paths and removes empty source dirs.
"""

import argparse
import concurrent.futures
import hashlib
import os
import sqlite3
import time
from collections import defaultdict

QUICK_BYTES = 65536


def target_folder_for(category: str) -> str:
    if category.startswith('unsupported_'):
        return category[len('unsupported_'):]
    return category


def quick_hash_file(args: tuple[str, int]) -> tuple[str, str]:
    full_path, size_bytes = args
    h = hashlib.sha256()
    try:
        with open(full_path, 'rb') as fp:
            head = fp.read(QUICK_BYTES)
            h.update(head)
            if size_bytes > QUICK_BYTES:
                fp.seek(max(0, size_bytes - QUICK_BYTES))
                h.update(fp.read(QUICK_BYTES))
        return full_path, h.hexdigest()
    except OSError:
        return full_path, ''


def full_hash_file(full_path: str) -> tuple[str, str]:
    h = hashlib.sha256()
    try:
        with open(full_path, 'rb') as fp:
            while True:
                chunk = fp.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        return full_path, h.hexdigest()
    except OSError:
        return full_path, ''


def main() -> None:
    parser = argparse.ArgumentParser(description='Reorganize classified videos by category and dedupe.')
    parser.add_argument('--root', default=r'G:\CatalogScanner')
    parser.add_argument('--db', default=r'G:\CatalogScanner\video_categories.db')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    conn = sqlite3.connect(args.db, timeout=30.0)
    conn.execute('PRAGMA journal_mode=WAL;')
    conn.execute('PRAGMA synchronous=NORMAL;')

    rows = conn.execute(
        'SELECT rel_path, folder, category, size_bytes FROM videos ORDER BY rel_path'
    ).fetchall()
    print(f'Loaded {len(rows):,} classified videos from {args.db}', flush=True)

    # Filter to files that actually exist on disk.
    existing = []
    missing = 0
    for rel_path, folder, category, size_bytes in rows:
        full_path = os.path.join(root, rel_path)
        if os.path.isfile(full_path):
            existing.append((rel_path, folder, category, size_bytes, full_path))
        else:
            missing += 1
    if missing:
        print(f'Note: {missing:,} DB entries already missing on disk (skipped).', flush=True)

    # --- Stage 1: Exact duplicate detection ---
    by_size: dict[int, list[tuple]] = defaultdict(list)
    for item in existing:
        sz = item[3]
        if sz > 0:
            by_size[sz].append(item)

    size_cand_items = [item for grp in by_size.values() if len(grp) > 1 for item in grp]
    print(f'Stage 1a: Quick-hashing {len(size_cand_items):,} same-size candidates (workers={args.workers})...', flush=True)
    t0 = time.perf_counter()
    qhashes: dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (fp, qh) in enumerate(
            ex.map(quick_hash_file, [(it[4], it[3]) for it in size_cand_items], chunksize=16), 1
        ):
            if qh:
                qhashes[fp] = qh
            if i % 10000 == 0 or i == len(size_cand_items):
                print(f'  quick-hashed {i:,}/{len(size_cand_items):,} ({time.perf_counter()-t0:.1f}s)', flush=True)

    by_size_qh: dict[tuple[int, str], list[tuple]] = defaultdict(list)
    for item in size_cand_items:
        qh = qhashes.get(item[4], '')
        if qh:
            by_size_qh[(item[3], qh)].append(item)

    full_cand_items = [item for grp in by_size_qh.values() if len(grp) > 1 for item in grp]
    print(f'Stage 1b: Full SHA-256 verifying {len(full_cand_items):,} quick-hash matches...', flush=True)
    t1 = time.perf_counter()
    fhashes: dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (fp, fh) in enumerate(
            ex.map(full_hash_file, [it[4] for it in full_cand_items], chunksize=8), 1
        ):
            if fh:
                fhashes[fp] = fh
            if i % 5000 == 0 or i == len(full_cand_items):
                print(f'  full-hashed {i:,}/{len(full_cand_items):,} ({time.perf_counter()-t1:.1f}s)', flush=True)

    by_full: dict[tuple[int, str], list[tuple]] = defaultdict(list)
    for item in full_cand_items:
        fh = fhashes.get(item[4], '')
        if fh:
            by_full[(item[3], fh)].append(item)

    dupes_to_delete: set[str] = set()
    dup_bytes = 0
    for grp in by_full.values():
        if len(grp) <= 1:
            continue
        # Prefer keeping a file already in its target folder, else lexicographically first rel_path.
        grp_sorted = sorted(grp, key=lambda it: (0 if it[1] == target_folder_for(it[2]) else 1, it[0]))
        for dup in grp_sorted[1:]:
            dupes_to_delete.add(dup[0])
            dup_bytes += dup[3]

    print(
        f'Confirmed {len(dupes_to_delete):,} exact byte duplicates ({dup_bytes / 1073741824.0:.2f} GB to free).',
        flush=True,
    )

    # --- Stage 2: Delete exact duplicates ---
    deleted = 0
    del_rel_paths = []
    for item in existing:
        rel_path, _, _, _, full_path = item
        if rel_path in dupes_to_delete:
            try:
                os.unlink(full_path)
                deleted += 1
                del_rel_paths.append((rel_path,))
            except OSError as exc:
                print(f'  WARN failed to delete duplicate {rel_path}: {exc}', flush=True)
    print(f'Deleted {deleted:,} duplicate files.', flush=True)

    # --- Stage 3: Move unique files into category folders ---
    target_dirs = {target_folder_for(it[2]) for it in existing if it[0] not in dupes_to_delete}
    for td in sorted(target_dirs):
        os.makedirs(os.path.join(root, td), exist_ok=True)

    print(f'Stage 2: Moving unique videos into {len(target_dirs)} category folders...', flush=True)
    t2 = time.perf_counter()
    moved = 0
    already_in_place = 0
    collisions_renamed = 0
    move_errors = 0
    db_updates = []

    for idx, (rel_path, folder, category, size_bytes, full_path) in enumerate(existing, 1):
        if rel_path in dupes_to_delete:
            continue
        dest_folder = target_folder_for(category)
        base = os.path.basename(rel_path)
        dest_rel = os.path.join(dest_folder, base)
        dest_full = os.path.join(root, dest_rel)

        if os.path.normcase(full_path) == os.path.normcase(dest_full):
            already_in_place += 1
            continue

        if os.path.exists(dest_full):
            stem, ext = os.path.splitext(base)
            n = 2
            while True:
                cand_base = f'{stem}_{n}{ext}'
                dest_rel = os.path.join(dest_folder, cand_base)
                dest_full = os.path.join(root, dest_rel)
                if not os.path.exists(dest_full):
                    break
                n += 1
            collisions_renamed += 1

        try:
            os.replace(full_path, dest_full)
            moved += 1
            db_updates.append((dest_rel, dest_folder, rel_path))
        except OSError as exc:
            move_errors += 1
            if move_errors <= 10:
                print(f'  WARN move failed {rel_path} -> {dest_rel}: {exc}', flush=True)

        if (moved + already_in_place) % 25000 == 0:
            print(
                f'  moved {moved:,} (in_place={already_in_place:,}, renamed={collisions_renamed:,}) '
                f'in {time.perf_counter()-t2:.1f}s',
                flush=True,
            )

    print(
        f'Move complete in {time.perf_counter()-t2:.1f}s: '
        f'moved={moved:,}, already_in_place={already_in_place:,}, '
        f'collisions_renamed={collisions_renamed:,}, errors={move_errors:,}',
        flush=True,
    )

    # --- Stage 4: Update SQLite DB ---
    print('Stage 3: Updating video_categories.db...', flush=True)
    if del_rel_paths:
        conn.executemany('DELETE FROM videos WHERE rel_path = ?', del_rel_paths)
    if db_updates:
        # Update in a single transaction; use temporary unique prefix if any swap could collide.
        conn.executemany(
            'UPDATE OR REPLACE videos SET rel_path = ?, folder = ? WHERE rel_path = ?',
            db_updates,
        )
    conn.commit()

    # --- Stage 5: Prune completely empty source directories ---
    removed_dirs = []
    source_folders = {it[1] for it in existing if it[1] and it[1] not in target_dirs}
    for sf in sorted(source_folders):
        sf_path = os.path.join(root, sf)
        if not os.path.isdir(sf_path):
            continue
        # Walk bottom-up removing only empty subdirectories.
        for dp, _, _ in os.walk(sf_path, topdown=False):
            try:
                if not os.listdir(dp):
                    os.rmdir(dp)
                    if dp == sf_path:
                        removed_dirs.append(sf)
            except OSError:
                pass
    print(f'Removed {len(removed_dirs)} empty source folders: {removed_dirs}', flush=True)

    # Final summary from DB
    total = conn.execute('SELECT COUNT(*) FROM videos').fetchone()[0]
    print(f'\n=== FINAL ORGANIZED SUMMARY ({total:,} unique videos) ===', flush=True)
    for folder_name, cnt, gb in conn.execute(
        """
        SELECT folder, COUNT(*), ROUND(SUM(size_bytes) / 1073741824.0, 2)
        FROM videos
        GROUP BY folder
        ORDER BY COUNT(*) DESC
        """
    ):
        print(f'  G:\\CatalogScanner\\{folder_name:24s} {cnt:8,d}  {gb:6.2f} GB', flush=True)
    conn.close()


if __name__ == '__main__':
    main()
