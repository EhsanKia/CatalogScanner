"""Harvest all 96+ achievement visual templates using the 241px grid-projected card parser.

Recovers the 14 periwinkle/blue cards previously missed by the 28-dist background filter,
harvests median-stacked Stamp #1 (32x32 RGB) + border/banner (32x16 RGB) templates,
and saves them to scratch_ach_harvest/harvest_v2.npz.
"""

import concurrent.futures
import json
import os
import sys
import time
from collections import defaultdict

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

import cv2
import numpy as np

import achievements
import catalog

ACH_DIR = r'G:\CatalogScanner\achievements'
OUT_DIR = os.path.join(REPO_DIR, 'scratch_ach_harvest')
CARD_H = 221
ROW_PITCH = 241


def parse_frame_grid(frame: np.ndarray):
    bg_arr = np.array(achievements.BG_COLOR, dtype=np.float32)
    row_y1s = []
    for x1, x2 in achievements.CARD_COLUMNS:
        col = frame[115:700, x1:x2]
        dist = np.linalg.norm(col.astype(np.float32) - bg_arr, axis=2)
        bg_row = (dist < 16.0).mean(axis=1) > 0.82
        non_bg = np.nonzero(~bg_row)[0] + 115
        if len(non_bg) < 50:
            continue
        splits = np.nonzero(np.diff(non_bg) > 2)[0]
        prev = 0
        for s in list(splits) + [len(non_bg) - 1]:
            y1, y2 = int(non_bg[prev]), int(non_bg[s])
            prev = s + 1
            h = y2 - y1
            if 204 <= h <= 228:
                row_y1s.append(y1)
    if not row_y1s:
        return

    angles = (np.array(row_y1s, dtype=np.float64) % ROW_PITCH) * (2.0 * np.pi / ROW_PITCH)
    phase = np.arctan2(np.sin(angles).mean(), np.cos(angles).mean())
    if phase < 0:
        phase += 2.0 * np.pi
    base_y = int(round(phase * ROW_PITCH / (2.0 * np.pi)))

    y = base_y
    while y < 115:
        y += ROW_PITCH
    while y - ROW_PITCH >= 115:
        y -= ROW_PITCH
    while y + CARD_H <= 705:
        for col_idx, (x1, x2) in enumerate(achievements.CARD_COLUMNS):
            card = frame[y:y + CARD_H, x1:x2]
            c_dist = np.linalg.norm(card.astype(np.float32) - bg_arr, axis=2)
            if (c_dist < 12.0).mean() > 0.90:
                continue
            top_edge = frame[max(0, y - 6):max(1, y - 2), x1 + 30:x2 - 30]
            is_hovered = bool((np.linalg.norm(top_edge.astype(np.float32) - bg_arr, axis=2) > 20.0).mean() > 0.35)
            yield col_idx, card, is_hovered
        y += ROW_PITCH


def card_sharpness(card_bgr: np.ndarray) -> float:
    g = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def extract_cards(video_path: str):
    kept = []  # (col, card_bgr, thumb, is_hovered, sharp)
    for frame in achievements._read_frames(video_path):
        for col_idx, card, is_hovered in parse_frame_grid(frame):
            thumb = cv2.resize(cv2.cvtColor(card, cv2.COLOR_BGR2GRAY), (32, 20), interpolation=cv2.INTER_AREA)
            sharp = card_sharpness(card)
            dup_idx = None
            for i in range(len(kept) - 1, max(-1, len(kept) - 18), -1):
                if kept[i][0] != col_idx:
                    continue
                if float(cv2.absdiff(thumb, kept[i][2]).mean()) < 9.0:
                    dup_idx = i
                    break
            if dup_idx is not None:
                # Prefer unhovered, then sharper frame (eliminates scroll motion blur!).
                prev_hov, prev_sharp = kept[dup_idx][3], kept[dup_idx][4]
                if (prev_hov and not is_hovered) or (prev_hov == is_hovered and sharp > prev_sharp):
                    kept[dup_idx] = (col_idx, card, thumb, is_hovered, sharp)
            else:
                kept.append((col_idx, card, thumb, is_hovered, sharp))
    return [(c, card, hov, sharp) for c, card, _, hov, sharp in kept]


def extract_visual_patches(card_bgr: np.ndarray, max_tier: int):
    h, w = card_bgr.shape[:2]
    rx, ry = achievements.STAMP_SLOTS[max_tier][0]
    cx, cy = int(rx * w), int(ry * h)
    # Tight stamp icon crop (above date text at bottom of circle)
    half_x = max(16, int(w * 0.088))
    half_y = max(16, int(h * 0.145))
    y1, y2 = max(0, cy - half_y), min(h, cy + int(half_y * 0.72))
    x1, x2 = max(0, cx - half_x), min(w, cx + half_x)
    s_crop = cv2.resize(card_bgr[y1:y2, x1:x2], (32, 32), interpolation=cv2.INTER_AREA)

    # Top banner (0..10%) + bottom border (88..98%) — 100% text-free & tier-free
    top = cv2.resize(card_bgr[:max(4, int(h * 0.10)), int(w * 0.05):int(w * 0.95)], (32, 8), interpolation=cv2.INTER_AREA)
    bot = cv2.resize(card_bgr[int(h * 0.88):int(h * 0.98), int(w * 0.05):int(w * 0.95)], (32, 8), interpolation=cv2.INTER_AREA)
    bg_crop = np.vstack([top, bot])
    return s_crop, bg_crop


def main():
    cv2.setNumThreads(1)
    os.makedirs(OUT_DIR, exist_ok=True)
    ach_names, ach_tiers = achievements._get_achievement_db()
    ach_set = set(ach_names)
    ocr = catalog._get_nano_ocr()
    allowed = ocr.allowed_by_locale['en-us']

    vids = sorted(
        os.path.join(ACH_DIR, f)
        for f in os.listdir(ACH_DIR)
        if f.lower().endswith(('.mp4', '.mov'))
    )
    print(f'Harvesting v2 across {len(vids)} videos (241px grid parser)...', flush=True)

    stamp0_crops = defaultdict(list)
    card_bg_crops = defaultdict(list)
    eng_videos = 0
    non_eng_videos = []
    t0 = time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for idx, (vpath, cards_meta) in enumerate(zip(vids, ex.map(extract_cards, vids)), 1):
            if not cards_meta:
                continue
            valid = []
            rows = []
            for col_idx, card, is_hovered, sharp in cards_meta:
                row = achievements._prep_title_row(card)
                if row is not None:
                    valid.append((col_idx, card, is_hovered, sharp))
                    rows.append(row)
            if not rows:
                continue

            prepped, ink_ws = ocr.prep_rows(rows)
            raw_texts = []
            for start in range(0, len(rows), 64):
                end = min(len(rows), start + 64)
                max_w = int(ink_ws[start:end].max())
                w_b = min(384, max(128, ((max_w + 15) // 16) * 16))
                x_b = (prepped[start:end, None, :, :w_b].astype(np.float32) - 127.5) * (1.0 / 127.5)
                logits = ocr.sess.run(None, {'images': x_b})[0]
                raw_texts.extend(ocr.decode_masked(logits, allowed, lang='eng'))

            matched = []
            unmatched = 0
            for (col_idx, card, is_hovered, sharp), raw in zip(valid, raw_texts):
                m = achievements._match_title(raw, ach_names, ach_set)
                if m:
                    matched.append((m, col_idx, card, is_hovered, sharp))
                elif not (set(raw.strip()) <= {'?', '.', ' ', '-'}):
                    unmatched += 1

            total_seen = len(matched) + unmatched
            if not matched or (total_seen >= 6 and unmatched > max(5, int(0.45 * total_seen))):
                non_eng_videos.append(os.path.basename(vpath))
                continue

            eng_videos += 1
            for name, col_idx, card, is_hovered, sharp in matched:
                if is_hovered or sharp < 40.0:
                    continue
                if len(stamp0_crops[name]) < 35:
                    s_crop, bg_crop = extract_visual_patches(card, ach_tiers[name])
                    stamp0_crops[name].append(s_crop)
                    card_bg_crops[name].append(bg_crop)

            if idx % 50 == 0 or idx == len(vids):
                covered = sum(1 for n in ach_names if stamp0_crops.get(n))
                print(
                    f'  [{idx}/{len(vids)}] {time.perf_counter()-t0:.1f}s | eng={eng_videos} '
                    f'non_eng={len(non_eng_videos)} covered={covered}/{len(ach_names)}',
                    flush=True,
                )

    missing = [n for n in ach_names if not stamp0_crops.get(n)]
    low_cnt = [(n, len(stamp0_crops[n])) for n in ach_names if 0 < len(stamp0_crops.get(n, [])) < 5]
    covered = len(ach_names) - len(missing)

    print(f'\n=== HARVEST V2 RESULTS ===')
    print(f'English videos: {eng_videos}, Non-English: {len(non_eng_videos)}')
    print(f'Coverage: {covered}/{len(ach_names)} achievements!')
    print(f'Missing ({len(missing)}): {missing}')
    print(f'Low sample (<5): {low_cnt}')

    arrays = {}
    for i, n in enumerate(ach_names):
        if stamp0_crops.get(n):
            arrays[f's_{i}'] = np.median(np.stack(stamp0_crops[n], axis=0), axis=0).astype(np.uint8)
            arrays[f'b_{i}'] = np.median(np.stack(card_bg_crops[n], axis=0), axis=0).astype(np.uint8)
    np.savez_compressed(os.path.join(OUT_DIR, 'harvest_v2.npz'), **arrays)
    with open(os.path.join(OUT_DIR, 'harvest_v2_meta.json'), 'w', encoding='utf-8') as f:
        json.dump({'eng_videos': eng_videos, 'non_eng_videos': non_eng_videos, 'missing': missing,
                   'sample_counts': {n: len(stamp0_crops.get(n, [])) for n in ach_names}}, f, indent=2)
    print(f'Saved {len(arrays)//2} templates to {OUT_DIR}\\harvest_v2.npz', flush=True)


if __name__ == '__main__':
    main()
