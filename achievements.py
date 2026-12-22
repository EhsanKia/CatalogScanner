"""Zero-OCR, language-independent Nook Miles Achievements scanner.

Extracts cards using the fixed 241px vertical grid pitch (capturing cream, dark,
and periwinkle/blue cards), matches each card's Stamp #1 artwork + text-free
banner/border colors against median-stacked templates, and aligns the sequence
against the canonical 99-card in-game grid order via exact-slot-delta DP.
"""

from common import ScanMode, ScanResult, color_match, slice_720p, to_720p

import functools
import gzip
import json
import math
import os
from typing import Any, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy

# Periwinkle background and cream Nook Miles+ header (BGR).
BG_COLOR = (243, 207, 200)
TOP_COLOR = (220, 243, 251)

# Fixed 3-column horizontal bounds and vertical grid geometry at 720p.
CARD_COLUMNS: Tuple[Tuple[int, int], ...] = (
    (54, 418),
    (445, 809),
    (836, 1200),
)
CARD_H = 221
ROW_PITCH = 241

# Normalized (rx, ry) stamp centers inside a card for each max_tier (1..6).
STAMP_SLOTS: Dict[int, Tuple[Tuple[float, float], ...]] = {
    1: ((0.50, 0.66),),
    2: ((0.34, 0.66), (0.66, 0.66)),
    3: ((0.22, 0.68), (0.50, 0.68), (0.78, 0.68)),
    4: ((0.22, 0.78), (0.41, 0.54), (0.59, 0.78), (0.78, 0.54)),
    5: ((0.17, 0.76), (0.34, 0.53), (0.50, 0.76), (0.66, 0.53), (0.83, 0.76)),
    6: ((0.14, 0.77), (0.28, 0.54), (0.42, 0.77), (0.57, 0.54), (0.71, 0.77), (0.86, 0.54)),
}

# Achievements whose stamp slots can be unlocked out of order (Slot #1 may be blank
# while another slot is stamped, and/or seasonal slots use distinct colors and tilts):
#   tier 2: #71 (island name) Icons (Flag / Tune)
#   tier 4: #87 Fishing Tourney! (4 seasons), #88 Bug-Off! (4 months)
#   tier 6: #95 Golden Milestone (6 golden tools)
OUT_OF_ORDER_TIERS: Dict[int, Tuple[int, ...]] = {
    2: (71,),
    4: (87, 88),
    6: (95,),
}

# Normalized (rx, ry) background-only checkpoints between stamp circles for each
# out-of-order tier, used to verify the exact card slot layout without false positives.
ANTI_SLOTS: Dict[int, Tuple[Tuple[float, float], ...]] = {
    2: ((0.14, 0.56), (0.14, 0.80), (0.86, 0.56), (0.86, 0.80), (0.50, 0.50)),
    4: ((0.15, 0.52), (0.41, 0.82), (0.59, 0.48), (0.78, 0.82), (0.87, 0.76)),
    6: ((0.12, 0.48), (0.28, 0.86), (0.42, 0.48), (0.57, 0.86), (0.71, 0.48), (0.86, 0.86)),
}

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_ACHIEVEMENTS_PATH = os.path.join(_BASE_DIR, 'achievements', 'names.json')
_TEMPLATES_PATH = os.path.join(_BASE_DIR, 'achievements', 'templates.bin.gz')


@functools.lru_cache(maxsize=1)
def _get_achievement_db() -> Tuple[List[str], Dict[str, int]]:
    with open(_ACHIEVEMENTS_PATH, encoding='utf-8') as fp:
        data = json.load(fp)
    names = [row['name'] for row in data]
    tiers = {row['name']: int(row['tiers']) for row in data}
    return names, tiers


@functools.lru_cache(maxsize=1)
def _get_visual_atlas() -> Dict[str, Any]:
    names, tier_map = _get_achievement_db()
    n = len(names)
    tiers = [tier_map[name] for name in names]
    with gzip.open(_TEMPLATES_PATH, 'rb') as fp:
        raw = fp.read()
    s_bytes = n * 32 * 32 * 3
    b_bytes = n * 32 * 16 * 3
    assert len(raw) == s_bytes + b_bytes, f'Unexpected templates.bin.gz size: {len(raw)}'

    # Stored as RGB uint8 (shared byte-for-byte with browser achievements_db.bin.gz).
    s_arr = numpy.frombuffer(raw[:s_bytes], dtype=numpy.uint8).reshape(n, 32 * 32 * 3).astype(numpy.float32)
    b_arr = numpy.frombuffer(raw[s_bytes:], dtype=numpy.uint8).reshape(n, 32 * 16 * 3).astype(numpy.float32)
    s_zm = s_arr - s_arr.mean(axis=1, keepdims=True)
    s_unit = s_zm / numpy.maximum(1e-6, numpy.linalg.norm(s_zm, axis=1, keepdims=True))
    by_tier = {t: numpy.array([i for i in range(n) if tiers[i] == t], dtype=numpy.int32) for t in range(1, 7)}
    return {
        'names': names,
        'tiers': tiers,
        'tier_map': tier_map,
        's_arr': s_arr,
        's_unit': s_unit,
        'b_arr': b_arr,
        'by_tier': by_tier,
    }


def detect(frame: numpy.ndarray) -> bool:
    """Detects if a given frame is showing the Nook Miles Achievements phone app."""
    side_color = slice_720p(frame, 150, 160, -20, None).mean(axis=(0, 1))
    if not color_match(side_color, BG_COLOR, 20):
        return False
    top_color = slice_720p(frame, None, 20, -20, None).mean(axis=(0, 1))
    return bool(color_match(top_color, TOP_COLOR, 22))


def scan(video_file: str, locale: str = 'en-us') -> ScanResult:
    """Scans a video or screenshot of Nook Miles achievements and returns matched achievements + tier progress."""
    resolved_locale = 'en-us' if locale == 'auto' else locale
    rows = parse_video_rows(video_file)
    details, unmatched = match_achievement_rows(rows)
    items = [d['name'] for d in details]

    return ScanResult(
        mode=ScanMode.ACHIEVEMENTS,
        items=items,
        locale=resolved_locale,
        unmatched=unmatched,
        details=details,
    )


def _card_sharpness(gray: numpy.ndarray) -> float:
    dh = numpy.abs(numpy.diff(gray.astype(numpy.int16), axis=1)).mean()
    dv = numpy.abs(numpy.diff(gray.astype(numpy.int16), axis=0)).mean()
    return float(dh + dv)


def parse_video_rows(filename: str) -> List[Dict[str, Any]]:
    """Parses a video/image and returns deduplicated 3-column achievement rows in scroll order."""
    kept_rows: List[Dict[str, Any]] = []
    for frame in _read_frames(filename):
        for row_cards, row_hovs in _parse_frame_rows(frame):
            row_thumbs: List[Optional[numpy.ndarray]] = [None, None, None]
            row_sharps = [0.0, 0.0, 0.0]
            for ci in range(3):
                card = row_cards[ci]
                if card is None:
                    continue
                g = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
                # Use full-color 32x20 thumbnails + tighter threshold (7.0) so consecutive rows
                # of 1-stamp cards with different stamp colors aren't collapsed as duplicates.
                row_thumbs[ci] = cv2.resize(card, (32, 20), interpolation=cv2.INTER_AREA)
                row_sharps[ci] = _card_sharpness(g)

            dup_idx: Optional[int] = None
            for ri in range(len(kept_rows) - 1, max(-1, len(kept_rows) - 6), -1):
                diffs = [
                    float(cv2.absdiff(row_thumbs[ci], kept_rows[ri]['thumbs'][ci]).mean())
                    for ci in range(3)
                    if row_thumbs[ci] is not None and kept_rows[ri]['thumbs'][ci] is not None
                ]
                if diffs and (sum(diffs) / len(diffs)) < 7.0 and max(diffs) < 12.0:
                    dup_idx = ri
                    break

            if dup_idx is not None:
                kr = kept_rows[dup_idx]
                for ci in range(3):
                    if row_cards[ci] is None:
                        continue
                    if (
                        kr['cards'][ci] is None
                        or (kr['hovs'][ci] and not row_hovs[ci])
                        or (kr['hovs'][ci] == row_hovs[ci] and row_sharps[ci] > kr['sharps'][ci])
                    ):
                        kr['cards'][ci] = row_cards[ci]
                        kr['thumbs'][ci] = row_thumbs[ci]
                        kr['hovs'][ci] = row_hovs[ci]
                        kr['sharps'][ci] = row_sharps[ci]
            else:
                kept_rows.append({
                    'cards': row_cards,
                    'thumbs': row_thumbs,
                    'hovs': row_hovs,
                    'sharps': row_sharps,
                })

    assert kept_rows, 'No Nook Miles achievements found, invalid video?'
    return kept_rows


def parse_video(filename: str) -> List[numpy.ndarray]:
    """Legacy flat card list helper (returns all non-empty cards from parse_video_rows)."""
    cards: List[numpy.ndarray] = []
    for row in parse_video_rows(filename):
        for c in row['cards']:
            if c is not None:
                cards.append(c)
    assert cards, 'No Nook Miles achievements found, invalid video?'
    return cards


def _count_filled_stamps_raw(card: numpy.ndarray, max_tier: int) -> int:
    """Counts filled (colored/dated) stamp slots (0..max_tier) vs blank cream circles."""
    slots = STAMP_SLOTS.get(max_tier)
    if not slots:
        return 1
    h, w = card.shape[:2]
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)
    # Use 0.09 radius so stamps with pale/white centers (e.g. shovel blade on Rock-Splitting
    # Champ) still capture surrounding dark stamp ink while staying inside blank cream circles.
    half = max(10, int(min(w, h) * 0.09))

    filled = 0
    for rx, ry in slots:
        cx, cy = int(rx * w), int(ry * h)
        y1, y2 = max(0, cy - half), min(h, cy + half)
        x1, x2 = max(0, cx - half), min(w, cx + half)
        patch_g = gray[y1:y2, x1:x2]
        patch_s = hsv[y1:y2, x1:x2, 1]
        if patch_g.size == 0:
            continue
        p10_gray = float(numpy.percentile(patch_g, 10))
        mean_sat = float(patch_s.mean())
        if p10_gray < 195.0 or mean_sat > 35.0:
            filled += 1
    return min(max_tier, filled)


def count_filled_stamps(card: numpy.ndarray, max_tier: int) -> int:
    """Counts filled (colored/dated) stamp slots vs blank cream-white circles on an achievement card."""
    return max(1, _count_filled_stamps_raw(card, max_tier))


def _score_card_all(card_bgr: numpy.ndarray, atlas: Dict[str, Any]) -> Optional[numpy.ndarray]:
    """Scores a BGR achievement card against all 99 RGB templates (Stamp #1 NCC+L1 + banner/border L1)."""
    card_rgb = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2RGB)
    h, w = card_rgb.shape[:2]
    n = len(atlas['names'])

    top = cv2.resize(
        card_rgb[:max(4, int(h * 0.10)), int(w * 0.05):int(w * 0.95)],
        (32, 8),
        interpolation=cv2.INTER_AREA,
    )
    bot = cv2.resize(
        card_rgb[int(h * 0.88):int(h * 0.98), int(w * 0.05):int(w * 0.95)],
        (32, 8),
        interpolation=cv2.INTER_AREA,
    )
    b_vec = numpy.vstack([top, bot]).astype(numpy.float32).ravel()
    l1_b_all = numpy.abs(atlas['b_arr'] - b_vec).mean(axis=1)

    scores = numpy.full(n, -2.0, dtype=numpy.float32)
    any_ink = False
    half_x = max(16, int(w * 0.088))
    half_y = max(16, int(h * 0.145))
    gray = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2HSV)
    half_fill = max(10, int(min(w, h) * 0.09))

    def _slot_is_filled(rx: float, ry: float) -> bool:
        cx, cy = int(rx * w), int(ry * h)
        y1, y2 = max(0, cy - half_fill), min(h, cy + half_fill)
        x1, x2 = max(0, cx - half_fill), min(w, cx + half_fill)
        if y2 <= y1 or x2 <= x1:
            return False
        return float(numpy.percentile(gray[y1:y2, x1:x2], 10)) < 195.0 or float(hsv[y1:y2, x1:x2, 1].mean()) > 35.0

    for t, idxs in atlas['by_tier'].items():
        if len(idxs) == 0:
            continue
        # Reject 0-stamp cards (e.g. unachieved Icons 0/2 or Roost 0/5 with blank cream circles).
        check_slots = STAMP_SLOTS[t] if t in OUT_OF_ORDER_TIERS else (STAMP_SLOTS[t][0],)
        if not any(_slot_is_filled(rx, ry) for rx, ry in check_slots):
            continue
        rx, ry = STAMP_SLOTS[t][0]
        cx, cy = int(rx * w), int(ry * h)
        y1, y2 = max(0, cy - half_y), min(h, cy + int(half_y * 0.72))
        x1, x2 = max(0, cx - half_x), min(w, cx + half_x)
        if y2 <= y1 or x2 <= x1:
            continue
        s_vec = cv2.resize(card_rgb[y1:y2, x1:x2], (32, 32), interpolation=cv2.INTER_AREA).astype(numpy.float32).ravel()
        s_zm = s_vec - s_vec.mean()
        nrm = float(numpy.linalg.norm(s_zm))
        if nrm < 80.0:
            continue
        any_ink = True
        ncc = atlas['s_unit'][idxs] @ (s_zm / nrm)
        l1_s = numpy.abs(atlas['s_arr'][idxs] - s_vec).mean(axis=1)
        scores[idxs] = ncc - 0.012 * l1_s - 0.015 * l1_b_all[idxs]

    # Layout + banner scoring for out-of-order stamp achievements (#71, #87, #88, #95)
    # where Slot #1 may be blank or seasonal stamps have distinct colors/angles.
    if any(
        min(float(l1_b_all[idx]) for idx in cand_idxs) <= 18.0
        for cand_idxs in OUT_OF_ORDER_TIERS.values()
    ):
        m_l = card_rgb[int(h * 0.44):int(h * 0.86), int(w * 0.035):int(w * 0.075)].reshape(-1, 3)
        m_r = card_rgb[int(h * 0.44):int(h * 0.86), int(w * 0.925):int(w * 0.965)].reshape(-1, 3)
        bg_med = numpy.median(numpy.vstack([m_l, m_r]), axis=0).astype(numpy.float32)
        half_s = max(9, int(min(w, h) * 0.055))
        half_a = max(6, int(min(w, h) * 0.035))

        for t, cand_idxs in OUT_OF_ORDER_TIERS.items():
            if min(float(l1_b_all[idx]) for idx in cand_idxs) > 18.0:
                continue
            filled = 0
            min_sd = 1e9
            for rx, ry in STAMP_SLOTS[t]:
                cx, cy = int(rx * w), int(ry * h)
                y1, y2 = max(0, cy - half_s), min(h, cy + half_s)
                x1, x2 = max(0, cx - half_s), min(w, cx + half_s)
                if y2 <= y1 or x2 <= x1:
                    min_sd = 0.0
                    break
                patch = card_rgb[y1:y2, x1:x2].astype(numpy.float32)
                d = float(numpy.linalg.norm(patch - bg_med, axis=2).mean())
                if d < min_sd:
                    min_sd = d
                p10_g = float(numpy.percentile(gray[y1:y2, x1:x2], 10))
                mean_s = float(hsv[y1:y2, x1:x2, 1].mean())
                if p10_g < 195.0 or mean_s > 35.0:
                    filled += 1
            if filled < 1 or min_sd < 35.0:
                continue
            a_sum = 0.0
            a_slots = ANTI_SLOTS[t]
            for rx, ry in a_slots:
                cx, cy = int(rx * w), int(ry * h)
                y1, y2 = max(0, cy - half_a), min(h, cy + half_a)
                x1, x2 = max(0, cx - half_a), min(w, cx + half_a)
                patch = card_rgb[y1:y2, x1:x2].astype(numpy.float32)
                a_sum += float(numpy.linalg.norm(patch - bg_med, axis=2).mean())
            mean_ad = a_sum / len(a_slots)
            if mean_ad > 24.0 or min_sd < 2.2 * mean_ad:
                continue
            any_ink = True
            for idx in cand_idxs:
                layout_sc = 0.85 - 0.025 * float(l1_b_all[idx]) - 0.008 * mean_ad
                if layout_sc > scores[idx]:
                    scores[idx] = layout_sc

    return scores if any_ink else None


def _align_flat_cards(
    flat_cards: List[Tuple[int, numpy.ndarray, bool]],
    atlas: Dict[str, Any],
) -> Tuple[float, List[Optional[int]]]:
    """Exact-slot-delta DP aligning observed cards monotonically to canonical 0..98 order."""
    m = len(flat_cards)
    n = len(atlas['names'])
    if m == 0:
        return 0.0, []

    score_mat = [_score_card_all(c[1], atlas) for c in flat_cards]
    slots = [c[0] for c in flat_cards]
    hovs = [c[2] for c in flat_cards]

    neg = -1e9
    best_chain = numpy.full((m, n), neg, dtype=numpy.float64)
    prev_k_arr = numpy.full((m, n), -1, dtype=numpy.int32)
    prev_a_arr = numpy.full((m, n), -1, dtype=numpy.int32)
    idx_n = numpy.arange(n, dtype=numpy.int32)

    for k in range(m):
        sc = score_mat[k]
        if sc is None:
            continue
        skip_cost = -0.10 if hovs[k] else 0.22
        sc_adj = sc.astype(numpy.float64) - skip_cost
        best_chain[k] = numpy.maximum(best_chain[k], sc_adj)

        for pk in range(max(0, k - 16), k):
            ds = slots[k] - slots[pk]
            if ds <= 0:
                continue
            prev_row = best_chain[pk]
            # Vectorized transition: allow larger column-preserving forward jumps
            # when sparse unlocked grids collapse consecutive all-locked rows.
            diff = idx_n[:, None] - idx_n[None, :]
            same_col_skip = (diff > ds) & (((diff - ds) % 3) == 0)
            valid = (diff >= 1) & ((diff < ds + 14) | same_col_skip) & (prev_row[None, :] > neg / 2)
            if not valid.any():
                continue
            fwd_pen = numpy.where(
                same_col_skip,
                numpy.maximum(-0.45, -0.06 * (diff - ds)),
                -0.14 * (diff - ds),
            )
            trans = numpy.where(
                diff == ds,
                0.65,
                numpy.where(diff > ds, fwd_pen, -0.25 * (ds - diff)),
            )
            cand_mat = numpy.where(valid, prev_row[None, :] + trans, neg)
            best_pa = numpy.argmax(cand_mat, axis=1)
            best_val = cand_mat[idx_n, best_pa] + sc_adj
            improved = (cand_mat[idx_n, best_pa] > neg / 2) & (best_val > best_chain[k])
            if improved.any():
                best_chain[k, improved] = best_val[improved]
                prev_k_arr[k, improved] = pk
                prev_a_arr[k, improved] = best_pa[improved]

    flat_best = int(numpy.argmax(best_chain))
    bk, ba = divmod(flat_best, n)
    best_total = float(best_chain[bk, ba])
    assigned: List[Optional[int]] = [None] * m
    if best_total <= 0.0:
        return 0.0, assigned

    k, a = bk, ba
    while k >= 0 and a >= 0:
        assigned[k] = a
        pk, pa = int(prev_k_arr[k, a]), int(prev_a_arr[k, a])
        k, a = pk, pa
    return best_total, assigned


def match_achievement_rows(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Matches 3-column achievement rows visually + by grid order and counts stamp tiers."""
    atlas = _get_visual_atlas()

    def _flatten(row_list: List[Dict[str, Any]]) -> List[Tuple[int, numpy.ndarray, bool]]:
        out = []
        for ri, kr in enumerate(row_list):
            for ci in range(3):
                c = kr['cards'][ci]
                if c is not None:
                    out.append((ri * 3 + ci, c, bool(kr['hovs'][ci])))
        return out

    flat_fwd = _flatten(rows)
    best_score, assigned = _align_flat_cards(flat_fwd, atlas)
    chosen_flat = flat_fwd

    # Also support bottom-to-top scrolling videos by checking reversed row order.
    if len(rows) >= 4:
        flat_rev = _flatten(list(reversed(rows)))
        rev_score, rev_assigned = _align_flat_cards(flat_rev, atlas)
        if rev_score > best_score + 0.5:
            best_score, assigned = rev_score, rev_assigned
            chosen_flat = flat_rev

    best_tiers: Dict[str, int] = {}
    for (_, card, _), ach_idx in zip(chosen_flat, assigned):
        if ach_idx is None:
            continue
        name = atlas['names'][ach_idx]
        max_tier = atlas['tiers'][ach_idx]
        tier = _count_filled_stamps_raw(card, max_tier)
        if tier == 0:
            continue
        if name not in best_tiers or tier > best_tiers[name]:
            best_tiers[name] = tier

    details = [
        {'name': name, 'tier': tier, 'max_tier': atlas['tier_map'][name]}
        for name, tier in sorted(best_tiers.items())
    ]
    if not details:
        raise AssertionError('Failed to match achievements — no unlocked Nook Miles cards recognized.')
    return details, []


def match_achievements(
    cards: List[numpy.ndarray],
    locale: str = 'en-us',
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Backwards-compatible entry point accepting a flat list of BGR card crops."""
    del locale
    atlas = _get_visual_atlas()
    best_tiers: Dict[str, int] = {}
    for card in cards:
        sc = _score_card_all(card, atlas)
        if sc is None:
            continue
        order = numpy.argsort(sc)[::-1]
        best_i = int(order[0])
        s1 = float(sc[best_i])
        s2 = float(sc[int(order[1])]) if len(order) > 1 else -2.0
        if s1 >= 0.45 or (s1 >= 0.30 and s1 - s2 >= 0.12):
            name = atlas['names'][best_i]
            max_tier = atlas['tiers'][best_i]
            tier = _count_filled_stamps_raw(card, max_tier)
            if tier == 0:
                continue
            if name not in best_tiers or tier > best_tiers[name]:
                best_tiers[name] = tier

    details = [
        {'name': name, 'tier': tier, 'max_tier': atlas['tier_map'][name]}
        for name, tier in sorted(best_tiers.items())
    ]
    if not details:
        raise AssertionError('Failed to match achievements — no unlocked Nook Miles cards recognized.')
    return details, []


def _read_frames(filename: str) -> Iterator[numpy.ndarray]:
    """Yields 720p-normalized frames showing Nook Miles Achievements."""
    cap = cv2.VideoCapture(filename)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_step = max(2, round(fps / 15.0)) if fps >= 45.0 else 2
    seen_valid = False
    try:
        while True:
            if seen_valid and frame_step > 1:
                eof = False
                for _ in range(frame_step - 1):
                    if not cap.grab():
                        eof = True
                        break
                if eof:
                    break
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if not detect(frame):
                continue
            seen_valid = True
            yield to_720p(frame)
    finally:
        cap.release()


def _parse_frame_rows(
    frame: numpy.ndarray,
) -> Iterator[Tuple[List[Optional[numpy.ndarray]], List[bool]]]:
    """Extracts 3-column achievement rows using the fixed 241px vertical grid pitch."""
    bg_arr = numpy.array(BG_COLOR, dtype=numpy.float32)
    row_y1s: List[int] = []
    for x1, x2 in CARD_COLUMNS:
        col = frame[115:700, x1:x2]
        dist = numpy.linalg.norm(col.astype(numpy.float32) - bg_arr, axis=2)
        bg_row = (dist < 16.0).mean(axis=1) > 0.82
        non_bg = numpy.nonzero(~bg_row)[0] + 115
        if len(non_bg) < 50:
            continue
        splits = numpy.nonzero(numpy.diff(non_bg) > 2)[0]
        prev = 0
        for s in list(splits) + [len(non_bg) - 1]:
            y1, y2 = int(non_bg[prev]), int(non_bg[s])
            prev = s + 1
            if 204 <= (y2 - y1) <= 228:
                row_y1s.append(y1)
    if not row_y1s:
        return

    angles = (numpy.array(row_y1s, dtype=numpy.float64) % ROW_PITCH) * (2.0 * math.pi / ROW_PITCH)
    phase = math.atan2(float(numpy.sin(angles).mean()), float(numpy.cos(angles).mean()))
    if phase < 0.0:
        phase += 2.0 * math.pi
    base_y = int(round(phase * ROW_PITCH / (2.0 * math.pi)))

    y = base_y
    while y < 115:
        y += ROW_PITCH
    while y - ROW_PITCH >= 115:
        y -= ROW_PITCH

    while y + CARD_H <= 705:
        row_cards: List[Optional[numpy.ndarray]] = [None, None, None]
        row_hovs = [False, False, False]
        any_card = False
        for col_idx, (x1, x2) in enumerate(CARD_COLUMNS):
            card = frame[y:y + CARD_H, x1:x2]
            c_dist = numpy.linalg.norm(card.astype(numpy.float32) - bg_arr, axis=2)
            if (c_dist < 12.0).mean() > 0.90:
                continue
            any_card = True
            top_edge = frame[max(0, y - 6):max(1, y - 2), x1 + 30:x2 - 30]
            hov = bool((numpy.linalg.norm(top_edge.astype(numpy.float32) - bg_arr, axis=2) > 20.0).mean() > 0.35)
            row_cards[col_idx] = card
            row_hovs[col_idx] = hov
        if any_card:
            yield row_cards, row_hovs
        y += ROW_PITCH
