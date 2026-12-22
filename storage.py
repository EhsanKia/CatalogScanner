from common import ScanMode, ScanResult, circular_phase, color_match, crop_720p_roi, slice_720p

import base64
import collections
import functools
import gzip
import json
import logging
import os

import cv2
import numpy

from typing import Any, Dict, Iterator, List, Optional, Tuple

# The expected color for the video background (BGR).
BG_COLOR = (69, 198, 246)

# The center color for an empty storage slot (BGR).
BLANK_COLOR = (192, 230, 242)

# The solid cream background color of the storage grid (BGR).
CREAM_BG_COLOR = numpy.array((221.0, 243.0, 245.0), dtype=numpy.float32)

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_STORAGE_ONNX_PATH = os.path.join(_BASE_DIR, 'models', 'acnh_storage_fp16.onnx')
_STORAGE_DB_PATH = os.path.join(_BASE_DIR, 'models', 'acnh_storage_db.npz')
_STORAGE_META_PATH = os.path.join(_BASE_DIR, 'models', 'acnh_storage_meta.json.gz')
_IMG_SIZE = 80
_BATCH_SIZE = 64
MIN_MATCH_SIM = 0.60


def _available_cpus() -> int:
    """Returns usable CPU count, respecting Linux cgroup/affinity limits when available."""
    if hasattr(os, 'sched_getaffinity'):
        return max(1, len(os.sched_getaffinity(0)))  # type: ignore[attr-defined]
    return os.cpu_count() or 2


class _StorageEmbedEngine:
    """Visual embedding matcher for ACNH 3.0 Home Storage icons + variations."""

    def __init__(self, onnx_path: str, db_path: str, meta_path: str) -> None:
        import onnxruntime as ort

        with gzip.open(meta_path, 'rb') as fp:
            meta = json.loads(fp.read().decode('utf-8'))
        self.names: List[str] = meta['names']
        self.rows: List[List[Any]] = meta['rows']
        self.locales: Dict[str, List[str]] = meta['locales']
        self.max_stack: Dict[int, int] = {int(k): int(v) for k, v in meta.get('max_stack', {}).items()}
        digits_b64 = meta.get('stack_digits')
        if digits_b64:
            raw_digits = numpy.frombuffer(base64.b64decode(digits_b64), dtype=numpy.uint8).reshape(10, 18 * 12)
            self.digit_f32: Optional[numpy.ndarray] = raw_digits.astype(numpy.float32)
            d_zm = self.digit_f32 - self.digit_f32.mean(axis=1, keepdims=True)
            self.digit_unit: Optional[numpy.ndarray] = d_zm / numpy.maximum(
                1e-6, numpy.linalg.norm(d_zm, axis=1, keepdims=True)
            )
        else:
            self.digit_f32 = None
            self.digit_unit = None

        db_int8 = numpy.load(db_path)['embs']
        db_f32 = db_int8.astype(numpy.float32) * (1.0 / 127.0)
        norms = numpy.linalg.norm(db_f32, axis=-1, keepdims=True).clip(min=1e-6)
        self.db_embs: numpy.ndarray = numpy.ascontiguousarray(db_f32 / norms)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(4, _available_cpus())
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = True
        opts.log_severity_level = 3
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=['CPUExecutionProvider'])
        self.sess.run(None, {'images': numpy.zeros((2, 3, _IMG_SIZE, _IMG_SIZE), dtype=numpy.float32)})

    def translate_name_id(self, name_id: int, locale: str) -> str:
        loc_table = self.locales.get(locale)
        if loc_table is not None:
            return loc_table[name_id]
        return self.names[name_id]

    def embed_tiles(self, item_images: List[numpy.ndarray]) -> numpy.ndarray:
        n = len(item_images)
        x = numpy.empty((n, 3, _IMG_SIZE, _IMG_SIZE), dtype=numpy.float32)
        for i, tile in enumerate(item_images):
            resized = cv2.resize(tile, (_IMG_SIZE, _IMG_SIZE), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            x[i] = (rgb.transpose(2, 0, 1).astype(numpy.float32) * (1.0 / 255.0) - 0.5) * 2.0

        out = numpy.empty((n, self.db_embs.shape[1]), dtype=numpy.float32)
        for start in range(0, n, _BATCH_SIZE):
            out[start:start + _BATCH_SIZE] = self.sess.run(None, {'images': x[start:start + _BATCH_SIZE]})[0]
        return out

    def _match_digit_slot(
        self,
        gray_tile: numpy.ndarray,
        cx: int,
        cy: int,
        allowed_digits: range,
    ) -> Tuple[int, float, float]:
        assert self.digit_f32 is not None and self.digit_unit is not None
        best_d, best_ncc, best_l1 = -1, -1.0, 999.0
        for dy in (-1, 0, 1):
            y0 = cy - 9 + dy
            for dx in (-1, 0, 1):
                x0 = cx - 6 + dx
                patch = gray_tile[y0:y0 + 18, x0:x0 + 12].reshape(-1).astype(numpy.float32)
                p_zm = patch - patch.mean()
                nrm = float(numpy.linalg.norm(p_zm))
                if nrm < 120.0:
                    continue
                p_unit = p_zm / nrm
                for d in allowed_digits:
                    ncc = float(numpy.dot(self.digit_unit[d], p_unit))
                    if ncc > best_ncc:
                        l1 = float(numpy.abs(self.digit_f32[d] - patch).mean())
                        if l1 < 38.0:
                            best_ncc = ncc
                            best_l1 = l1
                            best_d = d
        return best_d, best_ncc, best_l1

    def read_stack_count(self, tile: numpy.ndarray, name_id: int) -> int:
        """Reads the 2..99 stack quantity badge from a stackable item tile, defaulting to 1."""
        max_stack = self.max_stack.get(name_id, 1)
        if max_stack <= 1 or self.digit_f32 is None or self.digit_unit is None:
            return 1
        gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
        if max_stack >= 10:
            max_tens = min(9, max_stack // 10)
            d1, n1, l1 = self._match_digit_slot(gray, 65, 74, range(1, max_tens + 1))
            d2, n2, l2 = self._match_digit_slot(gray, 79, 74, range(0, 10))
            if d1 >= 1 and d2 >= 0 and n1 >= 0.78 and n2 >= 0.78 and l1 < 35.0 and l2 < 35.0:
                val = d1 * 10 + d2
                if 10 <= val <= max_stack:
                    return val
        d0, n0, l0 = self._match_digit_slot(gray, 72, 74, range(2, min(9, max_stack) + 1))
        if d0 >= 2 and n0 >= 0.80 and l0 < 32.0:
            return d0
        return 1

    def match_icons(
        self,
        item_images: List[numpy.ndarray],
        locale: str = 'en-us',
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Matches storage tile crops against all 25.6k ACNH 3.0 icons, returning (details, unmatched)."""
        if not item_images:
            return [], []

        resolved_locale = 'en-us' if locale == 'auto' else locale
        embs = self.embed_tiles(item_images)
        sims = embs @ self.db_embs.T
        best_indices = sims.argmax(axis=-1)
        best_sims = sims[numpy.arange(len(item_images)), best_indices]

        # Retry unmatched tiles that carry a top-right customization badge (pink pencil / orange pattern)
        # by masking the badge with the cream background color.
        retry_indices = [
            i for i, tile in enumerate(item_images)
            if float(best_sims[i]) < MIN_MATCH_SIM and _has_custom_badge(tile)
        ]
        if retry_indices:
            cream_u8 = CREAM_BG_COLOR.astype(numpy.uint8)
            masked_tiles = []
            for i in retry_indices:
                masked = item_images[i].copy()
                masked[0:36, 64:100] = cream_u8
                masked_tiles.append(masked)
            retry_embs = self.embed_tiles(masked_tiles)
            retry_sims = retry_embs @ self.db_embs.T
            retry_best_idx = retry_sims.argmax(axis=-1)
            retry_best_sim = retry_sims[numpy.arange(len(masked_tiles)), retry_best_idx]
            for k, orig_i in enumerate(retry_indices):
                if float(retry_best_sim[k]) > float(best_sims[orig_i]):
                    best_sims[orig_i] = retry_best_sim[k]
                    best_indices[orig_i] = retry_best_idx[k]

        counts: collections.Counter[Tuple[int, str, str]] = collections.Counter()
        unmatched: List[str] = []
        for tile, idx, sim in zip(item_images, best_indices.tolist(), best_sims.tolist()):
            name_id, variant, pattern = self.rows[idx]
            if sim < MIN_MATCH_SIM:
                if _has_top_tooltip(tile):
                    continue
                closest = self.translate_name_id(name_id, resolved_locale)
                logging.warning('Rejected storage tile with cosine similarity %.3f (closest: %s)', sim, closest)
                unmatched.append(f'{closest}?s={sim:.2f}')
                continue
            counts[(name_id, variant, pattern)] += self.read_stack_count(tile, name_id)

        details: List[Dict[str, Any]] = []
        for (name_id, variant, pattern), cnt in counts.items():
            details.append({
                'name': self.translate_name_id(name_id, resolved_locale),
                'variant': variant,
                'pattern': pattern,
                'count': cnt,
            })
        details.sort(key=lambda d: (d['name'], d['variant'], d['pattern']))
        return details, unmatched


@functools.lru_cache(maxsize=1)
def _get_storage_engine() -> _StorageEmbedEngine:
    return _StorageEmbedEngine(_STORAGE_ONNX_PATH, _STORAGE_DB_PATH, _STORAGE_META_PATH)


def detect(frame: numpy.ndarray) -> bool:
    """Detects if a given frame is showing the storage items."""
    color = slice_720p(frame, 0, 20, 1100, 1150).mean(axis=(0, 1))
    return color_match(color, BG_COLOR, 26)


def scan(video_file: str, locale: str = 'en-us') -> ScanResult:
    """Scans a video of scrolling through storage and returns all items found."""
    resolved_locale = 'en-us' if locale == 'auto' else locale
    item_images = parse_video(video_file)
    details, unmatched = match_items(item_images, locale=resolved_locale)
    items = sorted({d['name'] for d in details})

    return ScanResult(
        mode=ScanMode.STORAGE,
        items=items,
        locale=resolved_locale,
        unmatched=unmatched,
        details=details,
    )


def _scrollbar_center(frame: numpy.ndarray) -> Optional[float]:
    """Returns the 720p vertical center of the yellow Home Storage scrollbar thumb, or None."""
    sb_strip = slice_720p(frame, 170, 620, 1222, 1234)
    if sb_strip.size == 0:
        return None
    ty = numpy.nonzero(sb_strip[:, :, 0].mean(axis=1) < 130.0)[0]
    if len(ty) < 5:
        return None
    # Isolate the largest contiguous run (allowing <= 2px gaps) so stray dark pixels at the
    # very top/bottom edge of the track (e.g. y=449 after 1080p->720p resize) never skew the center.
    splits = numpy.nonzero(numpy.diff(ty) > 3)[0]
    best_run = ty
    if len(splits) > 0:
        starts = [0] + [int(s) + 1 for s in splits]
        ends = [int(s) + 1 for s in splits] + [len(ty)]
        best_run = max((ty[a:b] for a, b in zip(starts, ends)), key=len)
    if len(best_run) < 5:
        return None
    # Scale back to 720p coordinate space (0..450) when source isn't 720p.
    return float(best_run.mean()) * (450.0 / float(sb_strip.shape[0]))


def _is_uniform_row(row: List[numpy.ndarray]) -> bool:
    """Returns True when all 8 tiles in a row are visually identical (e.g. stacked NMTs/fruit)."""
    if len(row) < 2:
        return False
    first = row[0]
    for tile in row[1:]:
        if float(cv2.absdiff(first, tile).mean()) >= 12.0:
            return False
    return True


def _calibrate_sb_per_row(
    segment: List[Tuple[Optional[float], List[Tuple[int, List[numpy.ndarray]]]]],
) -> float:
    """Estimates scrollbar px moved per grid row within a single storage tab segment."""
    estimates: List[float] = []
    n = len(segment)
    for i in range(n):
        sb_i, rows_i = segment[i]
        if sb_i is None:
            continue
        for lag in (1, 2, 3):
            if i + lag >= n:
                break
            sb_j, rows_j = segment[i + lag]
            if sb_j is None:
                continue
            dsb = sb_j - sb_i
            if abs(dsb) < 2.0 or abs(dsb) > 60.0:
                continue
            for yi, ti in rows_i:
                if _is_uniform_row(ti):
                    continue
                ci = cv2.hconcat(ti)
                for yj, tj in rows_j:
                    dy_px = yi - yj
                    if abs(dy_px) < 95 or (dsb * dy_px) <= 0:
                        continue
                    if float(cv2.absdiff(ci, cv2.hconcat(tj)).mean()) < 10.0:
                        estimates.append(dsb / (dy_px / 127.0))
    if len(estimates) >= 2:
        return float(numpy.median(estimates))

    # Fallback for 100%-uniform storage tabs (e.g. an entire tab filled with one item):
    # unwrap consecutive row phase mod 127px against scrollbar movement to calibrate sb_per_row.
    tot_dsb = 0.0
    tot_dphi = 0.0
    n_steps = 0
    for i in range(n - 1):
        sb1, r1 = segment[i]
        sb2, r2 = segment[i + 1]
        if sb1 is None or sb2 is None or not r1 or not r2:
            continue
        dsb = sb2 - sb1
        if abs(dsb) < 0.5 or abs(dsb) > 45.0:
            continue
        p1 = r1[0][0] % 127
        p2 = r2[0][0] % 127
        dphi = ((p1 - p2) % 127) if dsb > 0 else ((p2 - p1) % 127)
        if dphi < 5 or dphi > 118:
            continue
        tot_dsb += abs(dsb)
        tot_dphi += float(dphi)
        n_steps += 1
    if n_steps >= 3 and tot_dphi >= 127.0:
        return tot_dsb / (tot_dphi / 127.0)
    return 0.0


def parse_video(filename: str) -> List[numpy.ndarray]:
    """Parses a whole video and returns images for all storage items found."""
    segments: List[List[Tuple[Optional[float], List[Tuple[int, List[numpy.ndarray]]]]]] = []
    cur_seg: List[Tuple[Optional[float], List[Tuple[int, List[numpy.ndarray]]]]] = []
    prev_sb: Optional[float] = None

    for frame, sb in _read_frames_with_scrollbar(filename):
        rows_with_y = list(_parse_frame_with_y(frame))
        if not rows_with_y:
            continue
        if prev_sb is not None and sb is not None and ((sb - prev_sb) < -25.0 or abs(sb - prev_sb) > 80.0):
            if cur_seg:
                segments.append(cur_seg)
                cur_seg = []
        cur_seg.append((sb, rows_with_y))
        if sb is not None:
            prev_sb = sb
    if cur_seg:
        segments.append(cur_seg)

    all_rows: List[numpy.ndarray] = []
    for seg in segments:
        sb_per_row = _calibrate_sb_per_row(seg)
        seg_rows: List[numpy.ndarray] = []
        seg_row_sbs: List[Optional[float]] = []
        for sb, rows_with_y in seg:
            for y, new_row in rows_with_y:
                row_sb = (sb + (y / 127.0) * sb_per_row) if (sb is not None and sb_per_row > 0.0) else None
                if _is_duplicate_row(seg_rows, new_row, row_sb=row_sb, row_sbs=seg_row_sbs, sb_per_row=sb_per_row):
                    continue  # Skip non-moving frames
                seg_rows.extend(new_row)
                seg_row_sbs.append(row_sb)
        all_rows.extend(seg_rows)

    icons = _remove_blanks(all_rows)
    assert icons, 'No storage items found, invalid video?'
    return icons


def match_items(
    item_images: List[numpy.ndarray],
    locale: str = 'en-us',
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Matches icons against the ACNH 3.0 storage icon database, returning (details, unmatched)."""
    return _get_storage_engine().match_icons(item_images, locale=locale)


def translate_names(item_names: List[str], locale: str) -> List[str]:
    """Translates a list of canonical English storage item names to the given locale."""
    if locale in ('en-us', 'auto'):
        return item_names
    engine = _get_storage_engine()
    loc_table = engine.locales.get(locale)
    if loc_table is None:
        return item_names
    name_to_id = {n: i for i, n in enumerate(engine.names)}
    return [loc_table[name_to_id[n]] if n in name_to_id else n for n in item_names]


def _read_frames_with_scrollbar(filename: str) -> Iterator[Tuple[numpy.ndarray, Optional[float]]]:
    """Parses frames of the given video and yields (720p storage grid ROI, scrollbar thumb y)."""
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
            # Crop the region containing storage items at 720p-normalized coordinates.
            yield crop_720p_roi(frame, 150, 675, 112, 1168), _scrollbar_center(frame)
    finally:
        cap.release()


def _read_frames(filename: str) -> Iterator[numpy.ndarray]:
    """Parses frames of the given video and yields the 720p-normalized storage grid region."""
    for roi, _ in _read_frames_with_scrollbar(filename):
        yield roi


def _parse_frame_with_y(frame: numpy.ndarray) -> Iterator[Tuple[int, List[numpy.ndarray]]]:
    """Parses an individual frame and yields (row_y, 8x 100x100 item tiles)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    x_positions = list(range(0, 1056, 132))

    cols = []
    for x in x_positions[1:]:
        empty_col = gray[:, x - 10:x + 10]
        if empty_col.min() < 200:
            continue  # Skip columns with occlusions
        cols.append(empty_col)

    if not cols:
        return

    hcat = cv2.hconcat(cols)
    # Threshold relative to the frame's cream median (241 -> 236 on native clips)
    # so brighter/darker re-encoded videos still locate horizontal row separators.
    col_median = int(round(float(numpy.median(hcat))))
    sep_thresh = min(246, max(210, col_median - 5))
    thresh = cv2.threshold(hcat, sep_thresh, 255, 0)[1]
    separators = list(numpy.nonzero(thresh.mean(axis=1) < 240)[0])
    # Require at least 3 separator pixels so a single noisy top-border row
    # during fast scrolling cannot produce a misaligned grid phase.
    if len(separators) < 3:
        return

    # Normalize row lines using circular mean modulo row height (127px).
    centroid = round(circular_phase(separators, 127.0))
    y_positions = list(range(centroid, 525, 127))

    for y in y_positions:
        if y + 113 > frame.shape[0]:
            continue  # Tile crop extends past the bottom of the frame.
        # Skip row when teal tooltip overlaps the inter-row gap below the tile crop.
        tip_y1 = y + 116
        tip_y2 = min(frame.shape[0], y + 127)
        if tip_y2 > tip_y1:
            tooltip = cv2.inRange(frame[tip_y1:tip_y2, :], (135, 160, 45), (205, 235, 120))
            if tooltip.mean() > 6:
                continue

        yield y, [frame[y + 13:y + 113, x + 16:x + 116] for x in x_positions]


def _parse_frame(frame: numpy.ndarray) -> Iterator[List[numpy.ndarray]]:
    """Parses an individual frame and extracts 100x100 item tiles from the storage grid."""
    for _, row in _parse_frame_with_y(frame):
        yield row


def _has_custom_badge(tile: numpy.ndarray) -> bool:
    """Returns True if the tile's top-right corner contains a pink pencil or orange custom-design badge."""
    tr = tile[0:36, 64:100]
    pink_px = int(numpy.sum((tr[:, :, 2] > 200) & (tr[:, :, 1] < 165) & (tr[:, :, 0] > 120) & (tr[:, :, 0] < 210)))
    if pink_px > 40:
        return True
    orange_px = int(numpy.sum((tr[:, :, 2] > 180) & (tr[:, :, 1] > 100) & (tr[:, :, 1] < 195) & (tr[:, :, 0] < 110)))
    return orange_px > 40


def _has_top_tooltip(tile: numpy.ndarray) -> bool:
    """Returns True if the tile's top half is occluded by the teal item-name tooltip pill."""
    top = tile[0:60, :]
    r = top[:, :, 2].astype(numpy.int16)
    g = top[:, :, 1].astype(numpy.int16)
    b = top[:, :, 0].astype(numpy.int16)
    teal_px = int(numpy.sum((r < 110) & (g > 170) & (b > 125) & (b < 210) & ((g - r) > 70)))
    return teal_px > 450


def _row_contrast(row_concat: numpy.ndarray) -> float:
    """Returns mean absolute deviation from the cream background (higher = more opaque/sharper)."""
    return float(numpy.abs(row_concat.astype(numpy.float32) - CREAM_BG_COLOR).mean())


def _is_duplicate_row(
    all_rows: List[numpy.ndarray],
    new_row: List[numpy.ndarray],
    row_sb: Optional[float] = None,
    row_sbs: Optional[List[Optional[float]]] = None,
    sb_per_row: float = 0.0,
) -> bool:
    """Checks if the new row is the same as the previously seen rows."""
    if not new_row or len(all_rows) < len(new_row):
        return False

    new_concat = cv2.hconcat(new_row)
    new_has_cursor = bool(new_concat[-5:].min() < 50)
    new_uniform = _is_uniform_row(new_row) if (row_sb is not None and sb_per_row > 0.0) else False
    new_c: Optional[float] = None
    new_diff: Optional[numpy.ndarray] = None
    n_stored_rows = len(all_rows) // 8
    # Checks the last 4 rows for similarities to the newly added row.
    for row_back, ind in enumerate([slice(-8, None), slice(-16, -8), slice(-24, -16), slice(-32, -24)], start=1):
        old_slice = all_rows[ind]
        if len(old_slice) != len(new_row):
            continue
        if new_uniform and row_sbs is not None and row_sb is not None and sb_per_row > 0.0:
            old_row_idx = n_stored_rows - row_back
            old_sb = row_sbs[old_row_idx] if 0 <= old_row_idx < len(row_sbs) else None
            if old_sb is not None and abs(row_sb - old_sb) >= 0.78 * sb_per_row:
                continue
        old_concat = cv2.hconcat(old_slice)
        is_match = float(cv2.absdiff(new_concat, old_concat).mean()) < 12.0
        if is_match:
            # Guard against distinct boundary rows sharing 5/8 tiles (e.g. [Wasp x2, Boot x6]
            # vs [Boot x7, Empty can]): if >= 3 individual tiles differ strongly, keep both rows.
            diff_tiles = sum(
                1 for a, b in zip(new_row, old_slice)
                if float(cv2.absdiff(a, b).mean()) >= 18.0
            )
            if diff_tiles >= 3:
                is_match = False
        is_fade_match = False
        if not is_match:
            # Check if one row is a mid-fade alpha-blended version of the same row:
            # (hi_row - cream) ≈ (hi_c / lo_c) * (lo_row - cream).
            if new_c is None:
                new_c = _row_contrast(new_concat)
            old_c = _row_contrast(old_concat)
            lo_c, hi_c = (old_c, new_c) if old_c < new_c else (new_c, old_c)
            if lo_c >= 2.0 and hi_c >= lo_c * 1.4 and (hi_c - lo_c) > 4.0:
                if new_diff is None:
                    new_diff = new_concat.astype(numpy.float32) - CREAM_BG_COLOR
                old_diff = old_concat.astype(numpy.float32) - CREAM_BG_COLOR
                if old_c < new_c:
                    resid = float(numpy.abs(new_diff - old_diff * (new_c / old_c)).mean())
                else:
                    resid = float(numpy.abs(old_diff - new_diff * (old_c / new_c)).mean())
                if resid < 5.5:
                    is_match = True
                    is_fade_match = True
        if is_match:
            old_has_cursor = bool(old_concat[-5:].min() < 50)
            if is_fade_match:
                if new_c is None:
                    new_c = _row_contrast(new_concat)
                if new_c > _row_contrast(old_concat) + 1.0:
                    all_rows[ind] = new_row
            elif old_has_cursor and not new_has_cursor:
                all_rows[ind] = new_row
            elif not old_has_cursor and not new_has_cursor:
                if new_c is None:
                    new_c = _row_contrast(new_concat)
                if new_c > _row_contrast(old_concat) + 1.0:
                    all_rows[ind] = new_row
            return True

    return False


def _is_blank_or_spinner(icon: numpy.ndarray) -> bool:
    """Returns True for empty storage slots (dotted or solid cream) and yellow loading spinners."""
    center_color = icon[40:60, 40:60].mean(axis=(0, 1))
    if numpy.linalg.norm(center_color - BLANK_COLOR) < 12:
        return True

    mean_bgr = icon.mean(axis=(0, 1))
    if (
        abs(float(mean_bgr[2]) - 245.0) < 15.0
        and abs(float(mean_bgr[1]) - 243.0) < 15.0
        and abs(float(mean_bgr[0]) - 221.0) < 18.0
    ):
        b_std, g_std, r_std = (float(v) for v in icon.std(axis=(0, 1)))
        # Solid cream empty space below the last row or a faint fading spinner.
        if r_std < 2.2 and g_std < 2.2 and b_std < 3.5:
            return True
        # Bright yellow loading spinner: pure yellow dots on cream (high B std, flat R/G).
        if (
            r_std < 3.2
            and g_std < 3.2
            and 3.5 <= b_std <= 18.0
            and b_std > 3.5 * max(r_std, g_std, 0.1)
            and int(icon[:, :, 0].min()) >= 75
        ):
            return True
    return False


def _remove_blanks(all_icons: List[numpy.ndarray]) -> List[numpy.ndarray]:
    """Removes all tiles that show empty storage slots or loading spinners."""
    return [icon for icon in all_icons if not _is_blank_or_spinner(icon)]


if __name__ == '__main__':
    results = scan('examples/extra/storage_sample.mp4')
    print('\n'.join(results.items))
