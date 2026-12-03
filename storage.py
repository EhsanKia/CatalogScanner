from common import ScanMode, ScanResult, circular_phase, color_match, crop_720p_roi, slice_720p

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
            counts[(name_id, variant, pattern)] += 1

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


def parse_video(filename: str) -> List[numpy.ndarray]:
    """Parses a whole video and returns images for all storage items found."""
    all_rows: List[numpy.ndarray] = []
    for frame in _read_frames(filename):
        for new_row in _parse_frame(frame):
            if _is_duplicate_row(all_rows, new_row):
                continue  # Skip non-moving frames
            all_rows.extend(new_row)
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


def _read_frames(filename: str) -> Iterator[numpy.ndarray]:
    """Parses frames of the given video and yields the 720p-normalized storage grid region."""
    cap = cv2.VideoCapture(filename)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_step = max(4, round(fps / 7.5)) if fps >= 45.0 else 4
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
            yield crop_720p_roi(frame, 150, 675, 112, 1168)
    finally:
        cap.release()


def _parse_frame(frame: numpy.ndarray) -> Iterator[List[numpy.ndarray]]:
    """Parses an individual frame and extracts 100x100 item tiles from the storage grid."""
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
        if y + 127 > frame.shape[0]:
            continue  # Past the bottom of the frame.
        # Skip row when teal tooltip overlaps the inter-row gap below the tile crop.
        tooltip = cv2.inRange(frame[y + 116:y + 127, :], (135, 160, 45), (205, 235, 120))
        if tooltip.mean() > 6:
            continue

        yield [frame[y + 13:y + 113, x + 16:x + 116] for x in x_positions]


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


def _is_duplicate_row(all_rows: List[numpy.ndarray], new_row: List[numpy.ndarray]) -> bool:
    """Checks if the new row is the same as the previously seen rows."""
    if not new_row or len(all_rows) < len(new_row):
        return False

    new_concat = cv2.hconcat(new_row)
    new_has_cursor = bool(new_concat[-5:].min() < 50)
    new_c: Optional[float] = None
    new_diff: Optional[numpy.ndarray] = None
    # Checks the last 4 rows for similarities to the newly added row.
    for ind in [slice(-8, None), slice(-16, -8), slice(-24, -16), slice(-32, -24)]:
        old_slice = all_rows[ind]
        if len(old_slice) != len(new_row):
            continue
        old_concat = cv2.hconcat(old_slice)
        is_match = float(cv2.absdiff(new_concat, old_concat).mean()) < 12.0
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
