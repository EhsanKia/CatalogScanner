import itertools
from common import ScanMode, ScanResult, color_match, crop_720p_roi, is_image_file, slice_720p

import collections
import cv2
import enum
import functools
import json
import logging
import numpy
import os

from typing import Dict, Iterator, List, Tuple

# The expected color for the video background.
BG_COLOR = numpy.array([207, 238, 240])
# Blurred slow-scroll icons (e.g. dace in critters_slow.mp4) can reach ~36 L1; noise/blank boxes are >75.
MAX_MATCH_DISTANCE = 42.0
# Pictures Mode scans every frame, so tighten threshold to reject motion-blurred transit frames.
PICTURES_MAX_MATCH_DISTANCE = 27.5
COARSE_TOP_K = 12


class CritterType(enum.Enum):
    INSECTS = 1
    FISH = 2
    SEA_CREATURES = 3

    @classmethod
    def from_str(cls, value: str) -> 'CritterType':
        key = value.upper().replace(' ', '_')
        return cls.__members__[key]


class CritterImage:
    """The image and data associated with a critter icon."""

    def __init__(self, critter_name: str, critter_type: CritterType, icon_name: str):
        img_path = os.path.join('critters', 'generated', icon_name)
        self.img = cv2.imread(img_path)
        self.critter_name = critter_name
        self.critter_type = critter_type
        self.icon_name = icon_name

    def __repr__(self):
        return f'CritterIcon({self.critter_name!r}, {self.critter_type!r}, {self.icon_name!r})'


class CritterIcon(numpy.ndarray):
    """Dummy ndarray subclass to hold critter type info."""
    critter_type: CritterType
    is_pictures: bool


def detect(frame: numpy.ndarray) -> bool:
    """Detects if a given frame is showing Critterpedia."""
    color = slice_720p(frame, None, 20, 1100, 1150).mean(axis=(0, 1))
    return color_match(color, BG_COLOR, 12)


def scan(video_file: str, locale: str = 'en-us') -> ScanResult:
    """Scans a video of scrolling through Critterpedia and returns all critters found."""
    critter_icons = parse_video(video_file)
    critter_names, unmatched = match_critters(critter_icons)
    results = translate_names(critter_names, locale)

    return ScanResult(
        mode=ScanMode.CRITTERS,
        items=results,
        locale=locale.replace('auto', 'en-us'),
        unmatched=unmatched,
    )


def parse_video(filename: str) -> List[CritterIcon]:
    """Parses a whole video and returns icons for all critters found."""
    all_icons: List[CritterIcon] = []
    list_section_count: Dict[CritterType, int] = collections.defaultdict(int)
    pic_sections: set[CritterType] = set()
    for critter_type, frame, is_pictures in _read_frames(filename):
        if is_pictures:
            pic_sections.add(critter_type)
            parsed = _parse_pictures_frame(frame)
        else:
            list_section_count[critter_type] += 1
            parsed = _parse_frame(frame)
        for new_icon in parsed:
            critter_icon = new_icon.view(CritterIcon)
            critter_icon.critter_type = critter_type
            critter_icon.is_pictures = is_pictures
            all_icons.append(critter_icon)

    assert list_section_count[CritterType.INSECTS] != 1 or CritterType.INSECTS in pic_sections, \
        'Incomplete critter scan for INSECTS section.'
    assert list_section_count[CritterType.FISH] != 1 or CritterType.FISH in pic_sections, \
        'Incomplete critter scan for FISH section.'

    return _remove_blanks(all_icons)


def match_critters(critter_icons: List[CritterIcon]) -> Tuple[List[str], List[str]]:
    """Matches icons against database of critter images, finding best matches."""
    matched_critters = set()
    unmatched: List[str] = []
    if not critter_icons:
        return [], unmatched

    coarse_db = _get_critter_coarse_db()
    icon_vecs = numpy.stack([
        cv2.resize(ic, (16, 16), interpolation=cv2.INTER_AREA).reshape(-1)
        for ic in critter_icons
    ]).astype(numpy.float32)

    for icon, icon_vec in zip(critter_icons, icon_vecs):
        clist, templates, norms = coarse_db[icon.critter_type]
        if len(clist) > COARSE_TOP_K:
            d2 = norms - 2.0 * (templates @ icon_vec)
            top_idx = numpy.argpartition(d2, COARSE_TOP_K - 1)[:COARSE_TOP_K]
            candidates = [clist[int(i)] for i in top_idx]
        else:
            candidates = clist

        is_pic = getattr(icon, 'is_pictures', False)
        max_dist = PICTURES_MAX_MATCH_DISTANCE if is_pic else MAX_MATCH_DISTANCE
        best_match, best_dist, margin = _find_best_match_with_margin(icon, candidates, max_dist=max_dist)
        if is_pic:
            if best_dist >= PICTURES_MAX_MATCH_DISTANCE or margin < 1.0:
                continue  # Ignore motion-blurred or ambiguous transit frames in Pictures Mode
        elif best_dist >= MAX_MATCH_DISTANCE:
            logging.warning(
                'Rejected critter icon with L1 distance %.1f (closest: %s)',
                best_dist, best_match.critter_name,
            )
            unmatched.append(f'{best_match.critter_name}?d={best_dist:.1f}')
            continue
        matched_critters.add(best_match.critter_name)
    return sorted(matched_critters), unmatched


def translate_names(critter_names: List[str], locale: str) -> List[str]:
    """Translates a list of critter names to the given locale."""
    if locale in ['auto', 'en-us']:
        return critter_names

    translation_path = os.path.join('critters', 'translations.json')
    with open(translation_path, encoding='utf-8') as fp:
        translations = json.load(fp)
    return [translations[name][locale] for name in critter_names]


def _record_good_frame(
    good_frames: Dict[Tuple[CritterType, int], numpy.ndarray],
    section: CritterType,
    frame: numpy.ndarray,
) -> None:
    """Records a List Mode frame if its left or right outer margin is unobstructed cream."""
    # Inset 10px from outer edges to ignore 1-3px dark padding on 480p (854x480) mobile clips.
    if slice_720p(frame, 570, 600, 10, 70)[:, :, 2].min() > 230:
        good_frames[section, 0] = frame
    elif section != CritterType.SEA_CREATURES and slice_720p(frame, 570, 600, -70, -10)[:, :, 2].min() > 230:
        good_frames[section, 1] = frame


def _read_frames(filename: str) -> Iterator[Tuple[CritterType, numpy.ndarray, bool]]:
    """Parses frames of the given video and yields (critter_type, roi_or_frame720, is_pictures)."""
    frame_skip = 0
    last_section = None
    last_frame = None
    good_frames: Dict[Tuple[CritterType, int], numpy.ndarray] = {}
    frame_idx = -1

    cap = cv2.VideoCapture(filename)
    fps = cap.get(cv2.CAP_PROP_FPS)
    section_skip = max(15, round(15 * fps / 30.0)) if fps > 0 else 15
    is_img = is_image_file(filename)
    try:
        while True:
            if frame_skip > 0:
                if not cap.grab():
                    break
                frame_skip -= 1
                continue

            ret, frame = cap.read()
            if not ret or frame is None:
                break  # Video is over

            if not detect(frame):
                continue  # Skip frames that are not showing critterpedia.

            try:
                tab_gray = cv2.cvtColor(crop_720p_roi(frame, 70, 75, 65, 260), cv2.COLOR_BGR2GRAY)
                critter_section = _detect_critter_section(tab_gray)
            except AssertionError:
                if is_img:
                    raise
                continue

            # Detect dark border line present in Pictures Mode (or details popup).
            mode_detector = slice_720p(frame, 20, 24, 600, 800).mean(axis=(0, 1))
            if numpy.linalg.norm(mode_detector - (199, 234, 237)) > 50:
                f720 = (
                    frame if frame.shape[:2] == (720, 1280)
                    else cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
                )
                yield critter_section, f720, True
                continue

            if is_img:  # Handle List Mode screenshots
                yield critter_section, crop_720p_roi(frame, 149, 623, None, None), False
                continue

            if critter_section != last_section:
                if last_section is not None:
                    frame_skip = section_skip
                last_section = critter_section
                last_frame = None
                continue

            if last_frame is not None:
                _record_good_frame(good_frames, critter_section, last_frame)
            last_frame = frame
    finally:
        cap.release()

    # Flush final List Mode frame at EOF so right-edge frames right before recording ends aren't lost.
    if not is_img and last_frame is not None and last_section is not None:
        _record_good_frame(good_frames, last_section, last_frame)

    for (critter_type, _), frame in good_frames.items():
        # Crop the region containing critter icons.
        yield critter_type, crop_720p_roi(frame, 149, 623, None, None), False


def _parse_pictures_frame(frame_720: numpy.ndarray) -> Iterator[numpy.ndarray]:
    """Extracts 80x80 critter icons from the bottom filmstrip of a Pictures Mode 720p frame."""
    gray = cv2.cvtColor(frame_720[592:666, :], cv2.COLOR_BGR2GRAY)
    v_band = numpy.vstack([gray[5:11, :], gray[64:70, :]])
    x_lines = numpy.nonzero(v_band.mean(axis=0) < 218)[0]
    if len(x_lines) < 2:
        return
    splits = numpy.where(numpy.diff(x_lines) > 3)[0] + 1
    xs = [int(round(float(g.mean()))) for g in numpy.split(x_lines, splits)]
    cells = [(x1, x2) for x1, x2 in zip(xs, xs[1:]) if 72 <= (x2 - x1) <= 86]
    if len(cells) < 4:
        return  # Ignore non-filmstrip popups (e.g. A-button critter details)
    for x1, x2 in cells:
        cell = frame_720[595:663, x1 + 5:x2 - 5]
        if cell.shape[0] < 10 or cell.shape[1] < 10:
            continue
        yield cv2.resize(cell, (80, 80), interpolation=cv2.INTER_LINEAR)


def _detect_critter_section(tab_gray: numpy.ndarray) -> CritterType:
    for i, critter_type in enumerate(CritterType):
        section_icon = tab_gray[:, i * 65:(i + 1) * 65]
        if section_icon.min() > 150:
            return critter_type
    raise AssertionError('Invalid Critterpedia page')


def _parse_frame(frame: numpy.ndarray) -> Iterator[numpy.ndarray]:
    """Parses an individual frame and extracts icons from the Critterpedia page."""
    # Start/end verical position for the 5 grid rows.
    y_positions = [0, 95, 190, 285, 379]
    y_offsets = [5, 89]

    rows = []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for y_pos, offset in itertools.product(y_positions, y_offsets):
        line = gray[y_pos + offset - 3:y_pos + offset + 3, :]
        inner = line[:, 15:-15]
        if inner.min() < 170 or inner.max() > 240:
            continue
        rows.append(line)

    if not rows:
        return

    thresh = cv2.threshold(cv2.vconcat(rows), 210, 255, 0)[1]
    separators = thresh.mean(axis=0) < 240
    x_lines = [x for x in separators.nonzero()[0] if 15 <= x < 1265]
    if not x_lines:
        return

    # Normalize column lines by taking the average of all of them.
    # We know they are 112.7px apart, so we find the best offset from given lines.
    centers = [numpy.fmod(x, 112.7) for x in x_lines]
    centroid = round(numpy.median(centers))
    x_positions = numpy.arange(centroid, 1280, 112.7).astype(int)

    for x, y in itertools.product(x_positions, y_positions):
        if x + 96 > frame.shape[1]:
            continue  # Past the right side of the frame
        yield frame[y+8:y+88, x+16:x+96]


def _remove_blanks(all_icons: List[CritterIcon]) -> List[CritterIcon]:
    """Remove all icons that show empty critter boxes."""
    filtered_icons = []
    for icon in all_icons:
        # Check minimum across all 3 BGR channels so bright red/orange critters
        # (e.g. sea pineapple R_min=104, sea star R_min=101; both B_min=0) aren't dropped.
        if icon[20:60, 20:60].min() > 100:
            continue
        filtered_icons.append(icon)
    return filtered_icons


@functools.lru_cache()
def _get_critter_db() -> Dict[CritterType, List[CritterImage]]:
    """Fetches the critters database for a given locale, with caching."""
    with open(os.path.join('critters', 'names.json')) as fp:
        critter_data = json.load(fp)

    critter_db = collections.defaultdict(list)
    for critter_name, icon_name, critter_type_str in critter_data:
        critter_type = CritterType.from_str(critter_type_str)
        critter = CritterImage(critter_name, critter_type, icon_name)
        critter_db[critter_type].append(critter)
    return critter_db


@functools.lru_cache()
def _get_critter_coarse_db() -> Dict[CritterType, Tuple[List[CritterImage], numpy.ndarray, numpy.ndarray]]:
    """Precomputes 16x16 flattened float32 templates and squared norms per CritterType."""
    coarse_db: Dict[CritterType, Tuple[List[CritterImage], numpy.ndarray, numpy.ndarray]] = {}
    for critter_type, critter_list in _get_critter_db().items():
        small = numpy.stack([
            cv2.resize(c.img, (16, 16), interpolation=cv2.INTER_AREA).reshape(-1)
            for c in critter_list
        ]).astype(numpy.float32)
        norms = (small * small).sum(axis=1)
        coarse_db[critter_type] = (critter_list, small, norms)
    return coarse_db


def _find_best_match(
    icon: numpy.ndarray,
    candidates: List[CritterImage],
    max_dist: float = MAX_MATCH_DISTANCE,
) -> Tuple[CritterImage, float]:
    """Finds the closest matching critter and its mean L1 pixel distance."""
    best, dist, _ = _find_best_match_with_margin(icon, candidates, max_dist=max_dist)
    return best, dist


def _find_best_match_with_margin(
    icon: numpy.ndarray,
    candidates: List[CritterImage],
    max_dist: float = MAX_MATCH_DISTANCE,
) -> Tuple[CritterImage, float, float]:
    """Finds the closest matching critter, its mean L1 distance, and margin over 2nd best."""
    sims = [float(cv2.absdiff(icon, c.img).mean()) for c in candidates]
    if len(candidates) == 1 and sims[0] < max_dist:
        return candidates[0], sims[0], 999.0

    if len(candidates) > 1:
        order = numpy.argsort(sims)
        margin = sims[int(order[1])] - sims[int(order[0])]
        if margin > 3 and sims[int(order[0])] < max_dist:
            best_idx = int(order[0])
            return candidates[best_idx], sims[best_idx], margin

    # Try small horizontal shifts when the match is ambiguous or above threshold.
    shifted_icons = [numpy.roll(icon, x, axis=1) for x in (-2, -1, 0, 1, 2)]
    best_dists = [min(float(cv2.absdiff(si, c.img).mean()) for si in shifted_icons) for c in candidates]
    order = numpy.argsort(best_dists)
    best_idx = int(order[0])
    margin = (best_dists[int(order[1])] - best_dists[best_idx]) if len(candidates) > 1 else 999.0
    return candidates[best_idx], best_dists[best_idx], margin


if __name__ == "__main__":
    results = scan('examples/critters.mp4')
    print('\n'.join(results.items))
