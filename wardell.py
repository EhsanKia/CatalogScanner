"""Happy Home Paradise Wardell's Catalog scanner (reuses catalog OCR & matching)."""

from common import ScanResult

import catalog
import numpy


def detect(frame: numpy.ndarray) -> bool:
    """Detects if a given frame is showing Wardell's catalog."""
    return catalog.detect_wardell(frame)


def scan(video_file: str, locale: str = 'auto') -> ScanResult:
    """Scans a video of scrolling through Wardell's catalog and returns all items found."""
    return catalog.scan_wardell(video_file, locale=locale)
