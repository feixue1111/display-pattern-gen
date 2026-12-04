"""Filename templating (FR-5).

Placeholders:

    {pattern}     layer type id of the first visible layer
    {resolution}  e.g. 1920x1080
    {bitdepth}    e.g. 8bit / 16bit
    {date}        YYYYMMDD
    {time}        HHMMSS
    {index}       zero-padded sequence number (1-based)
    {pag}         suffix expanding to ``_{resolution}_{bitdepth}``
    {seed}        random seed
"""

from __future__ import annotations

import datetime as _dt
import re
from typing import Final

INVALID_FILENAME_CHARS: Final = '<>:"/\\|?*'
_RESERVED_WINDOWS_NAMES: Final = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def sanitize_component(name: str, *, replacement: str = "_") -> str:
    """Make *name* safe for use as a single path component on Windows."""
    cleaned = "".join(
        replacement if (ch in INVALID_FILENAME_CHARS or ord(ch) < 32) else ch
        for ch in name
    )
    cleaned = cleaned.rstrip(" .")  # Windows forbids trailing dots/spaces.
    if not cleaned:
        cleaned = "untitled"

    stem = cleaned.split(".")[0].upper()
    if stem in _RESERVED_WINDOWS_NAMES:
        cleaned = f"_{cleaned}"
    return cleaned


def parse_template(template: str) -> list[str]:
    """Return the ``{placeholder}`` tokens found in *template*."""
    return re.findall(r"\{[^{}]*\}", template)


def build_filename(
    template: str,
    *,
    pattern: str,
    width: int,
    height: int,
    bit_depth: int,
    index: int,
    seed: int = 0,
    now: _dt.datetime | None = None,
) -> str:
    """Expand *template* into a filename stem (no extension)."""
    stamp = now or _dt.datetime.now()
    resolution = f"{width}x{height}"
    bitdepth = f"{bit_depth}bit"

    values = {
        "pattern": pattern,
        "resolution": resolution,
        "bitdepth": bitdepth,
        "date": stamp.strftime("%Y%m%d"),
        "time": stamp.strftime("%H%M%S"),
        "index": f"{index:03d}",
        "pag": f"_{resolution}_{bitdepth}",
        "seed": str(seed),
    }

    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        key = token[1:-1]
        return values.get(key, token)

    expanded = re.sub(r"\{[^{}]*\}", replace, template)
    return sanitize_component(expanded)
