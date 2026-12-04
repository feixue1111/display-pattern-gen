"""Filesystem locations.

Every path is derived at runtime.  No absolute path is ever hard-coded.
User-writable data lives under the platform's per-user directories so the
application never needs administrator rights and never writes to its own
installation directory.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_DIR_NAME = "DisplayPatternGen"

#: Repository / bundle root.  When frozen by PyInstaller, ``sys._MEIPASS``
#: points at the unpacked bundle; when running from source it is the
#: directory that contains the ``app`` package.
def bundle_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[2]


def assets_dir() -> Path:
    return bundle_root() / "assets"


def _base_data_dir() -> Path:
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA")
        if local:
            return Path(local)
        return Path.home() / "AppData" / "Local"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support"
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg)
    return Path.home() / ".local" / "share"


def _base_config_dir() -> Path:
    if sys.platform == "win32":
        roaming = os.environ.get("APPDATA")
        if roaming:
            return Path(roaming)
        return Path.home() / "AppData" / "Roaming"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg)
    return Path.home() / ".config"


def app_data_dir() -> Path:
    """Persistent user data (settings, project presets, recent files)."""
    return _base_data_dir() / APP_DIR_NAME


def app_config_dir() -> Path:
    """Roaming configuration (window geometry, language choice)."""
    return _base_config_dir() / APP_DIR_NAME


def cache_dir() -> Path:
    """Disposable cache, including the crash-recovery autosave draft."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Local"
        return root / APP_DIR_NAME / "Cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / APP_DIR_NAME
    xdg = os.environ.get("XDG_CACHE_HOME")
    root = Path(xdg) if xdg else Path.home() / ".cache"
    return root / APP_DIR_NAME


def logs_dir() -> Path:
    return app_data_dir() / "logs"


def default_export_dir() -> Path:
    """Rough equivalent of each platform's "Pictures" folder."""
    pics = Path.home() / "Pictures"
    if pics.is_dir():
        return pics / "DisplayPatternGen"
    return Path.home() / "DisplayPatternGen_Output"


def ensure_dir(path: Path) -> Path:
    """Create *path* (and parents) if missing and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def is_probably_relative_to_bundle(path: Path) -> bool:
    try:
        path.resolve().relative_to(bundle_root().resolve())
    except (ValueError, OSError):
        return False
    return True
