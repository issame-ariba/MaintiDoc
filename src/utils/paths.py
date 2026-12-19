"""Portable project paths used by PDF extraction and image rendering."""

from __future__ import annotations

import os
from pathlib import Path, PureWindowsPath

from src.config import PROJECT_ROOT


def resolve_project_path(value: str | os.PathLike[str] | None) -> Path | None:
    """Resolve relative paths and remap legacy absolute paths across OSes."""
    if value is None:
        return None
    raw = os.fspath(value).strip()
    if not raw:
        return None

    candidate = Path(raw).expanduser()
    if candidate.exists():
        return candidate.resolve()

    root = PROJECT_ROOT.resolve()
    windows_path = PureWindowsPath(raw)
    is_absolute = (
        candidate.is_absolute()
        or windows_path.is_absolute()
        or raw.startswith("/")
    )
    parts = [part for part in raw.replace("\\", "/").split("/") if part]

    if is_absolute:
        anchors = [root.name.casefold(), "data"]
        for anchor in anchors:
            for index, part in enumerate(parts):
                if part.casefold() == anchor:
                    suffix = Path(*parts[index + 1:]) if anchor == root.name.casefold() else Path(*parts[index:])
                    remapped = (root / suffix).resolve()
                    if remapped.is_relative_to(root):
                        return remapped
        return None

    remapped = (root / Path(raw.replace("\\", os.sep))).resolve()
    return remapped if remapped.is_relative_to(root) else None


def project_path_for_metadata(value: str | os.PathLike[str]) -> str:
    """Serialize a path as a project-relative POSIX path whenever possible."""
    resolved = resolve_project_path(value)
    if resolved is None:
        return os.fspath(value).replace("\\", "/")
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def existing_project_file(value: str | os.PathLike[str] | None) -> Path | None:
    """Return a resolved existing file, or None for absent/unresolvable paths."""
    resolved = resolve_project_path(value)
    return resolved if resolved is not None and resolved.is_file() else None
