"""
dub_library.py — shared helpers for the on-disk video library used by
dub_studio.py (writes to it) and player.py (reads from it).

Keeping this in one small module means both scripts agree on where a given
video's dubbed file and HLS package live, keyed off the source filename —
so dub_studio.py can hand off a finished video and player.py can just find
it, no path-copying between the two.

Layout:
    <library_root>/<slug>/
        dubbed.mkv      the muxed multi-track output from dub_studio.py
        hls/            the HLS package for that video (master.m3u8, ...)

`slug` is derived from the source video's filename, so re-dubbing a video
with the same filename reuses (overwrites) the same folder by design — the
library is keyed on filename, not on run id.
"""

import os
import re

DEFAULT_LIBRARY_ROOT = os.environ.get("DUB_LIBRARY_DIR", "dub_library")


def slugify(name: str) -> str:
    base = os.path.splitext(os.path.basename(name))[0]
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", base).strip("-").lower()
    return slug or "video"


def video_dir(video_name: str, library_root: str = DEFAULT_LIBRARY_ROOT) -> str:
    return os.path.join(library_root, slugify(video_name))


def paths_for(video_name: str, library_root: str = DEFAULT_LIBRARY_ROOT) -> dict:
    """Returns the standard set of paths for a video's library folder.
    Does not create anything on disk — callers create directories as needed."""
    vdir = video_dir(video_name, library_root)
    return {
        "video_dir": vdir,
        "dubbed_mkv": os.path.join(vdir, "dubbed.mkv"),
        "hls_dir": os.path.join(vdir, "hls"),
        "hls_master": os.path.join(vdir, "hls", "master.m3u8"),
    }


def list_library(library_root: str = DEFAULT_LIBRARY_ROOT) -> list:
    """Returns one entry per video folder in the library that has a finished
    HLS package (i.e. is ready to play), newest first. Folders that only
    have a dubbed.mkv (HLS conversion skipped or still running) are omitted
    here but still show has_dubbed=True if looked up directly via paths_for."""
    if not os.path.isdir(library_root):
        return []
    entries = []
    for slug in sorted(os.listdir(library_root)):
        vdir = os.path.join(library_root, slug)
        master = os.path.join(vdir, "hls", "master.m3u8")
        if os.path.isfile(master):
            entries.append({
                "slug": slug,
                "video_dir": vdir,
                "hls_dir": os.path.join(vdir, "hls"),
                "master": master,
                "dubbed_mkv": os.path.join(vdir, "dubbed.mkv"),
                "has_dubbed": os.path.isfile(os.path.join(vdir, "dubbed.mkv")),
                "mtime": os.path.getmtime(master),
            })
    entries.sort(key=lambda e: e["mtime"], reverse=True)
    return entries
