# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fetch the Math2Visual icon set (``svg_dataset/``) that the Formal renderer draws.

The icons are not redistributed with Gym. ``ensure_icons()`` downloads the repository archive at the pinned commit,
extracts the 1,549 SVG files of ``svg_dataset/`` into a gitignored cache, and checks them against a content digest,
so a changed upstream archive is refused rather than silently used. A directory that already passes the check is
used as is, so an offline cluster can point ``icons_dir`` at a pre-populated copy.
"""

import hashlib
import io
import logging
import os
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path


LOG = logging.getLogger(__name__)
REPOSITORY = "eth-lre/math2visual"
REVISION = "8c42a2c88e8341987a1d7d1c53d451b34ec588d4"  # pragma: allowlist secret
ARCHIVE_URL = f"https://codeload.github.com/{REPOSITORY}/tar.gz/{REVISION}"
ICON_COUNT = 1549
# sha256 over the sorted lines "<file name>\0<sha256 of file>\n" of every .svg in svg_dataset/ at REVISION.
ICONS_DIGEST = "82ec29cd5c21572bce06f5c9c0c9db883696839d8728d3591bb43ab5b447279d"  # pragma: allowlist secret
DEFAULT_ICONS_DIR = Path(__file__).resolve().parent / ".icons" / REVISION[:12] / "svg_dataset"


def icons_digest(files: dict[str, bytes]) -> str:
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode() + b"\0" + hashlib.sha256(files[name]).hexdigest().encode() + b"\n")
    return digest.hexdigest()


def _directory_digest(directory: Path) -> str | None:
    if not directory.is_dir():
        return None
    files = {path.name: path.read_bytes() for path in directory.glob("*.svg")}
    return icons_digest(files) if len(files) == ICON_COUNT else None


def extract_icons(archive: bytes) -> dict[str, bytes]:
    """The ``svg_dataset/*.svg`` files of a repository tar.gz archive, by file name."""
    files = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar.getmembers():
            parts = member.name.split("/")
            if member.isfile() and len(parts) == 3 and parts[1] == "svg_dataset" and parts[2].endswith(".svg"):
                handle = tar.extractfile(member)
                if handle is not None:
                    files[parts[2]] = handle.read()
    return files


def _download(url: str, timeout_seconds: float) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout_seconds) as response:  # noqa: S310 (fixed https URL)
        return response.read()


def ensure_icons(
    icons_dir: str | Path | None = None, *, download: bool = True, timeout_seconds: float = 300.0
) -> Path:
    """Return a directory holding the verified icon set, downloading it first when needed.

    Raises ``RuntimeError`` when the directory is missing or fails the check and ``download`` is False, or when the
    downloaded archive does not match the pinned digest.
    """
    target = Path(icons_dir) if icons_dir else DEFAULT_ICONS_DIR
    if _directory_digest(target) == ICONS_DIGEST:
        return target
    if not download:
        raise RuntimeError(
            f"Math2Visual icons missing or not the pinned set in {target}; enable icons_auto_download or populate it "
            f"with svg_dataset/ from {REPOSITORY}@{REVISION}"
        )
    LOG.info("Downloading the Math2Visual icon set from %s", ARCHIVE_URL)
    files = extract_icons(_download(ARCHIVE_URL, timeout_seconds))
    if len(files) != ICON_COUNT or icons_digest(files) != ICONS_DIGEST:
        raise RuntimeError(
            f"The {REPOSITORY}@{REVISION} archive holds {len(files)} icons that do not match the pinned digest"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".svg_dataset.", dir=target.parent))
    try:
        for name, data in files.items():
            (staging / name).write_bytes(data)
        if _directory_digest(target) == ICONS_DIGEST:  # another server process finished first
            shutil.rmtree(staging)
            return target
        if target.exists():
            shutil.rmtree(target)
        os.replace(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target
