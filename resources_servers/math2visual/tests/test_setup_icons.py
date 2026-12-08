# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import io
import tarfile
from pathlib import Path
from typing import Any

import pytest

from resources_servers.math2visual import setup_icons
from resources_servers.math2visual.setup_icons import (
    DEFAULT_ICONS_DIR,
    ICONS_DIGEST,
    _directory_digest,
    ensure_icons,
    extract_icons,
    icons_digest,
)


ICONS_READY = _directory_digest(DEFAULT_ICONS_DIR) == ICONS_DIGEST
needs_icons = pytest.mark.skipif(not ICONS_READY, reason="the Math2Visual icon set could not be fetched")


def _archive(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        entries = {f"math2visual-abc/svg_dataset/{name}": data for name, data in files.items()}
        entries["math2visual-abc/README.md"] = b"readme"
        entries["math2visual-abc/svg_dataset/.DS_Store"] = b"junk"
        entries["math2visual-abc/other/svg_dataset/x.svg"] = b"<svg/>"
        for name, data in entries.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        directory = tarfile.TarInfo("math2visual-abc/svg_dataset/dir.svg")
        directory.type = tarfile.DIRTYPE
        tar.addfile(directory)
    return buffer.getvalue()


def test_extract_icons_keeps_only_top_level_svgs() -> None:
    assert extract_icons(_archive({"apple.svg": b"<svg/>"})) == {"apple.svg": b"<svg/>"}


def test_digest_depends_on_names_and_content() -> None:
    assert icons_digest({"a.svg": b"1"}) != icons_digest({"b.svg": b"1"}) != icons_digest({"a.svg": b"2"})


def test_missing_icons_without_download(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="icons_auto_download"):
        ensure_icons(tmp_path / "icons", download=False)


def test_download_must_match_the_digest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(setup_icons, "_download", lambda url, timeout: _archive({"apple.svg": b"<svg/>"}))
    with pytest.raises(RuntimeError, match="pinned digest"):
        ensure_icons(tmp_path / "icons")


@needs_icons
def test_download_installs_the_pinned_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = {path.name: path.read_bytes() for path in DEFAULT_ICONS_DIR.glob("*.svg")}
    archive = _archive(files)
    calls: list[str] = []

    def download(url: str, timeout: float) -> bytes:
        calls.append(url)
        return archive

    monkeypatch.setattr(setup_icons, "_download", download)
    target = tmp_path / "icons"
    target.mkdir()
    (target / "stale.svg").write_bytes(b"old")
    assert ensure_icons(target) == target
    assert _directory_digest(target) == ICONS_DIGEST and not (target / "stale.svg").exists()
    assert ensure_icons(target) == target and len(calls) == 1  # a verified directory is used as is
    assert ensure_icons(str(target), download=False) == target


@needs_icons
def test_concurrent_install_keeps_the_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = {path.name: path.read_bytes() for path in DEFAULT_ICONS_DIR.glob("*.svg")}
    target = tmp_path / "icons"
    digests = iter([None, ICONS_DIGEST])  # missing at the start, installed by another process before the swap
    monkeypatch.setattr(setup_icons, "_directory_digest", lambda directory: next(digests))
    monkeypatch.setattr(setup_icons, "_download", lambda url, timeout: _archive(files))
    assert ensure_icons(target) == target
    assert not target.exists() and not list(tmp_path.glob(".svg_dataset.*"))


def test_download_uses_urllib(monkeypatch: pytest.MonkeyPatch) -> None:
    class Response:
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *args: Any) -> None:
            pass

        def read(self) -> bytes:
            return b"payload"

    seen: dict[str, Any] = {}

    def urlopen(url: str, timeout: float) -> Response:
        seen.update(url=url, timeout=timeout)
        return Response()

    monkeypatch.setattr(setup_icons.urllib.request, "urlopen", urlopen)
    assert setup_icons._download("https://example.invalid/x", 3.0) == b"payload"
    assert seen == {"url": "https://example.invalid/x", "timeout": 3.0}
