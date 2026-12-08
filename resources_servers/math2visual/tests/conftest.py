# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
from typing import Any

import pytest


SERVER_DIR = Path(__file__).resolve().parents[1]


def pytest_configure(config: pytest.Config) -> None:
    """Fetch the pinned icon set before collection, so the rendering tests can run (see setup_icons.py)."""
    from resources_servers.math2visual.setup_icons import ensure_icons

    try:
        ensure_icons()
    except Exception:  # offline: the rendering tests skip
        pass


@pytest.fixture(scope="session")
def examples() -> dict[str, dict[str, Any]]:
    rows = (json.loads(line) for line in (SERVER_DIR / "data" / "example.jsonl").read_text().splitlines())
    return {row["verifier_metadata"]["source_id"]: row for row in rows}
