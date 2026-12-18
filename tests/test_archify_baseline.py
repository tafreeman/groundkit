"""Every accepted Archify finding in ``.archify/analysis-baseline.json`` says why.

The baseline records decisions to leave a finding as it is. An entry without
a reason, or with the placeholder ``--update-baseline`` writes, records the
finding without the decision, so a later reader cannot tell whether it was
weighed or just swept in.
"""

from __future__ import annotations

import json
from pathlib import Path

_BASELINE = Path(__file__).resolve().parents[1] / ".archify" / "analysis-baseline.json"


def _entries() -> list[dict[str, str]]:
    document = json.loads(_BASELINE.read_text(encoding="utf-8"))
    entries = document["accepted"]
    assert isinstance(entries, list)
    return entries


def test_every_accepted_finding_has_its_own_reason() -> None:
    entries = _entries()
    assert entries, "an empty baseline should be deleted, not committed"
    weak = [e["id"] for e in entries if len(e.get("reason", "").strip()) < 20]
    assert not weak, f"baseline entries without a real reason: {weak}"


def test_each_finding_is_accepted_once() -> None:
    ids = [e["id"] for e in _entries()]
    assert len(ids) == len(set(ids))
