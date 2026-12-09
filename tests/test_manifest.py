"""Contract checks; no satellite images or model results are fabricated."""
import json

import pytest

from floodlens.data import check_event, load_manifest


def test_missing_real_archive_is_rejected(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps([{"archive": "missing.tar", "event": "event-a", "split": "train"}]))
    with pytest.raises(FileNotFoundError):
        load_manifest(path)


def test_cross_split_event_leakage_is_rejected(tmp_path):
    # Empty placeholders exercise manifest validation only; never read as imagery.
    for name in ("a.tar", "b.tar"):
        (tmp_path / name).touch()
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps([
        {"archive": "a.tar", "event": "same", "split": "train"},
        {"archive": "b.tar", "event": "same", "split": "val"},
    ]))
    with pytest.raises(ValueError, match="leakage"):
        load_manifest(path)


def test_metadata_event_must_match():
    with pytest.raises(ValueError, match="mismatch"):
        check_event({"event": "other"}, "event", "expected")


def test_event_field_cannot_be_guessed():
    with pytest.raises(ValueError, match="mismatch"):
        check_event({}, "event", "expected")
