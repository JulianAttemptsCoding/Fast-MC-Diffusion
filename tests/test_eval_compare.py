import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "eval_compare.py"
_spec = importlib.util.spec_from_file_location("eval_compare", _SCRIPT_PATH)
eval_compare = importlib.util.module_from_spec(_spec)
sys.modules["eval_compare"] = eval_compare
_spec.loader.exec_module(eval_compare)


@dataclass
class _FakeChunk:
    event_id: np.ndarray
    p4_gev: np.ndarray
    ecal_energy_gev: np.ndarray
    hcal_energy_gev: np.ndarray


def _make_manifest(tmp_path, n=100, seed=0):
    rng = np.random.default_rng(seed)
    event_id = np.arange(n)
    split = rng.choice(["train", "validation", "test"], size=n, p=[0.7, 0.15, 0.15])
    df = pd.DataFrame({"event_id": event_id, "split": split, "in_training_pool": rng.choice([True, False], n)})
    path = tmp_path / "split_manifest.parquet"
    df.to_parquet(path)
    return path, df


def test_collect_validation_events_filters_out_train_and_test(tmp_path, monkeypatch):
    manifest_path, df = _make_manifest(tmp_path, n=100)

    def fake_iter(source, geometry, chunk_size, entry_start, entry_stop):
        n = entry_stop - entry_start
        eids = np.arange(entry_start, entry_stop)
        yield _FakeChunk(
            event_id=eids,
            p4_gev=np.tile([50., 0., 0., 40.], (n, 1)).astype(np.float32),
            ecal_energy_gev=np.ones((n, 400), dtype=np.float32),
            hcal_energy_gev=np.ones((n, 64, 100), dtype=np.float32),
        )

    monkeypatch.setattr(eval_compare, "iter_canonical_chunks", fake_iter)

    p4, ecal, hcal, event_id = eval_compare.collect_validation_events(
        source="fake", geometry=None, split_manifest_path=str(manifest_path),
        n_chunks=10, chunk_size=10, total_events=100, cap=1000,
    )

    expected_val_ids = set(df.loc[df["split"] == "validation", "event_id"])
    assert set(event_id.tolist()) <= expected_val_ids
    assert len(event_id) == len(expected_val_ids)
    # never leaks train or test
    assert not (set(event_id.tolist()) & set(df.loc[df["split"] != "validation", "event_id"]))


def test_collect_validation_events_respects_cap(tmp_path, monkeypatch):
    manifest_path, df = _make_manifest(tmp_path, n=100, seed=1)

    def fake_iter(source, geometry, chunk_size, entry_start, entry_stop):
        n = entry_stop - entry_start
        eids = np.arange(entry_start, entry_stop)
        yield _FakeChunk(
            event_id=eids,
            p4_gev=np.tile([50., 0., 0., 40.], (n, 1)).astype(np.float32),
            ecal_energy_gev=np.ones((n, 400), dtype=np.float32),
            hcal_energy_gev=np.ones((n, 64, 100), dtype=np.float32),
        )

    monkeypatch.setattr(eval_compare, "iter_canonical_chunks", fake_iter)

    p4, ecal, hcal, event_id = eval_compare.collect_validation_events(
        source="fake", geometry=None, split_manifest_path=str(manifest_path),
        n_chunks=10, chunk_size=10, total_events=100, cap=5,
    )
    assert len(event_id) <= 5


def test_collect_validation_events_raises_clear_error_when_nothing_found(tmp_path, monkeypatch):
    manifest_path, df = _make_manifest(tmp_path, n=10, seed=2)

    def fake_iter_no_matches(source, geometry, chunk_size, entry_start, entry_stop):
        # event ids far outside the manifest's range -- nothing will match
        n = entry_stop - entry_start
        eids = np.arange(entry_start, entry_stop) + 1_000_000
        yield _FakeChunk(
            event_id=eids,
            p4_gev=np.zeros((n, 4), dtype=np.float32),
            ecal_energy_gev=np.zeros((n, 400), dtype=np.float32),
            hcal_energy_gev=np.zeros((n, 64, 100), dtype=np.float32),
        )

    monkeypatch.setattr(eval_compare, "iter_canonical_chunks", fake_iter_no_matches)

    with pytest.raises(RuntimeError, match="zero validation-split events"):
        eval_compare.collect_validation_events(
            source="fake", geometry=None, split_manifest_path=str(manifest_path),
            n_chunks=3, chunk_size=5, total_events=15, cap=100,
        )
