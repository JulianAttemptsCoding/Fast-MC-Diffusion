import importlib.util
import json
import sys
from pathlib import Path

import torch

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "train_primary_model.py"
_spec = importlib.util.spec_from_file_location("train_primary_model", _SCRIPT_PATH)
train_primary_model = importlib.util.module_from_spec(_spec)
sys.modules["train_primary_model"] = train_primary_model
_spec.loader.exec_module(train_primary_model)


def test_try_resume_returns_none_when_no_checkpoint(tmp_path):
    assert train_primary_model.try_resume(str(tmp_path)) is None


def test_try_resume_round_trips_checkpoint_and_history(tmp_path):
    out_local = tmp_path / "attempt1"
    out_local.mkdir()
    torch.save({"model": {"w": torch.tensor([1.0, 2.0])}, "optimizer": {"lr": 1e-4},
               "step": 314, "epoch": 6}, out_local / "last.pt")
    history = [{"epoch": 0, "total": -1.0}, {"epoch": 6, "total": -50.0}]
    fr_history = [{"epoch": 5, "total_relative_mean_bias": 0.3}]
    (out_local / "history.json").write_text(json.dumps(history))
    (out_local / "free_running_history.json").write_text(json.dumps(fr_history))

    resumed = train_primary_model.try_resume(str(out_local))
    assert resumed is not None
    assert resumed["checkpoint"]["epoch"] == 6
    assert resumed["checkpoint"]["step"] == 314
    assert torch.equal(resumed["checkpoint"]["model"]["w"], torch.tensor([1.0, 2.0]))
    assert resumed["history"] == history
    assert resumed["free_running_history"] == fr_history


def test_try_resume_tolerates_missing_history_files(tmp_path):
    out_local = tmp_path / "attempt2"
    out_local.mkdir()
    torch.save({"model": {}, "optimizer": {}, "step": 0, "epoch": 0}, out_local / "last.pt")

    resumed = train_primary_model.try_resume(str(out_local))
    assert resumed is not None
    assert resumed["history"] == []
    assert resumed["free_running_history"] == []


def test_should_early_stop_disabled_when_patience_zero():
    hist = [{"epoch": 0, "total_relative_mean_bias": 0.5}]
    stop, best = train_primary_model.should_early_stop(hist, "total_relative_mean_bias", 0, 20)
    assert stop is False and best is None


def test_should_early_stop_false_with_no_history_yet():
    stop, best = train_primary_model.should_early_stop([], "total_relative_mean_bias", 10, 5)
    assert stop is False and best is None


def test_should_early_stop_true_after_patience_epochs_without_improvement():
    hist = [
        {"epoch": 0, "total_relative_mean_bias": 0.9},
        {"epoch": 3, "total_relative_mean_bias": 0.3},  # best
        {"epoch": 6, "total_relative_mean_bias": 0.5},
        {"epoch": 9, "total_relative_mean_bias": 0.4},
    ]
    stop, best = train_primary_model.should_early_stop(hist, "total_relative_mean_bias", 10, 12)
    assert stop is False  # only 9 epochs since best (epoch 3)
    stop, best = train_primary_model.should_early_stop(hist, "total_relative_mean_bias", 10, 13)
    assert stop is True
    assert best["epoch"] == 3


def test_should_early_stop_patience_survives_resume_across_history_rows():
    # simulates a resumed chain: free_running_history loaded from a prior --resume chain
    # link, patience must be judged against the whole list, not reset by the new process
    hist = [{"epoch": e, "total_relative_mean_bias": 1.0} for e in range(0, 5, 1)]
    hist[2]["total_relative_mean_bias"] = 0.1  # best at epoch 2
    stop, best = train_primary_model.should_early_stop(hist, "total_relative_mean_bias", 5, 7)
    assert stop is True
    assert best["epoch"] == 2


def test_sync_output_writes_all_files_to_local_dest(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.json").write_text("{}")
    (src / "b.pt").write_bytes(b"binary")
    dest = tmp_path / "dest"

    train_primary_model.sync_output(src, str(dest))
    assert (dest / "a.json").read_text() == "{}"
    assert (dest / "b.pt").read_bytes() == b"binary"


def test_sync_file_writes_only_the_named_file(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.json").write_text("{}")
    (src / "b.pt").write_bytes(b"binary")
    dest = tmp_path / "dest"

    train_primary_model.sync_file(src / "b.pt", str(dest))
    assert (dest / "b.pt").read_bytes() == b"binary"
    assert not (dest / "a.json").exists()
