import numpy as np
import pandas as pd
from zdc_fastmc.shard_dataset import ShardedCanonicalDataset, load_split_datasets


def _make_shard(path, event_ids):
    n = len(event_ids)
    np.savez(
        path,
        p4=np.random.rand(n, 4).astype(np.float32),
        ecal=np.random.rand(n, 400).astype(np.float32),
        hcal=np.random.rand(n, 64, 100).astype(np.float32),
        event_id=np.array(event_ids, dtype=np.int64),
    )


def test_load_split_datasets_matches_per_split_construction(tmp_path):
    shard_paths = []
    for i in range(3):
        ids = list(range(i * 10, i * 10 + 10))
        p = tmp_path / f"shard_{i}.npz"
        _make_shard(p, ids)
        shard_paths.append(p)

    event_id = np.arange(30)
    rng = np.random.default_rng(0)
    split = rng.choice(["train", "validation", "test"], size=30)
    pool = rng.choice([True, False], size=30)
    manifest = pd.DataFrame({"event_id": event_id, "split": split, "in_training_pool": pool})
    manifest_path = tmp_path / "split_manifest.parquet"
    manifest.to_parquet(manifest_path)

    train_ref = ShardedCanonicalDataset(shard_paths, manifest_path, split="train", require_in_training_pool=True)
    val_ref = ShardedCanonicalDataset(shard_paths, manifest_path, split="validation")

    train_new, val_new = load_split_datasets(
        shard_paths, manifest_path, [("train", True), ("validation", False)]
    )

    assert len(train_new) == len(train_ref)
    assert len(val_new) == len(val_ref)
    np.testing.assert_array_equal(train_new.event_id, train_ref.event_id)
    np.testing.assert_array_equal(val_new.event_id, val_ref.event_id)
    np.testing.assert_array_equal(train_new.ecal, train_ref.ecal)
    np.testing.assert_array_equal(val_new.hcal, val_ref.hcal)
