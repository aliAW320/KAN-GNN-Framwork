import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gnn_benchmark import confirmation
from gnn_benchmark.cli import atomic_json
from gnn_benchmark.datasets import fixed_test_splits, parent_groups
from gnn_benchmark.metrics import check_auc_layout, score_predictions


def test_parent_groups_and_fixed_holdout():
    entries = ["CC(=O)O", "CC(=O)[O-].[Na+]", "c1ccccc1", "c1ccncc1",
               "C1CCCCC1", "c1ccoc1", "c1ccsc1", "c1ncccn1"]
    # Distinct synthetic raw-scaffold keys isolate the parent identity check.
    keys = [{"canonical": smiles, "scaffold": str(i)} for i, smiles in enumerate(entries)]
    groups = parent_groups(keys)
    assert any({0, 1} <= set(indices) for _, indices in groups)
    splits = fixed_test_splits(groups, range(5))
    assert all(parts[2] == splits[0][2] for parts in splits.values())
    for parts in splits.values():
        assert sorted(sum(parts, [])) == list(range(len(entries)))
        membership = {i: j for j, indices in enumerate(parts) for i in indices}
        assert all(len({membership[i] for i in ids}) == 1 for _, ids in groups)


def test_auc_guard_rejects_a_numerically_perfect_ranking_and_debits_unstable_tasks():
    labels = torch.tensor([[0.], [0.], [1.], [1.]])
    near_constant = torch.tensor([[0.01], [0.01], [0.01000002], [0.01000003]])
    false_score = score_predictions(near_constant, labels, "classification", check_auc=True)
    assert false_score["score"] == 1
    assert check_auc_layout(false_score, false_score)["score"] is None
    logits = torch.cat([near_constant, labels, labels], dim=1)
    all_labels = labels.repeat(1, 3)
    first = score_predictions(logits, all_labels, "classification", check_auc=True)
    logits[:, 2] = 1 - logits[:, 2]
    alternate = score_predictions(logits, all_labels, "classification", check_auc=True)
    checked = check_auc_layout(first, alternate)
    assert checked["per_task"] == [0.5, 1.0, 0.5]
    assert checked["near_constant_tasks"] == [0]
    assert checked["layout_sensitive_tasks"] == [2]
    assert checked["score"] == pytest.approx(2 / 3)


def test_confirmation_locks_validation_winner_before_using_holdout(tmp_path, monkeypatch):
    args = SimpleNamespace(output=tmp_path, seeds=[0, 1], device="cpu", batch_size=32)
    settings = {"evaluation_protocol": "test"}
    scope = [SimpleNamespace(id="low"), SimpleNamespace(id="high")]
    for model, score in (("low", 0.6), ("high", 0.8)):
        for seed in args.seeds:
            atomic_json(tmp_path / "results/bace" / model / f"seed-{seed}.json", {
                "status": "completed", "validation": {"score": score}, "best_epoch": 1,
                "test": {"score": None, "status": "withheld"},
            })
    seen = []

    def load_best(path, device):
        lock = json.loads((tmp_path / "confirmation/bace.json").read_text())
        assert lock["model_id"] == path.parent.name == "high"
        seed = int(Path(path).name.split("-")[1])
        seen.append(seed)
        return None, None, {
            "protocol": settings, "seed": seed, "dataset_sha256": "hash",
            "candidate": {"model_id": "high"}, "best_epoch": 1,
            "validation": {"score": 0.8},
        }

    monkeypatch.setattr(confirmation, "load_best", load_best)
    monkeypatch.setattr(confirmation, "evaluation_loaders", lambda *_: (None, None))
    monkeypatch.setattr(confirmation, "evaluate_checked", lambda *_: {"score": 0.7})
    splits = {seed: ([], [], [0]) for seed in args.seeds}
    metadata = {"csv_sha256": "hash", "kind": "classification"}
    confirmation.confirm_dataset(args, "bace", [], splits, metadata, scope, settings, atomic_json)
    confirmation.confirm_dataset(args, "bace", [], splits, metadata, scope, settings, atomic_json)
    assert seen == args.seeds
    with pytest.raises(SystemExit, match="already locked"):
        confirmation.confirm_dataset(args, "bace", [], splits, metadata, scope[:1], settings, atomic_json)
