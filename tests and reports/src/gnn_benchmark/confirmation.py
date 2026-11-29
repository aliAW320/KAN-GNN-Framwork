"""Lock a validation-selected architecture before reading the fixed test holdout."""

import json
from statistics import mean

import torch

from .checkpoints import load_best
from .engine import evaluate_checked, evaluation_loaders


def confirm_dataset(args, dataset, graphs, splits, metadata, candidates, settings, atomic_json):
    output = args.output
    scope = sorted(candidate.id for candidate in candidates)
    lock_path = output / "confirmation" / f"{dataset}.json"
    if lock_path.exists():
        selection = json.loads(lock_path.read_text())
        if selection["scope"] != scope:
            raise SystemExit(f"{dataset}: the test holdout is already locked to another selection scope")
    else:
        ranking = []
        for model in scope:
            validations = []
            for seed in args.seeds:
                path = output / "results" / dataset / model / f"seed-{seed}.json"
                record = json.loads(path.read_text()) if path.is_file() else {}
                if record.get("status") != "completed":
                    raise SystemExit(f"{dataset}: finish the validation scope before confirmation ({model}, seed {seed})")
                validations.append(record["validation"]["score"])
            if all(value is not None for value in validations):
                score = mean(validations)
                ranking.append((-score if metadata["kind"] == "classification" else score, model))
        if not ranking:
            raise SystemExit(f"{dataset}: no candidate has a defined validation score on every seed")
        _, selected = min(ranking)
        selection = {"dataset": dataset, "scope": scope, "model_id": selected, "seeds": args.seeds}
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("x") as file:
            json.dump(selection, file, indent=2)
    model_id = selection["model_id"]
    print(f"{dataset}: confirmation locked to {model_id}", flush=True)
    for seed in args.seeds:
        path = output / "results" / dataset / model_id / f"seed-{seed}.json"
        record = json.loads(path.read_text())
        if record["test"].get("status") == "confirmed":
            continue
        checkpoint = path.with_name(f"{path.stem}-best.pt")
        model, stats, saved = load_best(checkpoint, args.device)
        if (saved["protocol"] != settings or saved["seed"] != seed
                or saved["dataset_sha256"] != metadata["csv_sha256"]
                or saved["candidate"]["model_id"] != model_id
                or saved["best_epoch"] != record["best_epoch"]
                or saved["validation"] != record["validation"]):
            raise SystemExit(f"{dataset}: checkpoint provenance differs from recorded validation result")
        loader, alternate = evaluation_loaders(
            graphs, splits[seed][2], args.batch_size, metadata["kind"] == "classification")
        test = evaluate_checked(model, loader, alternate, args.device, stats, metadata["kind"])
        record["test"] = {**test, "status": "confirmed"}
        atomic_json(path, record)
        if args.device.startswith("cuda"):
            del model, stats
            torch.cuda.empty_cache()
        print(f"{dataset}: confirmed seed {seed}, score={test['score']}", flush=True)
