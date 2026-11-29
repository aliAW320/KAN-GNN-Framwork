"""Read benchmark plans and seed results without importing the training stack."""

import csv
import json
import math
import statistics
from pathlib import Path
from threading import Lock


def read_json(path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def mean(values):
    return statistics.mean(values) if values else None


def status_for(candidate, completed, failed, scores, expected):
    if not candidate["has_kan"]:
        return "excluded_no_kan"
    if len(completed) == expected:
        return "completed" if len(scores) == expected else "completed_undefined_metric"
    if completed:
        return "partial"
    return "failed" if failed else "pending"


def summarize_seed(record):
    test = record.get("test") or {}
    validation = record.get("validation") or {}
    runtime = record.get("runtime_environment") or {}
    status = record["status"]
    if status == "completed" and number(validation.get("score")) is None:
        status = "completed_undefined_metric"
    return {
        "seed": record["seed"], "status": status,
        "test_score": number(test.get("score")), "validation_score": number(validation.get("score")),
        "test_status": test.get("status"),
        "validation_flagged_tasks": len(set(validation.get("near_constant_tasks", []))
                                        | set(validation.get("layout_sensitive_tasks", []))),
        "test_valid_tasks": test.get("valid_tasks"), "validation_valid_tasks": validation.get("valid_tasks"),
        "parameters": record.get("parameters"), "seconds": number(record.get("seconds")),
        "best_epoch": record.get("best_epoch"), "epochs_executed": record.get("epochs_executed"),
        "effective_hidden_channels": record.get("effective_hidden_channels"),
        "selection_metric": record.get("selection_metric"), "device": runtime.get("device"),
        "gpu": runtime.get("gpu"), "error": record.get("error"),
    }


class Reports:
    def __init__(self, root, paper):
        self.root = root.resolve()
        self.paper = paper
        self.cache = {}
        self.lock = Lock()

    def experiments(self):
        return sorted(
            entry.parent.name for entry in self.root.glob("*/plan.json")
            if entry.is_file() and entry.resolve() == entry
        )

    def folder(self, experiment):
        if experiment not in self.experiments():
            raise KeyError("Unknown experiment")
        return self.root / experiment

    def references(self):
        if not self.paper.is_file():
            return []
        with self.paper.open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
        for row in rows:
            for field in ("mean", "std"):
                row[field] = number(float(row[field])) if row[field] else None
        return rows

    def seed_index(self, folder, plan):
        valid_datasets = set(plan["datasets"])
        eligible = {row["model_id"] for row in plan["candidates"] if row["has_kan"]}
        valid_seeds = {str(seed): seed for seed in plan["seeds"]}
        indexed, warnings, current_cache = {}, [], {}
        latest = None
        results = folder / "results"
        with self.lock:
            previous_cache = self.cache.get(folder, {})
            for path in results.glob("*/*/seed-*.json"):
                dataset, model, filename = path.relative_to(results).parts
                seed = valid_seeds.get(filename[5:-5])
                if dataset not in valid_datasets or model not in eligible or seed is None:
                    continue
                try:
                    if path.resolve() != path:
                        continue
                    stat = path.stat()
                    signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
                    cached = previous_cache.get(path)
                    if cached and cached[0] == signature:
                        record = cached[1]
                    else:
                        raw = read_json(path)
                        if (raw["dataset"], raw["model_id"], raw["seed"]) != (dataset, model, seed):
                            raise ValueError("Result identifiers differ from its path")
                        record = summarize_seed(raw)
                    current_cache[path] = (signature, record)
                    indexed.setdefault((dataset, model), []).append(record)
                    if record["status"] in {"completed", "completed_undefined_metric"}:
                        if latest is None or stat.st_mtime_ns > latest[0]:
                            latest = (stat.st_mtime_ns, {
                                "dataset": dataset, "model_id": model, "seed": seed,
                                "updated_at": stat.st_mtime_ns / 1_000_000_000,
                            })
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                    warnings.append(f"{dataset}/{model}/{filename}: {error}")
            self.cache[folder] = current_cache
        for seeds in indexed.values():
            seeds.sort(key=lambda row: row["seed"])
        revision = str(hash(frozenset((path, signature) for path, (signature, _) in current_cache.items())))
        return indexed, warnings, revision, latest[1] if latest else None

    def experiment(self, experiment):
        folder = self.folder(experiment)
        plan = read_json(folder / "plan.json")
        seeds, warnings, revision, latest = self.seed_index(folder, plan)
        references = self.references()
        counts = {}
        summaries, matrix = [], []
        settings = plan["settings"]
        for dataset in plan["datasets"]:
            metric = "roc_auc" if dataset in plan["classification"] else "mae"
            published = [
                row for row in references
                if row["dataset"] == dataset and row["metric"] == metric
                and row["table"] in {"2", "3"} and row["status"] == "reported"
                and row["mean"] is not None
            ]
            best = min(published, key=lambda row: row["mean"] * (-1 if metric == "roc_auc" else 1), default=None)
            progress = {"dataset": dataset, "metric": metric, "eligible": 0, "measured": 0, "completed": 0}
            for candidate in plan["candidates"]:
                records = seeds.get((dataset, candidate["model_id"]), [])
                completed = [row for row in records if row["status"] in {"completed", "completed_undefined_metric"}]
                failed = [row for row in records if row["status"] == "failed"]
                scores = [row["test_score"] for row in completed if row["test_score"] is not None]
                validation = [row["validation_score"] for row in completed if row["validation_score"] is not None]
                duration = [row["seconds"] for row in completed if row["seconds"] is not None]
                status = status_for(candidate, completed, failed, validation, len(plan["seeds"]))
                counts[status] = counts.get(status, 0) + 1
                score = mean(scores)
                matrix.append({
                    "dataset": dataset, **candidate, "metric": metric, "status": status,
                    "runs_completed": len(completed), "runs_failed": len(failed),
                    "runs_expected": len(plan["seeds"]), "scored_seeds": len(scores),
                    "test_score": score, "test_std": statistics.stdev(scores) if len(scores) > 1 else None,
                    "validation_score": mean(validation), "seconds": mean(duration),
                    "validation_scored_seeds": len(validation),
                    "validation_flagged_tasks": sum(row["validation_flagged_tasks"] for row in completed),
                    "parameters": completed[0]["parameters"] if completed else None,
                    "paper_best_model": best["paper_model"] if best else None,
                    "paper_best_mean": best["mean"] if best else None,
                    "paper_delta": score - best["mean"] if best and score is not None else None,
                    "seeds": records,
                })
                progress["eligible"] += int(candidate["has_kan"])
                progress["measured"] += int(bool(validation))
                progress["completed"] += len(completed)
            progress["planned"] = progress["eligible"] * len(plan["seeds"])
            summaries.append(progress)
        environment_file = folder / "training_environment.json"
        return {
            "experiment": experiment, "settings": settings, "seeds": plan["seeds"],
            "runtime": read_json(environment_file) if environment_file.is_file() else {},
            "matrix": matrix, "progress": summaries, "statuses": counts, "references": references,
            "run_files": sum(map(len, seeds.values())), "warnings": warnings,
            "revision": revision, "latest_completed": latest,
            "inventory": [{key: row[key] for key in ("dataset", "rows", "tasks", "target_names") if key in row}
                          for row in plan.get("inventory", [])],
        }

    def detail(self, experiment, dataset, model, seed):
        folder = self.folder(experiment)
        if not all(part and Path(part).name == part and part not in {".", ".."} for part in (dataset, model)):
            raise KeyError("Invalid run identifier")
        path = folder / "results" / dataset / model / f"seed-{seed}.json"
        if path.resolve() != path or not path.is_file():
            raise KeyError("Seed result not found")
        record = read_json(path)
        metadata_path = folder / "dataset_metadata" / f"{dataset}.json"
        targets = (read_json(metadata_path).get("target_columns", [])
                   if metadata_path.is_file() and metadata_path.resolve() == metadata_path else [])
        checkpoint = path.with_name(f"seed-{seed}-best.pt")
        return {
            **record, "targets": targets, "best_checkpoint": (
                checkpoint.name if checkpoint.resolve() == checkpoint and checkpoint.is_file() else None
            ),
        }
