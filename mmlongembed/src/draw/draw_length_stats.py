#!/usr/bin/env python3
"""
Length-wise Score Statistics
Generates per-model JSON/CSV with scores broken down by length bucket (8k/16k/32k)
and difficulty (Easy/Hard), plus overall averages.
Usage: python draw_length_stats.py
Output: /storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/statis/{model}_length_stats.json
"""
import json, os, csv
from pathlib import Path
from collections import defaultdict

OUTPUT_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs")
STATIS_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/statis")
STATIS_DIR.mkdir(parents=True, exist_ok=True)

BUCKETS = ["8k", "16k", "32k"]
MODES = ["easy", "hard"]

# (task_group, task_name, display_name)
REAL_TASKS = [
    ("mul_reason", "mmdocrag",    "MMDocRAG"),
    ("mul_reason", "hotpotqa",    "HotpotQA"),
    ("log_summar", "longbench",   "LongBench"),
    ("log_summar", "mmlongbench", "MMLongBench"),
    ("tem_summar", "youkudc",     "YoukuDC"),
    ("tem_summar", "activitynet", "ActivityNetCaptions"),
]

def parse_metric(val):
    if val is None: return None
    try: return float(val)
    except: return None

def collect_data():
    models = sorted([d.name for d in OUTPUT_DIR.iterdir() if d.is_dir()])
    all_data = {}
    for model in models:
        model_dir = OUTPUT_DIR / model
        data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        # data[task][mode][bucket] = [scores]
        for tg, tn, disp in REAL_TASKS:
            for mode in MODES:
                for bucket in BUCKETS:
                    path = model_dir / tg / tn / f"{mode}{bucket}" / "metrics.json"
                    if path.exists():
                        with open(path) as f:
                            metrics = json.load(f)
                        score = parse_metric(metrics.get("hit@1"))
                        if score is not None:
                            data[disp][mode][bucket].append(score)
        if data:
            all_data[model] = data
    return all_data

def compute_stats(scores):
    if not scores: return None
    return sum(scores) / len(scores)

def generate_json(all_data):
    for model, data in all_data.items():
        result = {
            "model": model,
            "by_task": {},
            "by_bucket": {},
            "by_mode": {},
            "overall": {}
        }

        all_scores = []

        # Per-task breakdown
        for task in sorted(data.keys()):
            result["by_task"][task] = {}
            for mode in MODES:
                result["by_task"][task][mode] = {}
                for bucket in BUCKETS:
                    score = compute_stats(data[task][mode][bucket])
                    result["by_task"][task][mode][bucket] = round(score, 2) if score is not None else None
                    if score is not None:
                        all_scores.append(score)

        # Bucket averages (across all tasks and modes)
        for bucket in BUCKETS:
            scores = []
            for task in data:
                for mode in MODES:
                    s = compute_stats(data[task][mode][bucket])
                    if s is not None:
                        scores.append(s)
            result["by_bucket"][bucket] = round(sum(scores)/len(scores), 2) if scores else None

        # Mode averages (across all tasks and buckets)
        for mode in MODES:
            scores = []
            for task in data:
                for bucket in BUCKETS:
                    s = compute_stats(data[task][mode][bucket])
                    if s is not None:
                        scores.append(s)
            result["by_mode"][mode] = round(sum(scores)/len(scores), 2) if scores else None

        # Overall average
        result["overall"]["avg"] = round(sum(all_scores)/len(all_scores), 2) if all_scores else None

        out_path = STATIS_DIR / f"{model}_length_stats.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"Length stats JSON saved: {out_path}")

def generate_csv(all_data):
    """Generate a unified CSV with all models."""
    rows = []
    for model, data in all_data.items():
        for task in sorted(data.keys()):
            for mode in MODES:
                row = {"model": model, "task": task, "mode": mode}
                for bucket in BUCKETS:
                    score = compute_stats(data[task][mode][bucket])
                    row[bucket] = round(score, 2) if score is not None else ""
                # Mode average across buckets
                mode_scores = [compute_stats(data[task][mode][b]) for b in BUCKETS]
                mode_scores = [s for s in mode_scores if s is not None]
                row["mode_avg"] = round(sum(mode_scores)/len(mode_scores), 2) if mode_scores else ""
                rows.append(row)

    if rows:
        csv_path = STATIS_DIR / "length_stats_all_models.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["model", "task", "mode", "8k", "16k", "32k", "mode_avg"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"Unified CSV saved: {csv_path}")

if __name__ == "__main__":
    all_data = collect_data()
    generate_json(all_data)
    generate_csv(all_data)
