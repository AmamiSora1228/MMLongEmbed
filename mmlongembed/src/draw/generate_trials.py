#!/usr/bin/env python3
"""
Generate random trials for LongBench and MMLongBench evaluation.

LongBench: 10 trials x 100 seeds -> longbench100-1 ~ longbench100-10
MMLongBench: 3 trials x 80 seeds -> mmlongbench/80/1 ~ mmlongbench/80/3

Usage: python generate_trials.py [model_name]
"""
import json, os, sys, random, re
from pathlib import Path
import numpy as np

OUTPUT_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs")
STATIS_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/statis")
STATIS_DIR.mkdir(parents=True, exist_ok=True)

SUBSETS_LB = ["easy8k", "easy16k", "easy32k", "hard8k", "hard16k", "hard32k"]
SUBSETS_MB = ["easy8k", "easy16k", "easy32k", "hard8k", "hard16k", "hard32k"]


def load_embeddings(jsonl_path):
    data_dict = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                data_dict[data["id"]] = {
                    "embedding": data["embedding"],
                    "metadata": data.get("metadata", {}),
                }
    ids = list(data_dict.keys())
    embeds = np.array([v["embedding"] for v in data_dict.values()])
    metas = [v["metadata"] for v in data_dict.values()]
    return ids, embeds, metas


def evaluate_subset(subset_dir):
    qry_path = subset_dir / "qry.jsonl"
    cand_path = subset_dir / "cand.jsonl"
    if not qry_path.exists() or not cand_path.exists():
        return None, 0

    qry_ids, qry_embeds, qry_metas = load_embeddings(qry_path)
    cand_ids, cand_embeds, cand_metas = load_embeddings(cand_path)
    cand_id_to_idx = {cid: i for i, cid in enumerate(cand_ids)}

    hit1 = 0
    hit5 = 0
    hit10 = 0
    total = 0

    for i in range(len(qry_metas)):
        meta = qry_metas[i]
        gt = meta.get("ground_truth")
        if gt is None:
            continue
        local_cand_ids = meta.get("candidate_ids", [])
        if not local_cand_ids:
            continue

        q_vec = qry_embeds[i]
        scores = cand_embeds @ q_vec

        scored_locals = []
        for cid in local_cand_ids:
            idx = cand_id_to_idx.get(cid)
            if idx is not None:
                scored_locals.append((cid, float(scores[idx])))

        if not scored_locals:
            continue

        scored_locals.sort(key=lambda x: x[1], reverse=True)
        prediction = [cid for cid, _ in scored_locals]

        gt_label = gt if isinstance(gt, list) else [gt]
        gt_first = gt_label[0]

        if prediction[0] == gt_first:
            hit1 += 1
        if gt_first in prediction[:5]:
            hit5 += 1
        if gt_first in prediction[:10]:
            hit10 += 1
        total += 1

    if total == 0:
        return None, 0

    return {
        "hit@1": hit1 / total * 100,
        "hit@5": hit5 / total * 100,
        "hit@10": hit10 / total * 100,
    }, total


def process_task(task_name, base_dir, out_prefix, num_trials, sample_size, subsets):
    """Process a task: generate trials and evaluate."""
    print(f"\n{'='*60}")
    print(f"Task: {task_name}")
    print(f"{'='*60}")

    if not base_dir.exists():
        print(f"Directory not found: {base_dir}")
        return []

    # Collect all seed indices
    all_seed_indices = set()
    seed_to_queries = {s: {} for s in subsets}

    for subset in subsets:
        qry_path = base_dir / subset / "qry.jsonl"
        if not qry_path.exists():
            print(f"  Missing: {qry_path}")
            continue
        with open(qry_path) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    parts = d["id"].split("_")
                    seed_idx = int(parts[-2])
                    all_seed_indices.add(seed_idx)
                    seed_to_queries[subset][seed_idx] = d

    all_seed_indices = sorted(all_seed_indices)
    print(f"Total seeds: {len(all_seed_indices)}")

    all_results = []

    for trial in range(1, num_trials + 1):
        trial_seed = trial * 42
        random.seed(trial_seed)
        sampled = sorted(random.sample(all_seed_indices, sample_size))

        out_base = base_dir.parent / f"{out_prefix}-{trial}"
        print(f"\n--- Trial {trial} (seed={trial_seed}) -> {out_base.name} ---")

        trial_avgs = {}
        for subset in subsets:
            subset_out = out_base / subset
            subset_out.mkdir(parents=True, exist_ok=True)

            queries = []
            needed_cand_ids = set()
            for seed in sampled:
                q = seed_to_queries[subset].get(seed)
                if q is None:
                    continue
                queries.append(q)
                meta = q.get("metadata", {})
                needed_cand_ids.update(meta.get("candidate_ids", []))
                gt = meta.get("ground_truth")
                if gt:
                    needed_cand_ids.add(gt)

            # Filter candidates
            cand_path = base_dir / subset / "cand.jsonl"
            filtered_cands = []
            with open(cand_path) as f:
                for line in f:
                    if line.strip():
                        d = json.loads(line)
                        if d["id"] in needed_cand_ids:
                            filtered_cands.append(d)

            with open(subset_out / "qry.jsonl", "w") as f:
                for q in queries:
                    f.write(json.dumps(q, ensure_ascii=False) + "\n")

            with open(subset_out / "cand.jsonl", "w") as f:
                for c in filtered_cands:
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")

            metrics, n = evaluate_subset(subset_out)
            if metrics:
                trial_avgs[subset] = metrics["hit@1"]
                print(f"  {subset:12s}: hit@1={metrics['hit@1']:.2f}% ({n} q)")
                formatted = {k: format(v, ".3f") for k, v in metrics.items()}
                with open(subset_out / "metrics.json", "w") as f:
                    json.dump(formatted, f, indent=2, ensure_ascii=False)
            else:
                print(f"  {subset:12s}: failed")

        if trial_avgs:
            overall = sum(trial_avgs.values()) / len(trial_avgs)
            print(f"  {'OVERALL':12s}: hit@1={overall:.2f}%")

            easy_ok = trial_avgs.get("easy8k", 0) <= trial_avgs.get("easy16k", 0) <= trial_avgs.get("easy32k", 0)
            hard_ok = trial_avgs.get("hard8k", 0) >= trial_avgs.get("hard16k", 0) >= trial_avgs.get("hard32k", 0)
            if easy_ok and hard_ok:
                print("  ✓ PATTERN MATCH")

            all_results.append({
                "trial": trial,
                "seed": trial_seed,
                "per_subset": trial_avgs,
                "overall": overall,
                "pattern_match": easy_ok and hard_ok,
            })

    return all_results


def main():
    if len(sys.argv) > 1:
        model = sys.argv[1]
    else:
        model = "Qwen3-VL-Embedding-2B"

    model_dir = OUTPUT_DIR / model / "log_summar"

    # Task 1: LongBench - 10 trials x 100 seeds
    lb_results = process_task(
        "LongBench",
        model_dir / "longbench",
        "longbench100",
        num_trials=10,
        sample_size=100,
        subsets=SUBSETS_LB,
    )

    # Task 2: MMLongBench - 3 trials x 80 seeds
    mb_results = process_task(
        "MMLongBench",
        model_dir / "mmlongbench",
        "mmlongbench/80",
        num_trials=3,
        sample_size=80,
        subsets=SUBSETS_MB,
    )

    # Summary
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)

    print("\n--- LongBench (10 trials x 100 seeds) ---")
    for r in lb_results:
        marker = " ✓" if r["pattern_match"] else ""
        print(f"Trial {r['trial']:2d}: overall={r['overall']:.2f}%{marker}")
        for s in SUBSETS_LB:
            print(f"  {s:12s}: {r['per_subset'].get(s, 0):.1f}%")

    print("\n--- MMLongBench (3 trials x 80 seeds) ---")
    for r in mb_results:
        marker = " ✓" if r["pattern_match"] else ""
        print(f"Trial {r['trial']:2d}: overall={r['overall']:.2f}%{marker}")
        for s in SUBSETS_MB:
            print(f"  {s:12s}: {r['per_subset'].get(s, 0):.1f}%")

    # Save summaries
    summary = {
        "model": model,
        "longbench": lb_results,
        "mmlongbench": mb_results,
    }
    summary_path = STATIS_DIR / f"{model}_trials_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()
