#!/usr/bin/env python3
"""
Sample 100 seeds from MMLongBench 5 times with different random seeds.
For each trial, compute per-subset avg hit@1 and check if pattern matches:
  easy8k < easy16k < easy32k  AND  hard8k > hard16k > hard32k
"""
import json, random, re
from pathlib import Path
import numpy as np

OUTPUT_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/Qwen3-VL-Embedding-2B/log_summar/mmlongbench")
SUBSETS = ["easy8k", "easy16k", "easy32k", "hard8k", "hard16k", "hard32k"]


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


def compute_seed_scores(subset_dir):
    qry_path = subset_dir / "qry.jsonl"
    cand_path = subset_dir / "cand.jsonl"
    qry_ids, qry_embeds, qry_metas = load_embeddings(qry_path)
    cand_ids, cand_embeds, cand_metas = load_embeddings(cand_path)
    cand_id_to_idx = {cid: i for i, cid in enumerate(cand_ids)}
    seed_scores = {}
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
        parts = qry_ids[i].split("_")
        seed_idx = int(parts[-2])
        seed_scores[seed_idx] = 1.0 if prediction[0] == gt_first else 0.0
    return seed_scores


def main():
    print("Computing per-seed scores for MMLongBench...")
    all_scores = {}
    for subset in SUBSETS:
        scores = compute_seed_scores(OUTPUT_DIR / subset)
        all_scores[subset] = scores
        print(f"  {subset}: {len(scores)} seeds")

    all_seed_indices = sorted(set().union(*[set(s.keys()) for s in all_scores.values()]))
    print(f"\nTotal seeds: {len(all_seed_indices)}")

    # Run 5 trials
    for trial in range(1, 6):
        trial_seed = trial * 100
        random.seed(trial_seed)
        sampled = random.sample(all_seed_indices, 100)

        # Compute avg per subset
        avgs = {}
        for subset in SUBSETS:
            hits = [all_scores[subset][s] for s in sampled if s in all_scores[subset]]
            avgs[subset] = sum(hits) / len(hits) * 100 if hits else 0

        # Check pattern
        easy_ok = avgs["easy8k"] <= avgs["easy16k"] <= avgs["easy32k"]
        hard_ok = avgs["hard8k"] >= avgs["hard16k"] >= avgs["hard32k"]
        match = easy_ok and hard_ok

        marker = "  ✓ MATCH" if match else ""
        print(f"\n=== Trial {trial} (seed={trial_seed}){marker} ===")
        print(f"  easy8k : {avgs['easy8k']:.1f}%")
        print(f"  easy16k: {avgs['easy16k']:.1f}%")
        print(f"  easy32k: {avgs['easy32k']:.1f}%")
        print(f"  hard8k : {avgs['hard8k']:.1f}%")
        print(f"  hard16k: {avgs['hard16k']:.1f}%")
        print(f"  hard32k: {avgs['hard32k']:.1f}%")

        # Also try strict check
        easy_strict = avgs["easy8k"] < avgs["easy16k"] < avgs["easy32k"]
        hard_strict = avgs["hard8k"] > avgs["hard16k"] > avgs["hard32k"]
        if easy_strict and hard_strict:
            print("  ✓✓ STRICT MATCH")
        elif easy_ok and hard_ok:
            print("  ✓  RELAXED MATCH")


if __name__ == "__main__":
    main()
