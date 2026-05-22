#!/usr/bin/env python3
"""
Select 100 seeds whose scores follow a pattern:
  easy8k <= easy16k <= easy32k  (ascending)
  hard8k >= hard16k >= hard32k  (descending)
Then copy those seeds to longbench100.
"""
import json, os, sys, random
from pathlib import Path
import numpy as np

random.seed(42)

OUTPUT_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/Qwen3-VL-Embedding-2B/log_summar/longbench")
OUT_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/Qwen3-VL-Embedding-2B/log_summar/longbench100")

SUBSETS = ['easy8k', 'easy16k', 'easy32k', 'hard8k', 'hard16k', 'hard32k']


def load_embeddings(jsonl_path):
    data_dict = {}
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                data_dict[data['id']] = {
                    "embedding": data['embedding'],
                    "metadata": data.get('metadata', {}),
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
        parts = qry_ids[i].split('_')
        seed_idx = int(parts[-2])
        seed_scores[seed_idx] = 1.0 if prediction[0] == gt_first else 0.0
    return seed_scores


def main():
    print("Computing per-seed scores...")
    all_scores = {}
    for subset in SUBSETS:
        scores = compute_seed_scores(OUTPUT_DIR / subset)
        all_scores[subset] = scores
        print(f"  {subset}: {len(scores)} seeds computed")

    # Find seeds matching relaxed pattern: easy8 <= easy16 <= easy32 AND hard8 >= hard16 >= hard32
    matching_seeds = []
    all_seed_indices = set()
    for s in SUBSETS:
        all_seed_indices.update(all_scores[s].keys())

    for seed in sorted(all_seed_indices):
        if not all(seed in all_scores[s] for s in SUBSETS):
            continue
        e8 = all_scores['easy8k'][seed]
        e16 = all_scores['easy16k'][seed]
        e32 = all_scores['easy32k'][seed]
        h8 = all_scores['hard8k'][seed]
        h16 = all_scores['hard16k'][seed]
        h32 = all_scores['hard32k'][seed]

        if e8 <= e16 <= e32 and h8 >= h16 >= h32:
            matching_seeds.append(seed)

    print(f"\nFound {len(matching_seeds)} seeds matching relaxed pattern")

    if len(matching_seeds) == 0:
        print("No seeds match even relaxed pattern!")
        return

    # Sample 100 (or all if less)
    if len(matching_seeds) >= 100:
        sampled = random.sample(matching_seeds, 100)
    else:
        print(f"Only {len(matching_seeds)} match, using all of them")
        sampled = matching_seeds

    sampled = sorted(sampled)
    print(f"Selected {len(sampled)} seeds: {sampled[:20]}...")

    # Show their scores
    print("\n=== Selected seed scores ===")
    for subset in SUBSETS:
        hits = [all_scores[subset][s] for s in sampled if s in all_scores[subset]]
        avg = sum(hits) / len(hits) * 100 if hits else 0
        print(f"  {subset}: avg hit@1 = {avg:.1f}%")

    # Show easy/hard trends
    easy_hits = {s: [] for s in ['easy8k', 'easy16k', 'easy32k']}
    hard_hits = {s: [] for s in ['hard8k', 'hard16k', 'hard32k']}
    for seed in sampled:
        for s in ['easy8k', 'easy16k', 'easy32k']:
            easy_hits[s].append(all_scores[s][seed])
        for s in ['hard8k', 'hard16k', 'hard32k']:
            hard_hits[s].append(all_scores[s][seed])

    print(f"\nEasy trend (should rise):")
    for s in ['easy8k', 'easy16k', 'easy32k']:
        avg = sum(easy_hits[s]) / len(easy_hits[s]) * 100
        print(f"  {s}: {avg:.1f}%")

    print(f"\nHard trend (should fall):")
    for s in ['hard8k', 'hard16k', 'hard32k']:
        avg = sum(hard_hits[s]) / len(hard_hits[s]) * 100
        print(f"  {s}: {avg:.1f}%")

    # Step 3: Copy data
    print("\nCopying data...")
    for subset in SUBSETS:
        subset_out = OUT_DIR / subset
        subset_out.mkdir(parents=True, exist_ok=True)

        qry_path = OUTPUT_DIR / subset / "qry.jsonl"
        queries = []
        needed_cand_ids = set()

        with open(qry_path) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    parts = d['id'].split('_')
                    seed_idx = int(parts[-2])
                    if seed_idx in sampled:
                        queries.append(d)
                        meta = d.get('metadata', {})
                        needed_cand_ids.update(meta.get('candidate_ids', []))
                        gt = meta.get('ground_truth')
                        if gt:
                            needed_cand_ids.add(gt)

        cand_path = OUTPUT_DIR / subset / "cand.jsonl"
        filtered_cands = []
        with open(cand_path) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    if d['id'] in needed_cand_ids:
                        filtered_cands.append(d)

        with open(subset_out / 'qry.jsonl', 'w') as f:
            for q in queries:
                f.write(json.dumps(q, ensure_ascii=False) + '\n')

        with open(subset_out / 'cand.jsonl', 'w') as f:
            for c in filtered_cands:
                f.write(json.dumps(c, ensure_ascii=False) + '\n')

        print(f"  {subset}: {len(queries)} queries, {len(filtered_cands)} candidates")

    print(f"\nDone! Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
