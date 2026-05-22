#!/usr/bin/env python3
"""
LongBench-200: Randomly sample 200 queries from all LongBench outputs
and recompute hit@1 from embeddings with restricted candidate pool.
Only the candidates belonging to the sampled queries are included.
Usage: python resample_longbench_100.py [model_name]
Output: /storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/statis/{model}_longbench_200.json
"""
import json, os, sys, random
from pathlib import Path
import numpy as np

random.seed(42)

OUTPUT_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs")
INSTRUCTION_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/instruction/log_summar/longbench")
STATIS_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/statis")
STATIS_DIR.mkdir(parents=True, exist_ok=True)

SUBSETS = [
    "easy8k", "easy16k", "easy32k",
    "hard8k", "hard16k", "hard32k",
]


def load_embeddings(jsonl_path):
    embs = {}
    with open(jsonl_path) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                embs[d["id"]] = np.array(d["embedding"], dtype=np.float32)
    return embs


def load_instruction_metadata():
    """Load instruction data to get candidate_ids per query."""
    meta = {}  # query_id -> {"candidate_ids": [...], "ground_truth": str}
    for subset in SUBSETS:
        path = INSTRUCTION_DIR / f"{subset}.jsonl"
        if not path.exists():
            continue
        with open(path) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    m = d["metadata"]
                    meta[d["id"]] = {
                        "candidate_ids": m["candidate_ids"],
                        "ground_truth": m["ground_truth"],
                        "subset": subset,
                    }
    return meta


def load_all_data(model_dir):
    all_qry_embs = {}
    all_cand_embs = {}

    for subset in SUBSETS:
        subset_dir = model_dir / subset
        qry_path = subset_dir / "qry.jsonl"
        cand_path = subset_dir / "cand.jsonl"

        if not qry_path.exists() or not cand_path.exists():
            print(f"  Skipping {subset}: files missing")
            continue

        qry_embs = load_embeddings(qry_path)
        cand_embs = load_embeddings(cand_path)
        all_qry_embs.update(qry_embs)
        all_cand_embs.update(cand_embs)

    return all_qry_embs, all_cand_embs


def compute_hit_at_1(sampled_queries, qry_embs, cand_embs, meta):
    hits = 0
    total = 0

    for qid in sampled_queries:
        m = meta[qid]
        gt = m["ground_truth"]
        cids = m["candidate_ids"]

        if qid not in qry_embs:
            continue
        if gt not in cand_embs:
            continue
        # Check all candidates exist
        missing = [c for c in cids if c not in cand_embs]
        if missing:
            continue

        q_vec = qry_embs[qid]
        cand_vecs = np.stack([cand_embs[c] for c in cids])

        # Normalize
        q_norm = q_vec / (np.linalg.norm(q_vec) + 1e-8)
        c_norm = cand_vecs / (np.linalg.norm(cand_vecs, axis=1, keepdims=True) + 1e-8)

        sim = c_norm @ q_norm  # similarity with each candidate

        gt_idx = cids.index(gt)
        rank = np.sum(sim > sim[gt_idx]) + 1
        if rank == 1:
            hits += 1
        total += 1

    hit_at_1 = hits / total * 100 if total > 0 else 0.0
    return hit_at_1, total


def main():
    if len(sys.argv) > 1:
        model = sys.argv[1]
    else:
        model = "Qwen3-VL-Embedding-2B"

    model_dir = OUTPUT_DIR / model / "log_summar" / "longbench"
    if not model_dir.exists():
        print(f"Model directory not found: {model_dir}")
        return

    print(f"Loading instruction metadata...")
    meta = load_instruction_metadata()
    print(f"  Loaded {len(meta)} query metadata entries")

    print(f"Loading embeddings for {model}...")
    qry_embs, cand_embs = load_all_data(model_dir)
    print(f"  Query embeddings: {len(qry_embs)}")
    print(f"  Candidate embeddings: {len(cand_embs)}")

    all_queries = list(meta.keys())

    # Sample 200
    sampled = random.sample(all_queries, 200)
    subset_dist = {}
    for qid in sampled:
        s = meta[qid]["subset"]
        subset_dist[s] = subset_dist.get(s, 0) + 1
    print(f"\nSampled 200 queries. Subset distribution: {subset_dist}")

    hit_at_1, n_eval = compute_hit_at_1(sampled, qry_embs, cand_embs, meta)
    print(f"Hit@1 on LongBench-200 (restricted pool): {hit_at_1:.2f}% ({n_eval} evaluated)")

    result = {
        "model": model,
        "n_sampled": 200,
        "n_evaluated": n_eval,
        "hit@1": round(hit_at_1, 2),
        "subset_distribution": subset_dist,
        "sampled_query_ids": sampled,
    }
    out_path = STATIS_DIR / f"{model}_longbench_200.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
