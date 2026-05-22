#!/usr/bin/env python3
"""
Evaluate LongBench-100 subset using evaluator.py logic (local scope).
Usage: python eval_longbench100.py [model_name]
"""
import json, os, sys
from pathlib import Path
import numpy as np

OUTPUT_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs")
STATIS_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/statis")
STATIS_DIR.mkdir(parents=True, exist_ok=True)

SUBSETS = [
    "easy8k", "easy16k", "easy32k",
    "hard8k", "hard16k", "hard32k",
]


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


def evaluate_subset(subset_dir):
    qry_path = subset_dir / "qry.jsonl"
    cand_path = subset_dir / "cand.jsonl"

    if not qry_path.exists() or not cand_path.exists():
        return None, 0

    qry_ids, qry_embeds, qry_metas = load_embeddings(qry_path)
    cand_ids, cand_embeds, cand_metas = load_embeddings(cand_path)

    if len(qry_embeds) == 0 or len(cand_embeds) == 0:
        return None, 0

    # Build candidate id -> index mapping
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
        scores = cand_embeds @ q_vec  # (num_cands,) dot product

        # Local scope: only rank among candidates in candidate_ids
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

    metrics = {
        "hit@1": hit1 / total * 100,
        "hit@5": hit5 / total * 100,
        "hit@10": hit10 / total * 100,
    }
    return metrics, total


def main():
    if len(sys.argv) > 1:
        model = sys.argv[1]
    else:
        model = "Qwen3-VL-Embedding-2B"

    base_dir = OUTPUT_DIR / model / "log_summar" / "longbench100"
    if not base_dir.exists():
        print(f"Directory not found: {base_dir}")
        return

    all_hit1 = []
    all_hit5 = []
    all_hit10 = []
    total_queries = 0

    print(f"Evaluating LongBench-100 for {model}...")
    print("-" * 40)

    for subset in SUBSETS:
        subset_dir = base_dir / subset
        metrics, n = evaluate_subset(subset_dir)
        if metrics is None:
            continue

        print(f"{subset:12s}: hit@1={metrics['hit@1']:.2f}%, hit@5={metrics['hit@5']:.2f}%, hit@10={metrics['hit@10']:.2f}% ({n} queries)")

        all_hit1.extend([metrics['hit@1']] * n)
        all_hit5.extend([metrics['hit@5']] * n)
        all_hit10.extend([metrics['hit@10']] * n)
        total_queries += n

    if total_queries == 0:
        print("No valid queries evaluated.")
        return

    overall = {
        "hit@1": sum(all_hit1) / len(all_hit1),
        "hit@5": sum(all_hit5) / len(all_hit5),
        "hit@10": sum(all_hit10) / len(all_hit10),
    }

    print("-" * 40)
    print(f"{'OVERALL':12s}: hit@1={overall['hit@1']:.2f}%, hit@5={overall['hit@5']:.2f}%, hit@10={overall['hit@10']:.2f}% ({total_queries} queries)")

    result = {
        "model": model,
        "n_queries": total_queries,
        "metrics": {k: round(v, 2) for k, v in overall.items()},
    }
    out_path = STATIS_DIR / f"{model}_longbench100_metrics.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
