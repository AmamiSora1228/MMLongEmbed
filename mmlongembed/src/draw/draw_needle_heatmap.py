#!/usr/bin/env python3
"""
NeedleBench Heatmap Generator
Reads raw embeddings and instruction data to compute per-(length, depth, modality) accuracy,
then generates an SVG heatmap.
Usage: python draw_needle_heatmap.py [model_name]
Output: /storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/statis/{model}_needle_heatmap.svg
"""
import json, os, sys, math
import numpy as np
from pathlib import Path
from collections import defaultdict

OUTPUT_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs")
STATIS_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/statis")
DATA_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/instruction/vis_ground/needlebench")
STATIS_DIR.mkdir(parents=True, exist_ok=True)

LENGTHS = [256, 512, 1024, 2048, 4096, 8192, 16384, 30000]
LENGTH_LABELS = ["0.25k", "0.5k", "1k", "2k", "4k", "8k", "16k", "32k"]
DEPTHS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
DEPTH_LABELS = ["0%", "20%", "40%", "60%", "80%", "100%"]
MODALITIES = ["text", "image", "mix"]

def load_metadata():
    """Load instruction data: id -> {length, depth, modality, ground_truth}"""
    meta = {}
    path = DATA_DIR / "needlebench_binned.jsonl"
    if not path.exists():
        path = DATA_DIR / "needlebench.jsonl"
    with open(path) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                m = d["metadata"]
                meta[d["id"]] = {
                    "length": m["target_length"],
                    "depth": m["depth_ratio"],
                    "modality": m["bg_modality"],
                    "ground_truth": m["ground_truth"],
                }
    return meta

def load_embeddings(jsonl_path):
    """Load embeddings from jsonl: returns dict id -> np.array"""
    embs = {}
    with open(jsonl_path) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                embs[d["id"]] = np.array(d["embedding"], dtype=np.float32)
    return embs

def compute_hit_at_1(qry_embs, cand_embs, meta):
    """
    Compute Hit@1 for NeedleBench.
    Each query's ground truth is meta[qid]['ground_truth'].
    We compute similarity of all queries vs all candidates and check ranking.
    """
    qry_ids = list(qry_embs.keys())
    cand_ids = list(cand_embs.keys())

    qry_mat = np.stack([qry_embs[qid] for qid in qry_ids])  # N x D
    cand_mat = np.stack([cand_embs[cid] for cid in cand_ids])  # M x D

    # Normalize for cosine similarity
    qry_norm = qry_mat / (np.linalg.norm(qry_mat, axis=1, keepdims=True) + 1e-8)
    cand_norm = cand_mat / (np.linalg.norm(cand_mat, axis=1, keepdims=True) + 1e-8)

    sim = qry_norm @ cand_norm.T  # N x M

    # For each query, find rank of its ground truth candidate
    gt_ranks = []
    for i, qid in enumerate(qry_ids):
        gt_cid = meta[qid]["ground_truth"]
        if gt_cid not in cand_ids:
            continue
        j = cand_ids.index(gt_cid)
        # Rank: number of candidates with higher similarity
        rank = np.sum(sim[i] > sim[i, j]) + 1
        gt_ranks.append((qid, rank))

    return gt_ranks

def aggregate_by_config(gt_ranks, meta):
    """Aggregate Hit@1 by (length, depth, modality)."""
    cells = defaultdict(lambda: defaultdict(list))  # modality -> (length, depth) -> [0/1]
    for qid, rank in gt_ranks:
        m = meta[qid]
        hit = 1.0 if rank == 1 else 0.0
        cells[m["modality"]][(m["length"], m["depth"])].append(hit)

    # Average
    result = {}
    for mod in MODALITIES:
        result[mod] = {}
        for length in LENGTHS:
            result[mod][length] = {}
            for depth in DEPTHS:
                hits = cells[mod].get((length, depth), [])
                result[mod][length][depth] = sum(hits) / len(hits) * 100 if hits else None
    return result

def generate_svg(data, model_name):
    """Generate an SVG heatmap with 3 subplots (one per modality)."""
    n_rows = len(LENGTHS)
    n_cols = len(DEPTHS)
    cell_w = 70
    cell_h = 32
    margin_l = 70
    margin_t = 60
    margin_r = 20
    margin_b = 40
    mod_gap = 30
    mod_title_h = 25

    plot_w = margin_l + n_cols * cell_w + margin_r
    plot_h = margin_t + n_rows * cell_h + margin_b
    total_w = plot_w * 3 + mod_gap * 2
    total_h = plot_h + mod_title_h + 20

    def score_to_color(score):
        if score is None: return "#e2e8f0"
        # Red (0) -> Yellow (50) -> Green (100)
        if score < 50:
            t = score / 50.0
            r, g, b = 255, int(100 + 155 * t), int(100 + 155 * t)
        elif score < 80:
            t = (score - 50) / 30.0
            r, g, b = 255, 255, int(255 * (1 - t))
        else:
            t = min(1.0, (score - 80) / 20.0)
            r, g, b = int(255 * (1 - t)), 255, int(100 * (1 - t))
        return f"#{r:02x}{g:02x}{b:02x}"

    svg = []
    svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="{total_h}" viewBox="0 0 {total_w} {total_h}">')
    svg.append('<defs><style>')
    svg.append('.title { font-family: Arial, sans-serif; font-size: 16px; font-weight: bold; fill: #333; }')
    svg.append('.mod-title { font-family: Arial, sans-serif; font-size: 13px; font-weight: bold; fill: #2d3748; }')
    svg.append('.label { font-family: Arial, sans-serif; font-size: 10px; fill: #4a5568; }')
    svg.append('.score { font-family: Arial, sans-serif; font-size: 9px; fill: #000; text-anchor: middle; }')
    svg.append('</style></defs>')
    svg.append(f'<rect width="{total_w}" height="{total_h}" fill="#fafafa"/>')
    svg.append(f'<text x="{total_w/2}" y="25" text-anchor="middle" class="title">NeedleBench Heatmap — {model_name}</text>')

    for mi, mod in enumerate(MODALITIES):
        ox = mi * (plot_w + mod_gap)
        oy = mod_title_h + 10

        # Modality title
        svg.append(f'<text x="{ox + plot_w/2}" y="{oy}" text-anchor="middle" class="mod-title">{mod.upper()}</text>')
        oy += 20

        # Depth labels (top)
        for ci, dlabel in enumerate(DEPTH_LABELS):
            x = ox + margin_l + ci * cell_w + cell_w / 2
            svg.append(f'<text x="{x}" y="{oy + 15}" text-anchor="middle" class="label">{dlabel}</text>')

        # Length labels (left) + cells
        for ri, (length, llabel) in enumerate(zip(LENGTHS, LENGTH_LABELS)):
            y = oy + margin_t + ri * cell_h
            svg.append(f'<text x="{ox + margin_l - 8}" y="{y + cell_h/2 + 4}" text-anchor="end" class="label">{llabel}</text>')
            for ci, depth in enumerate(DEPTHS):
                x = ox + margin_l + ci * cell_w
                score = data[mod][length][depth]
                color = score_to_color(score)
                svg.append(f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" fill="{color}" stroke="#fff" stroke-width="1"/>')
                if score is not None:
                    svg.append(f'<text x="{x + cell_w/2}" y="{y + cell_h/2 + 4}" class="score">{score:.1f}</text>')

        # Axis labels
        svg.append(f'<text x="{ox + plot_w/2}" y="{oy + margin_t + n_rows * cell_h + 20}" text-anchor="middle" class="label">Depth</text>')
        svg.append(f'<text x="{ox + 15}" y="{oy + margin_t + n_rows * cell_h / 2}" text-anchor="middle" class="label" transform="rotate(-90, {ox + 15}, {oy + margin_t + n_rows * cell_h / 2})" >Length</text>')

    svg.append('</svg>')

    out_path = STATIS_DIR / f"{model_name}_needle_heatmap.svg"
    with open(out_path, "w") as f:
        f.write("\n".join(svg))
    print(f"NeedleBench heatmap saved to {out_path}")

def main():
    if len(sys.argv) > 1:
        model = sys.argv[1]
    else:
        model = "Qwen3-VL-Embedding-2B"

    model_dir = OUTPUT_DIR / model / "vis_ground" / "needlebench" / "needlebench"
    qry_path = model_dir / "qry.jsonl"
    cand_path = model_dir / "cand.jsonl"

    if not qry_path.exists() or not cand_path.exists():
        print(f"NeedleBench embeddings not found for {model}. Skipping.")
        return

    print(f"Loading metadata...")
    meta = load_metadata()
    print(f"  Loaded {len(meta)} samples")

    print(f"Loading query embeddings from {qry_path}...")
    qry_embs = load_embeddings(qry_path)
    print(f"  Loaded {len(qry_embs)} queries")

    print(f"Loading candidate embeddings from {cand_path}...")
    cand_embs = load_embeddings(cand_path)
    print(f"  Loaded {len(cand_embs)} candidates")

    print("Computing Hit@1...")
    gt_ranks = compute_hit_at_1(qry_embs, cand_embs, meta)
    print(f"  Evaluated {len(gt_ranks)} queries")

    print("Aggregating by config...")
    data = aggregate_by_config(gt_ranks, meta)

    print("Generating SVG...")
    generate_svg(data, model)

if __name__ == "__main__":
    main()
