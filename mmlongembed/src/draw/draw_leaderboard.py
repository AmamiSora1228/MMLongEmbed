#!/usr/bin/env python3
"""
SVG Leaderboard Generator (3-level header style)
Generates an SVG ranking table with merged group/subgroup headers.
Usage: python draw_leaderboard.py
Output: /storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/statis/leaderboard.svg
"""
import json, os, re
from pathlib import Path

OUTPUT_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs")
STATIS_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/statis")
STATIS_DIR.mkdir(parents=True, exist_ok=True)

# (task_group, task_name, display_name, is_real_task)
TASKS = [
    ("vis_ground", "needlebench", "NeedleBench", False),
    ("vis_ground", "mmniah",       "MM-NIAH",     False),
    ("mul_reason", "mmdocrag",     "MMDocRAG",    True),
    ("mul_reason", "hotpotqa",     "HotpotQA",    True),
    ("log_summar", "longbench",    "LongBench",   True),
    ("log_summar", "mmlongbench",  "MMLongBench", True),
    ("tem_summar", "youkudc",      "YoukuDC",     True),
    ("tem_summar", "activitynet",  "ActivityNetCaptions", True),
]

GROUP_NAMES = {
    "vis_ground": "Visual Grounding",
    "mul_reason": "Multi-Source Reasoning",
    "log_summar": "Logical Summarization",
    "tem_summar": "Temporal Summarization",
}

def parse_metric(val):
    if val is None: return None
    try: return float(val)
    except: return None

def collect_scores():
    models = sorted([d.name for d in OUTPUT_DIR.iterdir() if d.is_dir()])
    data = {m: {} for m in models}

    for model in models:
        model_dir = OUTPUT_DIR / model
        for tg, tn, disp, is_real in TASKS:
            if is_real:
                for mode in ["easy", "hard"]:
                    scores = []
                    for bucket in ["8k", "16k", "32k"]:
                        path = model_dir / tg / tn / f"{mode}{bucket}" / "metrics.json"
                        if path.exists():
                            with open(path) as f:
                                metrics = json.load(f)
                            score = parse_metric(metrics.get("hit@1"))
                            if score is not None:
                                scores.append(score)
                    if scores:
                        data[model][(tg, tn, mode)] = sum(scores) / len(scores)
            else:
                # Synthetic tasks: single score (merge easy/hard display)
                scores = []
                for subpath in ["test", tn]:
                    path = model_dir / tg / tn / subpath / "metrics.json"
                    if path.exists():
                        with open(path) as f:
                            metrics = json.load(f)
                        score = parse_metric(metrics.get("hit@1"))
                        if score is not None:
                            scores.append(score)
                        break
                if scores:
                    data[model][(tg, tn, "merged")] = sum(scores) / len(scores)

    return data

def score_to_color(score):
    if score is None: return "#f0f0f0"
    if score < 40:
        t = score / 40.0
        r, g, b = 255, int(180 + 75 * t), int(180 + 75 * t)
    elif score < 60:
        t = (score - 40) / 20.0
        r, g, b = 255, int(230 + 25 * t), int(180 * (1 - t))
    elif score < 80:
        t = (score - 60) / 20.0
        r, g, b = int(255 * (1 - t * 0.5)), 255, int(100 * (1 - t))
    else:
        t = min(1.0, (score - 80) / 20.0)
        r, g, b = int(200 * (1 - t)), 255, int(200 * (1 - t) + 55 * t)
    return f"#{r:02x}{g:02x}{b:02x}"

def generate_svg(data):
    models = list(data.keys())
    model_avgs = {}
    for m in models:
        vals = [v for v in data[m].values() if v is not None]
        if vals:
            model_avgs[m] = sum(vals) / len(vals)
    sorted_models = sorted(model_avgs.keys(), key=lambda m: model_avgs[m], reverse=True)

    if not sorted_models:
        print("No data found!")
        return

    # Column definitions
    model_w = 220
    avg_w = 70
    col_w = 58   # per Easy/Hard column
    pad = 3

    # Build group structure
    groups = {}
    for tg, tn, disp, is_real in TASKS:
        groups.setdefault(tg, []).append((tn, disp, is_real))

    # Total columns = model + avg + 2 per task
    n_data_cols = len(TASKS) * 2
    width = pad + model_w + avg_w + n_data_cols * col_w + pad

    # Row heights
    title_h = 40
    group_h = 28   # level 1: Visual Grounding etc
    task_h = 24    # level 2: NeedleBench etc
    mode_h = 22    # level 3: Easy Hard
    row_h = 34     # data row
    n_models = len(sorted_models)
    height = title_h + group_h + task_h + mode_h + n_models * row_h + pad * 2

    svg = []
    svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">')
    svg.append('<defs><style>')
    svg.append('.title { font-family: Arial, sans-serif; font-size: 17px; font-weight: bold; fill: #1a202c; }')
    svg.append('.group-txt { font-family: Arial, sans-serif; font-size: 12px; font-weight: bold; fill: #fff; }')
    svg.append('.task-txt { font-family: Arial, sans-serif; font-size: 11px; font-weight: bold; fill: #fff; }')
    svg.append('.mode-txt { font-family: Arial, sans-serif; font-size: 10px; fill: #2d3748; }')
    svg.append('.model-txt { font-family: Arial, sans-serif; font-size: 12px; fill: #1a202c; }')
    svg.append('.score-txt { font-family: Arial, sans-serif; font-size: 10px; fill: #1a202c; text-anchor: middle; }')
    svg.append('.avg-txt { font-family: Arial, sans-serif; font-size: 11px; font-weight: bold; fill: #1a202c; text-anchor: middle; }')
    svg.append('.avg-val { font-family: Arial, sans-serif; font-size: 12px; font-weight: bold; fill: #1a202c; text-anchor: middle; }')
    svg.append('</style></defs>')
    svg.append(f'<rect width="{width}" height="{height}" fill="#ffffff"/>')

    # Title
    svg.append(f'<text x="{width/2}" y="26" text-anchor="middle" class="title">MMLongEmbed Leaderboard</text>')

    # ---- Level 1: Group headers (Visual Grounding, etc) ----
    x = pad + model_w + avg_w
    for tg, tasks_in_group in groups.items():
        gw = len(tasks_in_group) * 2 * col_w
        # Teal color matching the reference image
        svg.append(f'<rect x="{x}" y="{title_h}" width="{gw}" height="{group_h}" fill="#00bfa5" rx="2"/>')
        svg.append(f'<text x="{x + gw/2}" y="{title_h + group_h/2 + 4}" text-anchor="middle" class="group-txt">{GROUP_NAMES[tg]}</text>')
        x += gw

    # ---- Level 2: Task headers (NeedleBench, MM-NIAH, etc) ----
    x = pad + model_w + avg_w
    for tg, tn, disp, is_real in TASKS:
        tw = 2 * col_w
        svg.append(f'<rect x="{x}" y="{title_h + group_h}" width="{tw}" height="{task_h}" fill="#26a69a" rx="1"/>')
        # Truncate long names
        d = disp if len(disp) <= 14 else disp[:12] + ".."
        svg.append(f'<text x="{x + tw/2}" y="{title_h + group_h + task_h/2 + 4}" text-anchor="middle" class="task-txt">{d}</text>')
        x += tw

    # ---- Level 3: Easy / Hard headers ----
    x = pad + model_w + avg_w
    y_mode = title_h + group_h + task_h
    for tg, tn, disp, is_real in TASKS:
        for mode_label in ["Easy", "Hard"]:
            bg = "#b2dfdb" if mode_label == "Easy" else "#80cbc4"
            svg.append(f'<rect x="{x}" y="{y_mode}" width="{col_w}" height="{mode_h}" fill="{bg}" stroke="#fff" stroke-width="0.5"/>')
            svg.append(f'<text x="{x + col_w/2}" y="{y_mode + mode_h/2 + 3}" text-anchor="middle" class="mode-txt">{mode_label}</text>')
            x += col_w

    # ---- Model / overall headers (left side, vertically merged) ----
    header_y = title_h
    header_h_total = group_h + task_h + mode_h
    # Model header
    svg.append(f'<rect x="{pad}" y="{header_y}" width="{model_w}" height="{header_h_total}" fill="#00bfa5" rx="2"/>')
    svg.append(f'<text x="{pad + model_w/2}" y="{header_y + header_h_total/2 + 5}" text-anchor="middle" class="group-txt">Model</text>')
    # Overall header
    svg.append(f'<rect x="{pad + model_w}" y="{header_y}" width="{avg_w}" height="{header_h_total}" fill="#00897b" rx="2"/>')
    svg.append(f'<text x="{pad + model_w + avg_w/2}" y="{header_y + header_h_total/2 + 5}" text-anchor="middle" class="group-txt">Avg</text>')

    # ---- Data rows ----
    for ri, model in enumerate(sorted_models):
        y = title_h + group_h + task_h + mode_h + ri * row_h
        bg = "#ffffff" if ri % 2 == 0 else "#f5f5f5"
        svg.append(f'<rect x="0" y="{y}" width="{width}" height="{row_h}" fill="{bg}" stroke="#e0e0e0" stroke-width="0.5"/>')

        # Model name
        mname = model if len(model) <= 30 else model[:27] + "..."
        svg.append(f'<text x="{pad + 8}" y="{y + row_h/2 + 4}" class="model-txt">{mname}</text>')

        # Overall avg
        avg = model_avgs[model]
        svg.append(f'<text x="{pad + model_w + avg_w/2}" y="{y + row_h/2 + 4}" class="avg-val">{avg:.1f}</text>')

        # Task scores
        x = pad + model_w + avg_w
        for tg, tn, disp, is_real in TASKS:
            if is_real:
                for mode in ["easy", "hard"]:
                    score = data[model].get((tg, tn, mode))
                    color = score_to_color(score)
                    svg.append(f'<rect x="{x}" y="{y}" width="{col_w}" height="{row_h}" fill="{color}" stroke="#fff" stroke-width="0.5"/>')
                    txt = f"{score:.1f}" if score is not None else "—"
                    svg.append(f'<text x="{x + col_w/2}" y="{y + row_h/2 + 4}" class="score-txt">{txt}</text>')
                    x += col_w
            else:
                # Synthetic task: merge Easy+Hard into one wide cell
                score = data[model].get((tg, tn, "merged"))
                color = score_to_color(score)
                tw = 2 * col_w
                svg.append(f'<rect x="{x}" y="{y}" width="{tw}" height="{row_h}" fill="{color}" stroke="#fff" stroke-width="0.5"/>')
                txt = f"{score:.1f}" if score is not None else "—"
                svg.append(f'<text x="{x + tw/2}" y="{y + row_h/2 + 4}" class="score-txt">{txt}</text>')
                x += tw

    svg.append('</svg>')

    svg_path = STATIS_DIR / "leaderboard.svg"
    with open(svg_path, "w") as f:
        f.write("\n".join(svg))
    print(f"Leaderboard saved to {svg_path}")

if __name__ == "__main__":
    data = collect_scores()
    generate_svg(data)
