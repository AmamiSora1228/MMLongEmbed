#!/usr/bin/env python3
"""
统计 MMLongEmbed instruction 数据的长度和数量分布，生成统计图。
参考 LongBench-v2 论文风格。
"""
import json, os, re
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer

INSTR_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/instruction")
OUTPUT_DIR = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/statis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 初始化 tokenizer
TOKENIZER = AutoTokenizer.from_pretrained(
    "/storage/hf_models/Qwen3-8B", trust_remote_code=True
)

# 任务分类映射
TASK_GROUPS = {
    "log_summar": "逻辑摘要",
    "mul_reason": "多源推理",
    "tem_summar": "时序摘要",
    "vis_ground": "视觉定位",
}


def compute_text_tok(text):
    return len(TOKENIZER.encode(text, add_special_tokens=False))


def compute_img_tok(img_path):
    """图片按 (width * height) / 1024 计算 token"""
    from PIL import Image
    try:
        with Image.open(img_path) as img:
            return (img.size[0] * img.size[1]) // 1024
    except:
        return 600


def count_candidate_tok(cand_list, image_root=None):
    """计算候选内容总 token 数"""
    total = 0
    for item in cand_list:
        if item.get("type") == "text":
            total += compute_text_tok(item.get("text", ""))
        elif item.get("type") == "image":
            img_path = item.get("image", "")
            if image_root and not img_path.startswith("/"):
                img_path = str(image_root / img_path)
            elif not img_path.startswith("/"):
                # 尝试在 data/images 下找
                candidate = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/images") / img_path
                if candidate.exists():
                    img_path = str(candidate)
            total += compute_img_tok(img_path)
    return total


def extract_task_info(file_path):
    """从路径提取任务信息"""
    parts = file_path.relative_to(INSTR_DIR).parts
    if len(parts) < 2:
        return None, None, None

    group = parts[0]  # log_summar, mul_reason, etc.
    task = parts[1] if len(parts) > 1 else "unknown"
    filename = parts[-1]

    # 解析子集名
    subset = filename.replace(".jsonl", "")
    # 排除 backup 和原始数据文件
    if "backup" in subset or subset in ["LongBench", "data", "test"]:
        return None, None, None

    # 排除原始 longbench data 子目录下的文件
    if "longbench/data/" in str(file_path):
        return None, None, None

    return group, task, subset


def collect_stats():
    """收集所有 instruction 数据的统计信息"""
    stats = []

    for jsonl_file in INSTR_DIR.rglob("*.jsonl"):
        group, task, subset = extract_task_info(jsonl_file)
        if group is None:
            continue

        count = 0
        tok_lengths = []
        query_toks = []

        with open(jsonl_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except:
                    continue

                count += 1

                # Query token 长度
                q_tok = 0
                for q in d.get("query", []):
                    if q.get("type") == "text":
                        q_tok += compute_text_tok(q.get("text", ""))
                query_toks.append(q_tok)

                # 正候选（ground_truth 对应的 candidate）token 长度
                metadata = d.get("metadata", {})
                gt = metadata.get("ground_truth", "")
                cids = metadata.get("candidate_ids", [])

                candidates = d.get("candidates", [])
                if isinstance(candidates[0], list):
                    # 每个候选是列表（如 MMLongBench 的图片列表）
                    for i, cid in enumerate(cids):
                        if i < len(candidates) and cid == gt:
                            tok = count_candidate_tok(candidates[i])
                            tok_lengths.append(tok)
                            break
                else:
                    # 每个候选是 dict
                    for i, cid in enumerate(cids):
                        if i < len(candidates) and cid == gt:
                            tok = count_candidate_tok([candidates[i]])
                            tok_lengths.append(tok)
                            break

        if count > 0:
            stats.append({
                "group": group,
                "task": task,
                "subset": subset,
                "count": count,
                "avg_query_tok": np.mean(query_toks) if query_toks else 0,
                "avg_cand_tok": np.mean(tok_lengths) if tok_lengths else 0,
                "min_cand_tok": min(tok_lengths) if tok_lengths else 0,
                "max_cand_tok": max(tok_lengths) if tok_lengths else 0,
                "median_cand_tok": np.median(tok_lengths) if tok_lengths else 0,
                "tok_lengths": tok_lengths,
            })

    return stats


def draw_length_distribution(stats):
    """画长度分布图（参考 LongBench-v2 风格）"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("MMLongEmbed Instruction Data Statistics", fontsize=16, fontweight="bold")

    # === 图1: 各子集样本数量柱状图 ===
    ax1 = axes[0, 0]
    labels = [f"{s['task']}\n{s['subset']}" for s in stats]
    counts = [s["count"] for s in stats]
    colors = plt.cm.tab20(np.linspace(0, 1, len(stats)))

    bars = ax1.bar(range(len(stats)), counts, color=colors)
    ax1.set_xlabel("Subset")
    ax1.set_ylabel("Sample Count")
    ax1.set_title("Sample Count per Subset")
    ax1.set_xticks(range(len(stats)))
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)

    # 在柱子上标注数值
    for bar, count in zip(bars, counts):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                str(count), ha="center", va="bottom", fontsize=6)

    # === 图2: 候选长度分布直方图（按桶分组） ===
    ax2 = axes[0, 1]
    bucket_colors = {"8k": "#3498db", "16k": "#e74c3c", "32k": "#2ecc71"}

    all_toks = []
    all_labels = []
    for s in stats:
        bucket = "other"
        for b in ["8k", "16k", "32k"]:
            if b in s["subset"]:
                bucket = b
                break
        if bucket != "other" and s["tok_lengths"]:
            all_toks.extend(s["tok_lengths"])
            all_labels.extend([bucket] * len(s["tok_lengths"]))

    if all_toks:
        buckets_data = defaultdict(list)
        for tok, label in zip(all_toks, all_labels):
            buckets_data[label].append(tok)

        for bucket in ["8k", "16k", "32k"]:
            if bucket in buckets_data:
                ax2.hist(buckets_data[bucket], bins=30, alpha=0.6,
                        label=f"{bucket} (n={len(buckets_data[bucket])})",
                        color=bucket_colors.get(bucket, "gray"))

    ax2.set_xlabel("Candidate Token Length")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Candidate Length Distribution by Bucket")
    ax2.legend()
    ax2.axvline(x=8000, color="#3498db", linestyle="--", alpha=0.5)
    ax2.axvline(x=16000, color="#e74c3c", linestyle="--", alpha=0.5)
    ax2.axvline(x=32000, color="#2ecc71", linestyle="--", alpha=0.5)

    # === 图3: 各任务平均候选长度 ===
    ax3 = axes[1, 0]
    task_groups = defaultdict(list)
    for s in stats:
        key = f"{s['group']}/{s['task']}"
        task_groups[key].extend(s["tok_lengths"])

    task_names = []
    task_avgs = []
    task_counts = []
    for name, toks in sorted(task_groups.items()):
        task_names.append(name)
        task_avgs.append(np.mean(toks) if toks else 0)
        task_counts.append(len(toks))

    bars = ax3.barh(range(len(task_names)), task_avgs, color=plt.cm.Set3(np.linspace(0, 1, len(task_names))))
    ax3.set_yticks(range(len(task_names)))
    ax3.set_yticklabels(task_names, fontsize=8)
    ax3.set_xlabel("Average Candidate Token Length")
    ax3.set_title("Average Candidate Length by Task")

    for i, (bar, count) in enumerate(zip(bars, task_counts)):
        ax3.text(bar.get_width() + 100, bar.get_y() + bar.get_height()/2,
                f"n={count}", va="center", fontsize=7)

    # === 图4: Query 长度 vs 候选长度散点图 ===
    ax4 = axes[1, 1]
    for s in stats:
        if s["tok_lengths"]:
            q_toks = [s["avg_query_tok"]] * len(s["tok_lengths"])
            ax4.scatter(q_toks, s["tok_lengths"], alpha=0.3, s=10,
                       label=f"{s['task']}/{s['subset']}")

    ax4.set_xlabel("Query Token Length (avg)")
    ax4.set_ylabel("Candidate Token Length")
    ax4.set_title("Query Length vs Candidate Length")

    plt.tight_layout()
    output_path = OUTPUT_DIR / "instruction_stats.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved figure to {output_path}")
    plt.close()


def print_table(stats):
    """打印统计表格"""
    print("\n" + "="*100)
    print(f"{'Group':<15} {'Task':<15} {'Subset':<20} {'Count':<8} {'Avg Query':<12} {'Avg Cand':<12} {'Min Cand':<10} {'Max Cand':<10} {'Median':<10}")
    print("="*100)

    total = 0
    for s in sorted(stats, key=lambda x: (x["group"], x["task"], x["subset"])):
        print(f"{s['group']:<15} {s['task']:<15} {s['subset']:<20} {s['count']:<8} "
              f"{s['avg_query_tok']:<12.1f} {s['avg_cand_tok']:<12.1f} "
              f"{s['min_cand_tok']:<10} {s['max_cand_tok']:<10} {s['median_cand_tok']:<10.1f}")
        total += s["count"]

    print("="*100)
    print(f"Total samples: {total}")


def main():
    print("Collecting instruction data statistics...")
    stats = collect_stats()
    print(f"Found {len(stats)} subsets")

    print_table(stats)
    draw_length_distribution(stats)

    # 保存 JSON 统计
    stats_path = OUTPUT_DIR / "instruction_stats.json"
    # 移除 tok_lengths 数组（太大）
    stats_summary = [{k: v for k, v in s.items() if k != "tok_lengths"} for s in stats]
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats_summary, f, indent=2, ensure_ascii=False)
    print(f"Saved stats JSON to {stats_path}")


if __name__ == "__main__":
    main()
