#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多模态检索结果分析：分数 + 数据分布
📁 输入: /storage/.../docs_qa/hop{1,2,3}/{1k,2k,...}/
📊 输出: 评估指标趋势图 + 数据量统计 + 汇总表格
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ================== 🔧 配置 ==================
BASE_DIR = "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/Qwen3-VL-Embedding-2B/docs_qa_random"
OUTPUT_DIR = "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/analysis/retrieval_results_random"

HOPS = ["hop1_random", "hop2_random", "hop3_random"]
LENGTHS = ["1k", "2k", "4k", "8k", "16k", "32k"]
LENGTH_VALUES = [1024, 2048, 4096, 8192, 16384, 32768]

# 评估指标（按重要性排序）
METRICS = [
    "hit@1", "hit@5", "hit@10",
    "ndcg_linear@5", "ndcg_linear@10",
    "mrr@10", "recall@5", "recall@10",
    "precision@1", "precision@5", "precision@10"
]

# 颜色方案
COLORS = {'hop1_random': '#2E86AB', 'hop2_random': '#A23B72', 'hit3_random': '#F18F01'}
MARKERS = {'hop1_random': 'o', 'hop2_random': 's', 'hop3_random': '^'}
# ============================================

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.3)


def count_jsonl_lines(filepath: Path) -> int:
    """统计 JSONL 文件行数"""
    if not filepath.exists():
        return 0
    with open(filepath, 'r', encoding='utf-8') as f:
        return sum(1 for _ in f)


def load_metrics(metrics_path: Path) -> Dict[str, float]:
    """加载并解析 metrics.json"""
    if not metrics_path.exists():
        return {}
    
    with open(metrics_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 转换为 float，处理字符串值
    return {k: float(v) if isinstance(v, str) else v for k, v in data.items()}


def collect_all_data() -> pd.DataFrame:
    """收集所有评估结果和数据统计"""
    records = []
    
    print("🔍 扫描目录结构...")
    print("="*80)
    
    for hop in HOPS:
        hop_dir = Path(BASE_DIR) / hop
        if not hop_dir.exists():
            print(f"⚠️  跳过: {hop_dir} (不存在)")
            continue
        
        for length, length_val in zip(LENGTHS, LENGTH_VALUES):
            subdir = hop_dir / length
            if not subdir.exists():
                continue
            
            # 文件路径
            metrics_path = subdir / "metrics.json"
            cand_path = subdir / "cand.jsonl"
            qry_path = subdir / "qry.jsonl"  # 注意：可能是 qry.jsonl 或 query.jsonl
            
            # 加载指标
            metrics = load_metrics(metrics_path)
            if not metrics:
                print(f"⚠️  无有效指标: {metrics_path}")
                continue
            
            # 统计数据量
            cand_count = count_jsonl_lines(cand_path)
            qry_count = count_jsonl_lines(qry_path)
            
            # 构建记录
            record = {
                'hop': hop,
                'length': length,
                'length_value': length_val,
                'qry_count': qry_count,
                'cand_count': cand_count,
                'cands_per_query': cand_count / qry_count if qry_count > 0 else 0,
            }
            # 添加评估指标
            for metric in METRICS:
                record[metric] = metrics.get(metric, None)
            
            records.append(record)
            print(f"✅ {hop}/{length:4s}: qry={qry_count:4d}, cand={cand_count:5d}, hit@1={metrics.get('hit@1', 0):5.2f}%")
    
    print("="*80)
    print(f"📊 共收集 {len(records)} 条记录")
    
    return pd.DataFrame(records)


def plot_metric_trend(df: pd.DataFrame, metric: str, output_dir: Path):
    """绘制单个指标随长度变化的趋势图"""
    fig, ax = plt.subplots(figsize=(9, 6))
    
    for hop in HOPS:
        hop_data = df[df['hop'] == hop].sort_values('length_value')
        if hop_data.empty or hop_data[metric].isna().all():
            continue
        
        values = hop_data[metric].dropna()
        if len(values) == 0:
            continue
            
        ax.plot(hop_data['length'], values,
                marker=MARKERS[hop], markersize=9, linewidth=2.5,
                label=hop.upper(), color=COLORS.get(hop, '#333'), alpha=0.9)
    
    # 格式化指标名称用于标题
    metric_title = metric.replace('@', '@').replace('_', ' ').title()
    
    ax.set_xlabel('Target Length (K tokens)', fontsize=13, fontweight='bold')
    ax.set_ylabel(metric_title, fontsize=13, fontweight='bold')
    ax.set_title(f'{metric_title} vs Context Length', fontsize=15, fontweight='bold', pad=15)
    ax.legend(loc='best', frameon=True, fancybox=False, edgecolor='black', fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)
    
    # y 轴范围（百分比指标）
    if any(k in metric.lower() for k in ['hit', 'ndcg', 'precision', 'recall', 'mrr']):
        ax.set_ylim(0, 100)
    
    plt.tight_layout()
    
    # 保存
    safe_name = metric.replace('@', '_').replace('/', '_')
    plt.savefig(output_dir / f'{safe_name}_trend.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / f'{safe_name}_trend.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_data_distribution(df: pd.DataFrame, output_dir: Path):
    """绘制数据量分布图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 左图：Query 数量
    ax1 = axes[0]
    for hop in HOPS:
        hop_data = df[df['hop'] == hop].sort_values('length_value')
        if hop_data.empty:
            continue
        ax1.plot(hop_data['length'], hop_data['qry_count'],
                marker=MARKERS[hop], markersize=8, linewidth=2.5,
                label=hop.upper(), color=COLORS.get(hop, '#333'))
    
    ax1.set_xlabel('Target Length (K tokens)', fontsize=12)
    ax1.set_ylabel('Number of Queries', fontsize=12)
    ax1.set_title('(a) Query Count by Length', fontsize=13, fontweight='bold')
    ax1.legend(loc='best', frameon=True)
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    # 右图：平均候选数/查询
    ax2 = axes[1]
    for hop in HOPS:
        hop_data = df[df['hop'] == hop].sort_values('length_value')
        if hop_data.empty:
            continue
        ax2.plot(hop_data['length'], hop_data['cands_per_query'],
                marker=MARKERS[hop], markersize=8, linewidth=2.5,
                label=hop.upper(), color=COLORS.get(hop, '#333'))
    
    ax2.set_xlabel('Target Length (K tokens)', fontsize=12)
    ax2.set_ylabel('Avg Candidates per Query', fontsize=12)
    ax2.set_title('(b) Candidates per Query by Length', fontsize=13, fontweight='bold')
    ax2.legend(loc='best', frameon=True)
    ax2.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'data_distribution.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / 'data_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ 保存: data_distribution.pdf/png")


def plot_heatmap(df: pd.DataFrame, metric: str, output_dir: Path):
    """绘制 Hop × Length 热力图"""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # 准备数据矩阵
    heatmap_data = df.pivot(index='hop', columns='length', values=metric)
    
    # 绘制
    sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='YlOrRd',
                linewidths=0.5, linecolor='gray',
                cbar_kws={'label': metric}, ax=ax,
                annot_kws={'fontsize': 9, 'weight': 'bold'})
    
    ax.set_xlabel('Target Length (K tokens)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Hop', fontsize=12, fontweight='bold')
    metric_title = metric.replace('@', '@').replace('_', ' ').title()
    ax.set_title(f'{metric_title}: Hop × Length', fontsize=14, fontweight='bold', pad=15)
    
    plt.tight_layout()
    
    safe_name = metric.replace('@', '_').replace('/', '_')
    plt.savefig(output_dir / f'{safe_name}_heatmap.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / f'{safe_name}_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()


def generate_summary_table(df: pd.DataFrame, output_dir: Path):
    """生成汇总表格（Markdown + CSV）"""
    
    # CSV 导出
    df.to_csv(output_dir / "full_results.csv", index=False)
    
    # Markdown 报告
    report_file = output_dir / "summary_report.md"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("# 📊 多模态检索结果汇总报告\n\n")
        f.write(f"**Base Directory**: `{BASE_DIR}`\n\n")
        
        # 核心指标汇总
        f.write("## 🎯 核心指标 (Hit@1 / NDCG@10 / MRR@10)\n\n")
        f.write("| Hop | Length | Hit@1 | NDCG@10 | MRR@10 | Queries | Cands |\n")
        f.write("|-----|--------|-------|---------|--------|---------|-------|\n")
        
        for _, row in df.iterrows():
            f.write(f"| {row['hop']} | {row['length']} | "
                   f"{row.get('hit@1', 0):.2f} | "
                   f"{row.get('ndcg_linear@10', 0):.2f} | "
                   f"{row.get('mrr@10', 0):.2f} | "
                   f"{row['qry_count']} | {row['cand_count']} |\n")
        
        f.write("\n## 📈 按 Hop 汇总（平均指标）\n\n")
        f.write("| Hop | Avg Hit@1 | Avg NDCG@10 | Avg MRR@10 | Total Queries |\n")
        f.write("|-----|-----------|-------------|------------|---------------|\n")
        
        for hop in HOPS:
            hop_df = df[df['hop'] == hop]
            if hop_df.empty:
                continue
            f.write(f"| {hop} | "
                   f"{hop_df['hit@1'].mean():.2f} | "
                   f"{hop_df['ndcg_linear@10'].mean():.2f} | "
                   f"{hop_df['mrr@10'].mean():.2f} | "
                   f"{hop_df['qry_count'].sum():,} |\n")
        
        f.write("\n## 📏 按 Length 汇总（平均指标）\n\n")
        f.write("| Length | Avg Hit@1 | Avg NDCG@10 | Avg MRR@10 | Total Queries |\n")
        f.write("|--------|-----------|-------------|------------|---------------|\n")
        
        for length in LENGTHS:
            len_df = df[df['length'] == length]
            if len_df.empty:
                continue
            f.write(f"| {length} | "
                   f"{len_df['hit@1'].mean():.2f} | "
                   f"{len_df['ndcg_linear@10'].mean():.2f} | "
                   f"{len_df['mrr@10'].mean():.2f} | "
                   f"{len_df['qry_count'].sum():,} |\n")
    
    print(f"✅ 保存汇总报告: {report_file}")


def main():
    print("="*80)
    print("📊 多模态检索结果分析")
    print("="*80)
    
    # 创建输出目录
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 收集数据
    df = collect_all_data()
    
    if df.empty:
        print("❌ 未收集到数据！请检查路径配置")
        return
    
    # 保存原始数据
    df.to_csv(output_dir / "raw_data.csv", index=False)
    print(f"✅ 保存原始数据: {output_dir / 'raw_data.csv'}")
    
    # 🎨 生成图表
    print("\n🎨 生成图表...")
    
    # 1. 核心指标趋势图
    for metric in ["hit@1", "hit@5", "ndcg_linear@10", "mrr@10"]:
        if metric in df.columns and not df[metric].isna().all():
            plot_metric_trend(df, metric, output_dir)
            print(f"✅ 保存: {metric}_trend.pdf")
    
    # 2. 数据分布图
    plot_data_distribution(df, output_dir)
    
    # 3. 热力图（核心指标）
    for metric in ["hit@1", "ndcg_linear@10"]:
        if metric in df.columns and not df[metric].isna().all():
            plot_heatmap(df, metric, output_dir)
            print(f"✅ 保存: {metric}_heatmap.pdf")
    
    # 4. 汇总表格
    generate_summary_table(df, output_dir)
    
    # 📋 打印关键发现
    print("\n" + "="*80)
    print("🔍 关键发现")
    print("="*80)
    
    # 最佳配置
    best_hit1 = df.loc[df['hit@1'].idxmax()]
    print(f"🏆 最高 Hit@1: {best_hit1['hop']}/{best_hit1['length']} = {best_hit1['hit@1']:.2f}%")
    
    # Hop 对比
    print(f"\n📊 Hop 对比 (平均 Hit@1):")
    for hop in HOPS:
        avg = df[df['hop'] == hop]['hit@1'].mean()
        print(f"   {hop}: {avg:.2f}%")
    
    # 长度趋势
    print(f"\n📈 长度趋势 (平均 Hit@1):")
    for length in LENGTHS:
        avg = df[df['length'] == length]['hit@1'].mean()
        print(f"   {length}: {avg:.2f}%")
    
    print("="*80)
    print(f"\n🎉 分析完成！所有结果保存在: {output_dir}")
    print("="*80)


if __name__ == "__main__":
    main()