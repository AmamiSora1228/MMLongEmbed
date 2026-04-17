#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
按 hop 固定行数截断数据集（最终修复版）
✅ 计算 cand_token_lengths 的数值总和（不是列表长度）
✅ 正确按长度排序：1k → 2k → 4k → 8k → 16k → 28k
✅ 添加总数统计：每个文件/每个 hop/全局的 cand token 总和
"""

import os
import json
import random
import logging
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# 🔧 ================= 配置 =================
BASE_DIR = "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/instruction/docs_qa"
RANDOM_SEED = 42

HOP_TARGET_MAP = {
    "hop1": 480,
    "hop2": 240,
    "hop3": 80,
}

# 🔥 长度排序映射（避免字符串排序错误）
LENGTH_ORDER = {
    "1k": 1, "2k": 2, "4k": 3, "8k": 4, "16k": 5, "28k": 6, "32k": 7
}

OUTPUT_DETAILED_STATS = True
# ==========================================


@dataclass
class FileStats:
    """单文件统计信息"""
    filename: str
    length_key: str
    original_count: int
    final_count: int
    
    # 🔥 关键：cand_token_lengths 的数值总和（不是列表长度！）
    sum_cand_tokens_before: int = 0
    sum_cand_tokens_after: int = 0
    
    # 辅助统计
    avg_cand_count_before: float = 0  # 平均每个样本的候选数（列表长度）
    avg_cand_count_after: float = 0
    
    @property
    def sort_key(self) -> Tuple[int, int]:
        return (LENGTH_ORDER.get(self.length_key, 99), self.filename)


def get_cand_token_values(line: str) -> List[int]:
    """
    从 JSONL 行提取 cand_token_lengths 的数值列表
    例如: [604, 604, 604]
    失败返回空列表
    """
    try:
        item = json.loads(line.strip())
        return item.get("dataset_infos", {}).get("cand_token_lengths", [])
    except Exception:
        return []


def compute_token_stats(lines: List[str]) -> Tuple[int, float]:
    """
    计算 cand_token_lengths 的：
    1. 数值总和（sum of values）
    2. 平均候选数（avg count of candidates per sample）
    """
    total_tokens = 0
    total_counts = 0
    
    for line in lines:
        values = get_cand_token_values(line)
        if values:
            total_tokens += sum(values)  # 🔥 数值求和
            total_counts += len(values)   # 候选数量
    
    avg_count = total_counts / len(lines) if lines else 0
    return total_tokens, avg_count


def extract_length_key(filename: str) -> str:
    """从文件名提取长度键：1k.jsonl → "1k" """
    stem = Path(filename).stem
    return stem if stem in LENGTH_ORDER else "unknown"


def align_subfolder(subdir: Path) -> List[FileStats]:
    """处理单个子文件夹"""
    jsonl_files = sorted(subdir.glob("*.jsonl"))
    if not jsonl_files:
        logger.info(f"⏭️  Skip {subdir.name}: 无 .jsonl 文件")
        return []

    if subdir.name not in HOP_TARGET_MAP:
        logger.info(f"⏭️  Skip {subdir.name}: 未配置目标行数")
        return []

    target_lines = HOP_TARGET_MAP[subdir.name]
    logger.info(f"📁 [{subdir.name}] {len(jsonl_files)} 文件 | 目标: {target_lines} 行")

    rng = random.Random(RANDOM_SEED + hash(subdir.name))
    file_stats_list: List[FileStats] = []

    for f in jsonl_files:
        try:
            length_key = extract_length_key(f.name)
            
            # 1️⃣ 读取所有行
            with open(f, 'r', encoding='utf-8') as fh:
                all_lines = fh.readlines()
            
            original_count = len(all_lines)
            
            # 2️⃣ 计算原始统计（🔥 数值总和）
            sum_tokens_before, avg_count_before = compute_token_stats(all_lines)
            
            # 3️⃣ 判断是否需要截断
            if original_count <= target_lines:
                stats = FileStats(
                    filename=f.name,
                    length_key=length_key,
                    original_count=original_count,
                    final_count=original_count,
                    sum_cand_tokens_before=sum_tokens_before,
                    sum_cand_tokens_after=sum_tokens_before,
                    avg_cand_count_before=avg_count_before,
                    avg_cand_count_after=avg_count_before,
                )
                file_stats_list.append(stats)
                logger.info(f"  ✓  {f.name}: {original_count} 行 | cand tokens: {sum_tokens_before:,}")
                continue

            # 4️⃣ 🎯 构建排序键：优先保留 cand_token_lengths 数值和大的样本
            scored_lines: List[Tuple[int, float, str]] = []
            for line in all_lines:
                values = get_cand_token_values(line)
                token_sum = sum(values) if values else 0  # 🔥 用数值和作为优先级
                tiebreaker = rng.random()
                scored_lines.append((token_sum, tiebreaker, line))
            
            # 排序：token_sum 降序 → tiebreaker 升序
            scored_lines.sort(key=lambda x: (-x[0], x[1]))
            sampled = [line for _, _, line in scored_lines[:target_lines]]
            
            # 5️⃣ 计算采样后统计
            sum_tokens_after, avg_count_after = compute_token_stats(sampled)
            
            # 6️⃣ 💾 原子写入
            tmp_path = f.with_suffix('.tmp')
            with open(tmp_path, 'w', encoding='utf-8') as fout:
                fout.writelines(sampled)
            os.replace(tmp_path, f)
            
            # 7️⃣ 📊 记录统计
            stats = FileStats(
                filename=f.name,
                length_key=length_key,
                original_count=original_count,
                final_count=target_lines,
                sum_cand_tokens_before=sum_tokens_before,
                sum_cand_tokens_after=sum_tokens_after,
                avg_cand_count_before=avg_count_before,
                avg_cand_count_after=avg_count_after,
            )
            file_stats_list.append(stats)
            
            logger.info(f"  ✂️  {f.name}: {original_count}→{target_lines} | "
                       f"cand tokens: {sum_tokens_before:,}→{sum_tokens_after:,}")
            
        except Exception as e:
            logger.error(f"  ❌ {f.name}: {e}")
            tmp = f.with_suffix('.tmp')
            if tmp.exists():
                tmp.unlink()

    return file_stats_list


def format_number(n: int) -> str:
    """格式化大数字：1000 → 1,000；1000000 → 1.0M"""
    if n >= 1_000_000:
        return f"{n/1_000_000:.1f}M"
    elif n >= 1_000:
        return f"{n/1_000:.1f}K"
    else:
        return f"{n}"


def print_summary_table(all_stats: Dict[str, List[FileStats]]):
    """打印汇总表格（显示 cand_token_lengths 数值总和）"""
    print("\n" + "="*120)
    print("📊 cand_token_lengths 数值总和统计（按长度正确排序）")
    print("   说明: 'Cand Tokens' = 所有样本的 cand_token_lengths 数值之和")
    print("="*120)
    
    # 表头
    header = f"{'Hop':<8} {'File':<12} {'Rows':>6} {'Cand Tokens':>14} {'Avg Cand/Row':>14} {'Total Rows':>12}"
    print(header)
    print("-"*120)
    
    grand_total_tokens = 0
    grand_total_rows = 0
    
    for hop in sorted(all_stats.keys()):
        stats_list = all_stats[hop]
        if not stats_list:
            continue
        
        # 🔥 按长度键正确排序
        sorted_stats = sorted(stats_list, key=lambda s: s.sort_key)
        
        hop_total_tokens = 0
        hop_total_rows = 0
        
        for stats in sorted_stats:
            # 显示截断后的统计
            tokens = stats.sum_cand_tokens_after
            avg_count = stats.avg_cand_count_after if stats.avg_cand_count_after else stats.avg_cand_count_before
            
            row = f"{hop:<8} {stats.filename:<12} {stats.final_count:>6} {format_number(tokens):>14} {avg_count:>13.2f}"
            
            # 只在第一行显示该 hop 的累计
            if stats == sorted_stats[0]:
                row += f" {stats.final_count:>12}"
            else:
                row += f" {'-':>12}"
            
            print(row)
            hop_total_tokens += tokens
            hop_total_rows += stats.final_count
        
        grand_total_tokens += hop_total_tokens
        grand_total_rows += hop_total_rows
        
        # Hop 汇总行
        print(f"{'':<8} {'[SUM]':<12} {hop_total_rows:>6} {format_number(hop_total_tokens):>14} {'-':>13} {hop_total_rows:>12} ← {hop} 总计")
        print("-"*120)
    
    # 🌍 全局汇总
    print(f"\n🌍 全局汇总:")
    print(f"   📁 总文件数: {sum(len(lst) for lst in all_stats.values())}")
    print(f"   📄 总样本数: {grand_total_rows:,}")
    print(f"   🔢 总 cand tokens: {format_number(grand_total_tokens)} ({grand_total_tokens:,})")
    if grand_total_rows > 0:
        print(f"   📊 平均 cand tokens/样本: {grand_total_tokens / grand_total_rows:.1f}")
    
    print("="*120 + "\n")


def main():
    base = Path(BASE_DIR)
    if not base.exists():
        logger.error(f"❌ 目录不存在: {base}")
        return

    logger.info("="*70)
    logger.info(f"🚀 智能截断 + cand tokens 总和统计")
    logger.info(f"📂 基目录: {base}")
    logger.info(f"📋 目标配置: {HOP_TARGET_MAP}")
    logger.info(f"🔢 长度顺序: {' → '.join(LENGTH_ORDER.keys())}")
    logger.info(f"🎲 随机种子: {RANDOM_SEED}")
    logger.info("="*70)

    all_stats: Dict[str, List[FileStats]] = {}

    for subdir in sorted(base.iterdir()):
        if not subdir.is_dir():
            continue
        try:
            stats_list = align_subfolder(subdir)
            if stats_list:
                all_stats[subdir.name] = stats_list
        except Exception as e:
            logger.error(f"❌ {subdir.name}: {e}", exc_info=True)

    if OUTPUT_DETAILED_STATS and all_stats:
        print_summary_table(all_stats)

    logger.info("🎉 全部完成！")


if __name__ == "__main__":
    main()