#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import random
import logging
from pathlib import Path

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# 🔧 ================= 配置 =================
BASE_DIR = "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/instruction/docs_qa"
RANDOM_SEED = 42  # 🎲 固定种子保证结果可复现

# 🎯 hop文件夹 → 目标行数映射
HOP_TARGET_MAP = {
    "hop1": 480,
    "hop2": 240,
    "hop3": 80,
}
# ==========================================

def align_subfolder(subdir: Path) -> None:
    """处理单个子文件夹：随机截断到固定目标行数"""
    jsonl_files = sorted(subdir.glob("*.jsonl"))
    if not jsonl_files:
        logger.info(f"⏭️  Skip {subdir.name}: 无 .jsonl 文件")
        return

    # 检查是否有配置的目标行数
    if subdir.name not in HOP_TARGET_MAP:
        logger.info(f"⏭️  Skip {subdir.name}: 未在 HOP_TARGET_MAP 中配置目标行数")
        return

    target_lines = HOP_TARGET_MAP[subdir.name]
    logger.info(f"📁 [{subdir.name}] 共 {len(jsonl_files)} 个 .jsonl 文件 | 目标: {target_lines} 行")

    # 随机采样器：每个文件夹独立种子，保证可复现
    rng = random.Random(RANDOM_SEED + hash(subdir.name))

    modified = 0
    for f in jsonl_files:
        try:
            # 1️⃣ 统计行数
            with open(f, 'r', encoding='utf-8') as fh:
                original_count = sum(1 for _ in fh)
            
            if original_count <= target_lines:
                logger.info(f"  ✓  {f.name}: {original_count} 行 (≤目标，无需处理)")
                continue

            # 2️⃣ 🎲 读取所有行 + 随机采样目标行数
            with open(f, 'r', encoding='utf-8') as fh:
                all_lines = fh.readlines()
            
            # random.sample 保证不重复且均匀随机
            sampled = rng.sample(all_lines, target_lines)
            
            # 3️⃣ 写入临时文件
            tmp_path = f.with_suffix('.tmp')
            with open(tmp_path, 'w', encoding='utf-8') as fout:
                fout.writelines(sampled)
            
            # 4️⃣ 原子替换
            os.replace(tmp_path, f)
            logger.info(f"  ✂️  {f.name}: {original_count} → {target_lines} 行 (随机删除 {original_count - target_lines} 行)")
            modified += 1
            
        except Exception as e:
            logger.error(f"  ❌ 处理 {f.name} 失败: {e}")
            tmp_path = f.with_suffix('.tmp')
            if tmp_path.exists():
                tmp_path.unlink()  # 清理残留临时文件

    logger.info(f"  ✅ 完成: 修改了 {modified}/{len(jsonl_files)} 个文件，目标行数: {target_lines}\n")


def main():
    base = Path(BASE_DIR)
    if not base.exists():
        logger.error(f"❌ 目录不存在: {base}")
        return

    logger.info(f"🚀 开始按hop固定行数随机截断: {base}")
    logger.info("="*70)
    logger.info(f"📋 目标配置: {HOP_TARGET_MAP}")
    logger.info(f"🎲 随机种子: {RANDOM_SEED} (可复现)")
    logger.info("="*70)

    for subdir in sorted(base.iterdir()):
        if not subdir.is_dir():
            continue
        try:
            align_subfolder(subdir)
        except Exception as e:
            logger.error(f"❌ 处理 {subdir.name} 时发生异常: {e}", exc_info=True)

    logger.info("="*70)
    logger.info("🎉 全部子文件夹处理完成！")


if __name__ == "__main__":
    main()