#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
打乱所有 candidates 内部的图片字典顺序
🎯 用途：测试模型对图片顺序的鲁棒性（正负样本都打乱）
"""

import os, json, random, logging, shutil
from pathlib import Path

# ================== 🔧 配置 ==================
INPUT_BASE_DIR  = "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/instruction/docs_qa"
OUTPUT_BASE_DIR = "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/instruction/docs_qa_random"
RANDOM_SEED = 42
# ============================================

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


def shuffle_all_candidate_images(src_path: Path, dst_path: Path, rng: random.Random) -> int:
    """
    打乱所有 candidates 内部的图片顺序（包括 [0] 正样本）
    
    数据结构:
    {
        "candidates": [
            [  # candidates[0]: 图片列表
                {"type": "image", "image": "page1.jpg"},  ← 🔀 打乱内部顺序
                {"type": "image", "image": "page2.jpg"},
            ],
            [  # candidates[1]: 图片列表
                {"type": "image", "image": "neg1_page1.jpg"},  ← 🔀 打乱内部顺序
                {"type": "image", "image": "neg1_page2.jpg"},
            ],
            ...
        ]
    }
    """
    count = 0
    with open(src_path, 'r', encoding='utf-8') as fin, \
         open(dst_path, 'w', encoding='utf-8') as fout:
        
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            # 🔑 核心逻辑：遍历所有 candidates，打乱每个内部的图片列表
            for candidate in data.get("candidates", []):
                # candidate 是一个图片列表: [{"type":"image", "image":"..."}, ...]
                
                # 🔀 只要图片数 > 1，就打乱内部顺序
                if len(candidate) > 1:
                    rng.shuffle(candidate)  # 原地打乱图片字典的顺序
            
            fout.write(json.dumps(data, ensure_ascii=False) + '\n')
            count += 1
    
    return count


def main():
    rng = random.Random(RANDOM_SEED)
    
    # 清理并创建输出目录
    if os.path.exists(OUTPUT_BASE_DIR):
        shutil.rmtree(OUTPUT_BASE_DIR)
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
    
    src_dir = Path(INPUT_BASE_DIR)
    dst_dir = Path(OUTPUT_BASE_DIR)
    total = 0
    
    logger.info("="*70)
    logger.info(f"🔀 打乱所有 candidates 内部的图片顺序")
    logger.info(f"📂 输入: {INPUT_BASE_DIR}")
    logger.info(f"📂 输出: {OUTPUT_BASE_DIR}")
    logger.info(f"🎲 随机种子: {RANDOM_SEED}")
    logger.info("="*70)
    
    for hop_dir in sorted(src_dir.glob("hop*")):
        if not hop_dir.is_dir():
            continue
        
        # 🔧 路径拼接：f-string 确保类型正确
        out_hop = dst_dir / f"{hop_dir.name}_random"
        out_hop.mkdir(parents=True, exist_ok=True)
        
        for jsonl in sorted(hop_dir.glob("*.jsonl")):
            out_file = out_hop / jsonl.name
            n = shuffle_all_candidate_images(jsonl, out_file, rng)
            total += n
            logger.info(f"✅ {hop_dir.name}/{jsonl.name}: {n} 条")
    
    logger.info("="*70)
    logger.info(f"🎉 完成！共 {total} 条 → {OUTPUT_BASE_DIR}")
    logger.info("="*70)


if __name__ == "__main__":
    main()