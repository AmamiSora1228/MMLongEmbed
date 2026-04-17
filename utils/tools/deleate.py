#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JSONL 文件分割脚本（安全非覆盖版）
功能：遍历指定文件夹，将每个 .jsonl 文件按前 x 条切分
✅ 前 x 条 -> output_dir/kept/
✅ 剩余数据 -> output_dir/remaining/
⚠️ 注意：原文件绝对不动，流式处理内存极低！
"""

import os
import argparse


def split_jsonl_folder(input_folder: str, keep_x: int, output_dir: str):
    if not os.path.isdir(input_folder):
        print(f"❌ 错误: 输入路径不存在或不是文件夹 -> {input_folder}")
        return

    # 🔑 自动创建两个输出目录
    kept_dir = os.path.join(output_dir, "kept")
    remaining_dir = os.path.join(output_dir, "remaining")
    os.makedirs(kept_dir, exist_ok=True)
    os.makedirs(remaining_dir, exist_ok=True)

    jsonl_files = sorted([f for f in os.listdir(input_folder) if f.endswith('.jsonl')])
    if not jsonl_files:
        print(f"⚠️ 文件夹中未找到 .jsonl 文件: {input_folder}")
        return

    print(f"🚀 开始处理文件夹: {input_folder}")
    print(f"📂 输出目录: {output_dir}")
    print(f"🎯 切分规则: 前 {keep_x} 条 -> kept/ | 剩余 -> remaining/\n")

    stats = {"processed": 0, "kept_total": 0, "remaining_total": 0, "errors": 0}

    for filename in jsonl_files:
        input_path = os.path.join(input_folder, filename)
        kept_path = os.path.join(kept_dir, filename)
        remaining_path = os.path.join(remaining_dir, filename)

        try:
            kept_count = 0
            rem_count = 0

            # 🔑 流式读写：逐行扫描，不加载全文件到内存
            with open(input_path, 'r', encoding='utf-8') as fin, \
                 open(kept_path, 'w', encoding='utf-8') as fout_k, \
                 open(remaining_path, 'w', encoding='utf-8') as fout_r:

                for line in fin:
                    if not line.strip():  # 跳过空行
                        continue

                    if kept_count < keep_x:
                        fout_k.write(line)
                        kept_count += 1
                    else:
                        fout_r.write(line)
                        rem_count += 1

            if kept_count == 0:
                print(f"⚠️ 跳过空文件/无有效数据: {filename}")
                continue

            stats["processed"] += 1
            stats["kept_total"] += kept_count
            stats["remaining_total"] += rem_count
            print(f"✂️  {filename}: 保留 {kept_count} 条 | 剩余 {rem_count} 条")

        except Exception as e:
            print(f"❌ 处理 {filename} 失败: {e}")
            stats["errors"] += 1

    print(f"\n{'='*60}")
    print("📊 处理完成汇总")
    print(f"{'='*60}")
    print(f"   ✅ 成功处理文件: {stats['processed']} 个")
    print(f"   📝 保留数据 (kept/): {stats['kept_total']} 条")
    print(f"   📦 剩余数据 (remaining/): {stats['remaining_total']} 条")
    print(f"   ❌ 出错跳过: {stats['errors']} 个")
    print(f"   📂 输出位置: {kept_dir} & {remaining_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    # 👇 默认配置（按需修改）
    INPUT_FOLDER = "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/instruction/temp3"
    KEEP_X = 200
    OUTPUT_DIR = "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/instruction/temp3_split"

    # 🔧 命令行参数支持
    parser = argparse.ArgumentParser(description="批量分割 jsonl 文件：前 x 条与剩余数据分离")
    parser.add_argument("input_folder", nargs="?", default=INPUT_FOLDER, help="输入文件夹路径")
    parser.add_argument("-x", "--keep", type=int, default=KEEP_X, help="每个文件保留的前 x 条数据")
    parser.add_argument("-o", "--output", type=str, default=OUTPUT_DIR, help="输出文件夹根目录 (自动创建 kept/ 和 remaining/)")
    args = parser.parse_args()

    split_jsonl_folder(args.input_folder, args.keep, args.output)