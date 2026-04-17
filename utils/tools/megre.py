#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import json
from typing import Optional

def append_jsonl_file(
    source_path: str, 
    target_path: str, 
    validate: bool = False
) -> int:
    """
    将 source_path 的内容追加到 target_path 末尾（流式处理，不占内存）
    :param source_path: 源 JSONL 文件路径
    :param target_path: 目标 JSONL 文件路径（不存在则自动创建）
    :param validate: 是否逐行验证 JSON 合法性（默认 False，速度更快）
    :return: 成功追加的行数
    """
    if not os.path.exists(source_path):
        raise FileNotFoundError(f"❌ 源文件不存在: {source_path}")
        
    # 确保目标文件所在目录存在
    os.makedirs(os.path.dirname(os.path.abspath(target_path)) or '.', exist_ok=True)
    
    appended_count = 0
    skipped_count = 0
    
    with open(source_path, 'r', encoding='utf-8') as src, \
         open(target_path, 'a', encoding='utf-8') as tgt:
        
        # 🔑 修复目标文件末尾可能缺失的换行符，防止首行拼接粘连
        if os.path.exists(target_path) and os.path.getsize(target_path) > 0:
            with open(target_path, 'rb') as f_check:
                f_check.seek(-1, 2)
                if f_check.read(1) != b'\n':
                    tgt.write('\n')
                    
        for line in src:
            line = line.strip()
            if not line:
                continue
                
            if validate:
                try:
                    json.loads(line)
                except json.JSONDecodeError:
                    skipped_count += 1
                    continue
                    
            tgt.write(line + '\n')
            appended_count += 1
            
    print(f"✅ 追加完成: {appended_count} 条 | 跳过无效: {skipped_count} 条")
    return appended_count


# ================= 使用示例 =================
if __name__ == "__main__":
    SOURCE = "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/instruction/temp2/expanded_samples_tokens_32k_sorted_desc.jsonl"
    TARGET = "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/instruction/temp3_split/kept/merged_single_cand_tokens_32k.jsonl"
    
    # 1. 基础用法（直接追加）
    count = append_jsonl_file(SOURCE, TARGET)
    print(f"📊 最终文件行数已增加 {count}")
    
    # 2. 带 JSON 校验（跳过损坏行）
    # append_jsonl_file(SOURCE, TARGET, validate=True)