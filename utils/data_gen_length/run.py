#!/usr/bin/env python3
# run.py - FIXED: Support interleaved multimodal candidates
import json
import argparse
import logging
import os
import math
import copy
import multiprocessing as mp
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from tqdm import tqdm

# =================================================================
# 🚀 极速 CPU 专用统计器 (支持多模态交替格式)
# =================================================================
class FastTokenCounter:
    def __init__(self, model_name_or_path: str):
        from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
        self.processor = Qwen3VLProcessor.from_pretrained(model_name_or_path, padding_side='right')

        IMAGE_BASE_FACTOR = 16
        IMAGE_FACTOR = IMAGE_BASE_FACTOR * 2  # 32
        self.min_pixels = 4 * IMAGE_FACTOR * IMAGE_FACTOR
        self.max_pixels = 8500 * IMAGE_FACTOR * IMAGE_FACTOR 

    def count_tokens_batch(self, batch_contents: List[List[Dict]], batch_instructions: List[str], data_path: str = "") -> List[int]:
        """Processes a whole batch of interleaved contents at once."""
        from qwen_vl_utils.vision_process import process_vision_info
        
        batched_conversations = []
        
        for contents, instruction in zip(batch_contents, batch_instructions):
            content = copy.deepcopy(contents) if contents else []
            
            for item in content:
                if item.get("type") == "image":
                    img_path = item.get("image", item.get("content"))
                    if img_path:
                        resolved_path = resolve_path(img_path, data_path)
                        item["image"] = resolved_path if resolved_path.startswith(('http', 'oss', 'file://')) else f'file://{resolved_path}'
                        item["min_pixels"] = self.min_pixels
                        item["max_pixels"] = self.max_pixels
                elif item.get("type") == "video":
                    vid_path = item.get("video", item.get("content"))
                    if vid_path:
                        resolved_path = resolve_path(vid_path, data_path)
                        item["video"] = resolved_path if resolved_path.startswith(('http', 'oss', 'file://')) else f'file://{resolved_path}'
            
            if instruction:
                content.append({"type": "text", "text": instruction})
            if not content:
                content.append({"type": "text", "text": "NULL"})

            batched_conversations.append([{"role": "user", "content": content}])

        text_prompts = self.processor.apply_chat_template(batched_conversations, add_generation_prompt=True, tokenize=False)

        try:
            vision_images, video_inputs_flat, video_kwargs = process_vision_info(
                batched_conversations, image_patch_size=16,
                return_video_metadata=True, return_video_kwargs=True
            )
        except Exception as e:
            raise RuntimeError(f"Vision feature extraction failed\nError: {e}")

        inputs = self.processor(
            text=text_prompts,
            images=vision_images if vision_images else None,
            return_tensors='pt', padding=True, truncation=False, do_resize=False, **video_kwargs
        )
        
        return inputs['attention_mask'].sum(dim=1).tolist()


# ================= 辅助函数 =================

def get_length_bin(length: int) -> str:
    if length <= 1024: return "1k"
    elif length <= 2048: return "2k"
    elif length <= 4096: return "4k"
    elif length <= 8192: return "8k"
    elif length <= 16384: return "16k"
    elif length <= 32768: return "32k"
    else: return "32k_plus"

def resolve_path(path, base_dir: str) -> str:
    if not isinstance(path, str) or not path.strip(): return path
    if path.startswith(('/', 'http', 'https', 'oss', 'file://')): return path
    return os.path.join(base_dir, path)

def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try: data.append(json.loads(line))
            except json.JSONDecodeError: continue
    return data

def save_jsonl(file_path: str, data: List[Dict[str, Any]], mode: str = 'a'):
    os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
    with open(file_path, mode, encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


# ================= 🔧 新增：多模态内容标准化函数 =================

def normalize_content_item(item: Any) -> List[Dict]:
    """
    统一将各种格式的内容项转换为标准 interleaved 列表格式:
    [{"type": "image"/"text"/"video", ...}, ...]
    
    支持输入格式:
    1. 已是列表: [{"type": "image", ...}, {"type": "text", ...}] → 直接返回
    2. 单元素字典: {"type": "text", "text": "..."} → 包装为 [item]
    3. 旧格式字典: {"content_list": [...], "instruction": "..."} → 返回 content_list
    4. 纯字符串: "some text" → 包装为 [{"type": "text", "text": "..."}]
    """
    # Case 1: Already a list of content items (interleaved format)
    if isinstance(item, list):
        return item
    
    # Case 2: Single content item dict with type field
    if isinstance(item, dict):
        item_type = item.get("type")
        
        # New format: {"type": "text"/"image"/"video", ...}
        if item_type in ("text", "image", "video"):
            return [item]
        
        # Old format: {"content_list": [...], "instruction": "..."}
        if "content_list" in item:
            return item.get("content_list", [])
        
        # Fallback: pure text field
        if "text" in item:
            return [{"type": "text", "text": item["text"]}]
        
        # Fallback: pure image field
        if "image" in item:
            return [{"type": "image", "image": item["image"]}]
    
    # Case 3: Plain string
    if isinstance(item, str) and item.strip():
        return [{"type": "text", "text": item}]
    
    # Unknown format → return empty
    return []


# ================= 核心工作进程 (Worker) =================

def worker_process(data_chunk: List[Dict], args: argparse.Namespace, worker_idx: int):
    """Batched CPU Worker Process with multimodal candidate support"""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    
    counter = FastTokenCounter(model_name_or_path=args.model)
    
    base_output_path = Path(args.output)
    output_dir = base_output_path.parent
    base_stem = base_output_path.stem
    suffix = base_output_path.suffix
    
    bins = ["1k", "2k", "4k", "8k", "16k", "32k", "32k_plus"]
    results_buffers = {b: [] for b in bins}
    
    def flush_buffers():
        for bin_name, data_list in results_buffers.items():
            if data_list:
                part_file = output_dir / f"{base_stem}_{bin_name}_part{worker_idx}{suffix}"
                save_jsonl(str(part_file), data_list, mode='a')
                data_list.clear()

    BATCH_SIZE = 16  # Adjust based on CPU RAM

    for i in tqdm(range(0, len(data_chunk), BATCH_SIZE), desc=f"CPU Worker {worker_idx}", position=worker_idx):
        batch_samples = data_chunk[i : i + BATCH_SIZE]
        
        flat_contents = []
        flat_instructions = []
        mapping = []  # (sample_idx, 'query'/'cand', cand_idx)
        
        for s_idx, sample in enumerate(batch_samples):
            sample["dataset_infos"] = sample.get("dataset_infos", {})
            sample["dataset_infos"]["cand_token_lengths"] = []
            instruction = sample.get("instruction", "")
            
            # ========== Extract Query ==========
            q_raw = sample.get("query", sample.get("content_list", []))
            q_content = normalize_content_item(q_raw)
            
            # Handle old-format instruction extraction
            if isinstance(q_raw, dict) and "instruction" in q_raw:
                instruction = q_raw.get("instruction", instruction)
            
            if q_content:
                flat_contents.append(q_content)
                flat_instructions.append(instruction)
                mapping.append((s_idx, 'query', -1))
                
            # ========== Extract Candidates (🔧 FIXED: multimodal support) ==========
            if "candidates" in sample and isinstance(sample["candidates"], list):
                for c_idx, cand in enumerate(sample["candidates"]):
                    # 🔧 核心修复：统一标准化为 interleaved list
                    c_content = normalize_content_item(cand)
                    
                    # Extract instruction if present in old-format dict
                    c_inst = ""
                    if isinstance(cand, dict) and "instruction" in cand:
                        c_inst = cand.get("instruction", "")
                    
                    if c_content:  # Only process non-empty content
                        flat_contents.append(c_content)
                        flat_instructions.append(c_inst)
                        mapping.append((s_idx, 'cand', c_idx))
                    
        if not flat_contents:
            continue
            
        # Batch inference
        try:
            lengths = counter.count_tokens_batch(flat_contents, flat_instructions, args.data_path)
        except Exception as e:
            logging.error(f"Worker {worker_idx} failed batch: {e}")
            continue
            
        # Reconstruct: map lengths back to samples
        for length, (s_idx, m_type, c_idx) in zip(lengths, mapping):
            if m_type == 'query':
                batch_samples[s_idx]["dataset_infos"]["input_token_length"] = length
            elif m_type == 'cand':
                batch_samples[s_idx]["dataset_infos"]["cand_token_lengths"].append(length)
                
        # Binning & saving
        for sample in batch_samples:
            infos = sample["dataset_infos"]
            q_len = infos.get('input_token_length', 0)
            c_lens = infos.get('cand_token_lengths', [0])
            if c_lens==[]:c_lens=[0]
            sample_max_len = max(q_len,max(c_lens))
            bin_name = get_length_bin(sample_max_len)
            results_buffers[bin_name].append(sample)
            
        if sum(len(v) for v in results_buffers.values()) >= 50:
            flush_buffers()
            
    flush_buffers()


# ================= 主函数 =================

def main():
    mp.set_start_method('spawn', force=True)
    
    parser = argparse.ArgumentParser(description='🔥 Multimodal Candidate Token Counter 🔥')
    parser.add_argument('--data-path', type=str, default="", help='图片相对路径的基础目录')
    parser.add_argument('--input', type=str, required=True, help='输入 JSONL 文件路径')
    parser.add_argument('--output', type=str, required=True, help='输出的基础路径')
    parser.add_argument('--model', type=str, required=True, help='模型路径')
    
    default_workers = max(1, mp.cpu_count() // 2)
    parser.add_argument('--num-workers', type=int, default=default_workers, help='CPU 进程数')
    parser.add_argument('--skip', type=int, default=0)
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    logger = logging.getLogger(__name__)

    logger.info(f"🚀 启动 {args.num_workers} 个 CPU 进程 (支持多模态交替 candidates)")

    dataset = load_jsonl(args.input)
    if args.skip > 0: dataset = dataset[args.skip:]
    if args.limit is not None: dataset = dataset[:args.limit]
    if not dataset: return

    chunk_size = math.ceil(len(dataset) / args.num_workers)
    chunks = [dataset[i : i + chunk_size] for i in range(0, len(dataset), chunk_size)]

    processes = []
    for i in range(len(chunks)):
        p = mp.Process(target=worker_process, args=(chunks[i], args, i))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    logger.info("♻️ 合并碎片文件...")
    base_output_path = Path(args.output)
    output_dir = base_output_path.parent
    os.makedirs(output_dir, exist_ok=True)
    base_stem = base_output_path.stem
    suffix = base_output_path.suffix
    bins = ["1k", "2k", "4k", "8k", "16k", "32k", "32k_plus"]
    for b in bins:
        final_bin_file = output_dir / f"{base_stem}_{b}{suffix}"
        
        # 收集所有分片文件
        part_files = sorted([
            output_dir / f"{base_stem}_{b}_part{i}{suffix}" 
            for i in range(args.num_workers)
            if (output_dir / f"{base_stem}_{b}_part{i}{suffix}").exists()
        ])
        
        if not part_files:
            continue
        
        # 合并到最终文件
        final_bin_file = args.input.replace(".jsonl","_token.jsonl")
        with open(final_bin_file, 'a', encoding='utf-8') as outfile:
            for part_file in part_files:
                with open(part_file, 'r', encoding='utf-8') as infile:
                    outfile.write(infile.read())
                part_file.unlink()  # 删除临时分片


if __name__ == '__main__':
    main()