#!/usr/bin/env python3
"""
Multi-modal Embedding Evaluation Script
Supports query/candidate encoding + ranking metrics evaluation
"""

import asyncio
import os
import json
import torch
import numpy as np
from tqdm import tqdm
from dataclasses import asdict
from torch.utils.data import DataLoader
from transformers import HfArgumentParser, AutoProcessor

# Import custom modules
from longvlm2vec.src.model.vllm_engine import MultiGPUVLLMManager
from longvlm2vec.src.data.collator import MultimodalEvalDataCollator
from longvlm2vec.src.data.manager import DataManager
from longvlm2vec.src.arguments import (
    DataArguments, ModelArguments, 
    vLLMDeployArguments, GenerationArguments
)
from src.utils.metrics import RankingMetrics


def get_processed_ids(file_path: str) -> set:
    """Load already-processed IDs from checkpoint file for resume capability"""
    processed_ids = set()
    if os.path.exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    processed_ids.add(data['id'])
                except json.JSONDecodeError:
                    continue
    return processed_ids


def load_embeddings_deduplicated(file_path: str):
    """Load embeddings from JSONL file, deduplicated by ID"""
    data_dict = {}
    if not os.path.exists(file_path):
        return None, None, None
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            data_dict[data['id']] = {
                "embedding": data['embedding'],
                "metadata": data.get('metadata', {})
            }
    
    ids = list(data_dict.keys())
    embeds = np.array([v["embedding"] for v in data_dict.values()])
    metas = [v["metadata"] for v in data_dict.values()]
    return embeds, ids, metas


# ================= Core Inference Logic =================

async def run_inference(manager, loader, output_path: str, side: str = "qry"):
    """
    Run batch inference and save embeddings to JSONL
    
    Args:
        manager: vLLM inference manager
        loader: DataLoader for batch iteration
        output_path: Output JSONL file path
        side: 'qry' for queries, 'cand' for candidates
    """
    processed_ids = get_processed_ids(output_path)
    if len(processed_ids) > 0:
        print(f"🔄 [Checkpoint] Found {len(processed_ids)} already processed {side} embeddings.")

    # Global counter to ensure unique IDs across batches
    global_idx = 0

    for batch_inputs, dataset_infos in tqdm(loader, desc=f"🧬 [Encoding {side}]"):
        # Generate unique IDs for each item
        if side == "qry":
            ids = []
            for info in dataset_infos:
                qid = info.get('qid', None)
                if qid is None:
                    qid = f"q_{global_idx}"
                ids.append(qid)
                global_idx += 1
        else:
            ids = [
                info.get('cand_name', f"c_{global_idx + i}") 
                for i, info in enumerate(dataset_infos)
            ]
            global_idx += len(dataset_infos)

        # Filter out already-processed items
        keep_indices = [i for i, _id in enumerate(ids) if _id not in processed_ids]
        
        if not keep_indices:
            continue
            
        if len(keep_indices) < len(ids):
            batch_inputs = [batch_inputs[i] for i in keep_indices]
            ids = [ids[i] for i in keep_indices]
            dataset_infos = [dataset_infos[i] for i in keep_indices]

        # Run batch inference and append results
        await manager.batch_embedding(
            inputs=batch_inputs,
            query_ids=ids,
            output_file=output_path,
            metadatas=dataset_infos
        )


def calculate_metrics(qry_file: str, cand_file: str, metrics_list: list):
    """
    Calculate ranking metrics from encoded embeddings
    
    Returns:
        dict: Metric results (Hit@K, NDCG, Precision, etc.)
    """
    print(f"📏 [Eval] Loading embeddings...")
    
    qry_embeds, qry_ids, qry_metas = load_embeddings_deduplicated(qry_file)
    cand_embeds, cand_ids, _ = load_embeddings_deduplicated(cand_file)

    # ===== Debug diagnostics =====
    print(f"\n=== Debug Info ===")
    print(f"Query embeds: shape={qry_embeds.shape}, mean={qry_embeds.mean():.4f}, std={qry_embeds.std():.4f}")
    print(f"Query norms: min={np.linalg.norm(qry_embeds, axis=1).min():.4f}, max={np.linalg.norm(qry_embeds, axis=1).max():.4f}")
    print(f"Query IDs (first 5): {qry_ids[:5]}")
    print(f"Query metas (first 3): {qry_metas[:3]}")
    
    print(f"\nCandidate embeds: shape={cand_embeds.shape}, mean={cand_embeds.mean():.4f}, std={cand_embeds.std():.4f}")
    print(f"Candidate norms: min={np.linalg.norm(cand_embeds, axis=1).min():.4f}, max={np.linalg.norm(cand_embeds, axis=1).max():.4f}")
    print(f"Candidate IDs (first 5): {cand_ids[:5]}")
    print(f"\nTotal queries: {len(qry_ids)}, Total candidates: {len(cand_ids)}")
    print(f"===================\n")
    # ===========================

    if qry_embeds is None or len(qry_embeds) == 0:
        print("⚠️ [Eval] Missing embedding data.")
        return None

    # Normalize embeddings and compute cosine similarity via matrix multiplication
    q_tensor = torch.nn.functional.normalize(
        torch.tensor(qry_embeds, dtype=torch.float32).cuda(), p=2, dim=-1
    )
    c_tensor = torch.nn.functional.normalize(
        torch.tensor(cand_embeds, dtype=torch.float32).cuda(), p=2, dim=-1
    )
    
    scores = torch.matmul(q_tensor, c_tensor.T)
    ranked_indices = torch.argsort(scores, dim=-1, descending=True).cpu().numpy()

    # Build prediction dictionaries for metric evaluation
    pred_dicts = []
    skipped = 0
    for i, q_id in enumerate(qry_ids):
        gt_info = qry_metas[i]
        
        label = gt_info.get("label_name", None)
        if label is None:
            skipped += 1
            continue 
            
        rel_docids = label if isinstance(label, list) else [label]
        
        pred_dicts.append({
            "prediction": [cand_ids[idx] for idx in ranked_indices[i]],
            "label": rel_docids,
            "rel_scores": gt_info.get("rel_scores", None),
        })

    if skipped > 0:
        print(f"⚠️ [Eval] Skipped {skipped} queries missing 'label_name'.")
    print(f"📊 [Eval] Valid predictions: {len(pred_dicts)}")

    if not pred_dicts:
        print("⚠️ [Eval] No valid prediction data (possible metadata mismatch).")
        return None

    metrics = RankingMetrics(metrics_list)
    return metrics.evaluate(pred_dicts)


async def main():
    """Main entry point: parse args, deploy model, run evaluation"""
    parser = HfArgumentParser((
        DataArguments, ModelArguments, 
        vLLMDeployArguments, GenerationArguments
    ))
    data_args, model_args, deploy_args, gen_args = parser.parse_args_into_dataclasses()

    # Initialize multi-GPU vLLM manager
    manager = MultiGPUVLLMManager(
        model_name=model_args.model_name,
        gpu_ids=model_args.gpu_ids,
        base_port=model_args.port,
        concurrency_per_gpu=model_args.concurrency_per_gpu,
        log_dir=model_args.log_dir
    )
    manager.deploy_all(deploy_config=asdict(deploy_args))
    
    warmup_task = asyncio.create_task(manager.wait_all())
    processor = AutoProcessor.from_pretrained(
        model_args.model_name, trust_remote_code=True
    )
    data_mgr = DataManager(data_args=data_args)

    try:
        await warmup_task
        print("🚀 [System] vLLM Cluster is ONLINE.")

        # Iterate through all evaluation datasets
        for eval_qry_dataset, eval_cand_dataset, dataset_name in data_mgr.prepare_data():
            output_path = os.path.join(data_args.output_dir, dataset_name)
            os.makedirs(output_path, exist_ok=True)
            print(f"\n📊 [Task] Processing dataset: {dataset_name}")
            
            batch_size = model_args.concurrency_per_gpu * len(model_args.gpu_ids.split(","))
            num_workers = getattr(data_args, "dataloader_num_workers", 4)

            print(f"  Query dataset size: {len(eval_qry_dataset)}")
            print(f"  Candidate dataset size: {len(eval_cand_dataset)}")
            print(f"  Batch size: {batch_size}")

            # Encode queries
            qry_path = os.path.join(output_path, "qry.jsonl")
            qry_loader = DataLoader(
                eval_qry_dataset, 
                batch_size=batch_size, 
                collate_fn=MultimodalEvalDataCollator(processor, data_args, "qry"),
                num_workers=num_workers
            )
            await run_inference(manager, qry_loader, qry_path, side="qry")

            # Encode candidates
            cand_path = os.path.join(output_path, "cand.jsonl")
            cand_loader = DataLoader(
                eval_cand_dataset, 
                batch_size=batch_size, 
                collate_fn=MultimodalEvalDataCollator(processor, data_args, "cand"),
                num_workers=num_workers
            )
            await run_inference(manager, cand_loader, cand_path, side="cand")

            # Evaluate and report metrics
            metrics_to_report = ["hit", "ndcg", "precision", "recall", "mrr"]
            results = calculate_metrics(qry_path, cand_path, metrics_to_report)

            if results:
                print(f"✨ [Results] {dataset_name}:")
                for k, v in results.items():
                    print(f"  - {k}: {v:.4f}")
                
                # Save metrics to file
                with open(os.path.join(output_path, "metrics.json"), 'w') as f:
                    json.dump(results, f, indent=4)

    except Exception as e:
        print(f"❌ [Error] Runtime Exception: {e}")
        import traceback
        traceback.print_exc()
    finally:
        manager.close_all()
        print("🛑 [System] vLLM Cluster shut down.")


if __name__ == "__main__":
    asyncio.run(main())