#!/usr/bin/env python3
"""
Multi-modal Embedding Evaluation Script
Supports query/candidate encoding + ranking metrics evaluation
"""
import os
import json
import torch
import numpy as np
from tqdm import tqdm
from dataclasses import asdict
from torch.utils.data import DataLoader
from transformers import HfArgumentParser

# Import custom modules
from longvlm2vec.src.model.manager import MultiGPUManager
from longvlm2vec.src.data.collator import MultimodalEvalDataCollator
from longvlm2vec.src.data.manager import DataManager
from longvlm2vec.src.arguments import DataArguments, ModelArguments
# Fix 1: Unify import path (match other imports)
from longvlm2vec.src.utils.metrics import RankingMetrics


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
            try:
                data = json.loads(line)
                data_dict[data['id']] = {
                    "embedding": data['embedding'],
                    "metadata": data.get('metadata', {})
                }
            except (json.JSONDecodeError, KeyError):
                continue
    
    if not data_dict:
        return None, None, None
        
    ids = list(data_dict.keys())
    embeds = np.array([v["embedding"] for v in data_dict.values()])
    metas = [v["metadata"] for v in data_dict.values()]
    return embeds, ids, metas

def run_inference(manager, dataset,batch_size,data_args,num_workers,output_path,side):
    output_path = os.path.join(output_path, f"{side}.jsonl")
    loader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        collate_fn=MultimodalEvalDataCollator(data_args, side),
        num_workers=num_workers
    )
    processed_ids = get_processed_ids(output_path)
    if len(processed_ids) > 0:
        print(f"🔄 [Checkpoint] Found {len(processed_ids)} already processed {side} embeddings.")

    global_idx = 0

    for batch_inputs, dataset_infos in tqdm(loader, desc=f"🧬 [Encoding {side}]"):
        if side == "qry":
            ids = []
            for info in dataset_infos:
                qid = info.get('id')
                if not qid:
                    qid = f"q_{global_idx}"
                    global_idx += 1
                ids.append(qid)
        else:
            ids = []
            for i, info in enumerate(dataset_infos):
                cid = info.get('id')
                if cid is None:
                    cid = f"c_{global_idx}"
                    global_idx += 1
                ids.append(cid)

        keep_indices = [i for i, _id in enumerate(ids) if _id not in processed_ids]
        
        if not keep_indices:
            continue
            
        if len(keep_indices) < len(ids):
            if isinstance(batch_inputs, dict):
                batch_inputs = {k: v[keep_indices] for k, v in batch_inputs.items()}
            else:
                batch_inputs = [batch_inputs[i] for i in keep_indices]
            ids = [ids[i] for i in keep_indices]
            dataset_infos = [dataset_infos[i] for i in keep_indices]

        manager.batch_embedding(
            inputs=batch_inputs,
            query_ids=ids,          
            output_file=output_path,
            metadatas=dataset_infos  
        )

def calculate_metrics(qry_file: str, cand_file: str, metrics_list: list, device: int):
    qry_embeds, _, qry_metas = load_embeddings_deduplicated(qry_file)
    cand_embeds, _, cand_metas = load_embeddings_deduplicated(cand_file)

    if qry_embeds is None or len(qry_embeds) == 0:
        return None
    
    print(f"Fixed shapes - Query: {qry_embeds.shape}, Candidate: {cand_embeds.shape}")
    
    cand_labels = []
    for meta in cand_metas:
        label = meta.get("cand_name")
        cand_labels.append(label)
    
    device = torch.device(f"cuda:{device}" if torch.cuda.is_available() else "cpu")
    
    q_tensor = torch.nn.functional.normalize(
        torch.tensor(qry_embeds, dtype=torch.float32).to(device), p=2, dim=-1
    )
    c_tensor = torch.nn.functional.normalize(
        torch.tensor(cand_embeds, dtype=torch.float32).to(device), p=2, dim=-1
    )
    
    scores = torch.matmul(q_tensor, c_tensor.T)
    ranked_indices = torch.argsort(scores, dim=-1, descending=True).cpu().numpy()

    # Build predictions
    pred_dicts = []
    skipped = 0
    for i in range(len(qry_metas)):
        gt_info = qry_metas[i]
        label = gt_info.get("label_name")
        
        if label is None:
            skipped += 1
            continue 
        
        rel_labels = label if isinstance(label, list) else [label]
        
        pred_dicts.append({
            "prediction": [cand_labels[idx] for idx in ranked_indices[i]],
            "label": rel_labels,
            "rel_scores": gt_info.get("rel_scores"),
        })

    if skipped > 0:
        print(f"⚠️ [Eval] Skipped {skipped} queries with missing 'label_name'.")
    print(f"📊 [Eval] Valid predictions: {len(pred_dicts)}")

    if not pred_dicts:
        return None

    metrics = RankingMetrics(metrics_list)
    return metrics.evaluate(pred_dicts)

def main():
    """Main entry point"""
    parser = HfArgumentParser((DataArguments, ModelArguments))
    data_args, model_args = parser.parse_args_into_dataclasses()

    # Initialize manager and data loader
    manager = MultiGPUManager(**asdict(model_args))
    data_mgr = DataManager(**asdict(data_args))
    manager.deploy_all()

    try:
        for eval_qry_dataset, eval_cand_dataset, dataset_name in data_mgr.prepare_data():
            output_path = os.path.join(data_args.output_dir, dataset_name)
            os.makedirs(output_path, exist_ok=True)
            print(f"\n📊 [Task] Processing dataset: {dataset_name}")
            
            # Calculate batch size based on GPU count and concurrency
            batch_size = model_args.batch_size
            num_workers = getattr(data_args, "dataloader_num_workers", 4)

            print(f"  Query size: {len(eval_qry_dataset)}, Candidate size: {len(eval_cand_dataset)}")
            print(f"  Batch size: {batch_size}")

            run_inference(manager,eval_qry_dataset,batch_size,data_args,num_workers,output_path,side="qry")
            run_inference(manager,eval_cand_dataset,batch_size,data_args,num_workers,output_path,side="cand")
            # Evaluate metrics
            metrics_to_report = ["hit", "ndcg", "precision", "recall", "mrr"]
            results = calculate_metrics(os.path.join(output_path, f"qry.jsonl"), os.path.join(output_path, f"cand.jsonl"), metrics_to_report,device=int(model_args.gpu_ids.split(",")[0]))
            if results:
                print(f"✨ [Results] {dataset_name}:")
                for k, v in results.items():
                    print(f"  - {k}: {v:.4f}")
                
                with open(os.path.join(output_path, "metrics.json"), 'w') as f:
                    json.dump(results, f, indent=4)

    except Exception as e:
        print(f"❌ [Error] Runtime Exception: {e}")
        import traceback
        traceback.print_exc()
    finally:
        manager.close_all()
        print("🛑 [System] Cluster shut down.")

if __name__ == "__main__":
    main()