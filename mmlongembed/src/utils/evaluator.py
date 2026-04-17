import os
import json
import numpy as np
import torch
from typing import List, Optional
from mmlongembed.src.utils.metrics import RankingMetrics

class Evaluator:
    """
    Example:
        evaluator = Evaluator(metrics_list=['ndcg', 'map', 'mrr'], device=0)
        evaluator.load_embeddings("qry.jsonl", "cand.jsonl")
        results = evaluator.calculate_metrics(top_k=100)
    """
    
    def __init__(self, metrics_list: Optional[List[str]] = None, device: int | str = "cpu"):
        # Fixed: allow custom metrics list as indicated in the docstring
        self.metrics_list = metrics_list or ["hit", "ndcg", "precision", "recall", "mrr"]
        self.device = device

    def _load_single_file(self, file_path: str):
        """Load embeddings from JSONL file, deduplicated by ID"""
        data_dict = {}
        if not os.path.exists(file_path):
            print(f"⚠️ File not found: {file_path}")
            return None, None
        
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
            return None, None
            
        embeds = np.array([v["embedding"] for v in data_dict.values()])
        metas = [v["metadata"] for v in data_dict.values()]
        return embeds, metas
    
    def load_embeddings(self, qry_file: str, cand_file: str):
        self.qry_embeds, self.qry_metas = self._load_single_file(qry_file)
        self.cand_embeds, self.cand_metas = self._load_single_file(cand_file)
        
        if self.qry_embeds is not None and self.cand_embeds is not None:
            print(f"✅ Loaded {len(self.qry_embeds)} queries, {len(self.cand_embeds)} candidates")
        return self
    
    def calculate_metrics(self, top_k: int = 1000):
        if self.qry_embeds is None or len(self.qry_embeds) == 0:
            return None
            
        print(f"Fixed shapes - Query: {self.qry_embeds.shape}, Candidate: {self.cand_embeds.shape}")
        cand_labels = [meta.get("candidate_id") for meta in self.cand_metas]
        
        # Determine device
        if isinstance(self.device, int):
            device = torch.device(f"cuda:{self.device}" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(self.device)
        
        # Move to device and normalize
        q_tensor = torch.nn.functional.normalize(
            torch.tensor(self.qry_embeds, dtype=torch.float32).to(device), p=2, dim=-1
        )
        c_tensor = torch.nn.functional.normalize(
            torch.tensor(self.cand_embeds, dtype=torch.float32).to(device), p=2, dim=-1
        )
        
        # Calculate cosine similarity
        scores = torch.matmul(q_tensor, c_tensor.T)
        
        # Optimization: Use topk instead of argsort for the entire matrix
        k = min(top_k, scores.size(-1))
        _, top_indices = torch.topk(scores, k=k, dim=-1)
        ranked_indices = top_indices.cpu().numpy()

        # Build predictions
        pred_dicts = []
        skipped = 0
        
        for i in range(len(self.qry_metas)):
            gt_info = self.qry_metas[i]
            label = gt_info.get("ground_truth")
            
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
        metrics = RankingMetrics(self.metrics_list)
        results = metrics.evaluate(pred_dicts)
        
        for i in results:
            results[i] = round(results[i] * 100, 3)
        return results
    
    def save_and_report(self, results, save_path=None, keep_decimal_places=3):
        if not results:
            return
        
        formatted_results = {
            k: format(v, f'.{keep_decimal_places}f') if isinstance(v, float) else v 
            for k, v in results.items()
        }
        
        print("\n" + "="*40)
        for key, val in formatted_results.items():
            print(f"{key:20s}: {val}")
        print("="*40)
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(formatted_results, f, indent=2, ensure_ascii=False)
            print(f"💾 Saved to: {save_path}")