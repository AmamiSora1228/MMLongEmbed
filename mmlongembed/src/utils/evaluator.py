import os
import json
import numpy as np
import torch
from typing import List, Optional
from mmlongembed.src.utils.metrics import RankingMetrics

class Evaluator:
    """
    Retrieval Evaluator (Enhanced): supports auto-saving prediction correctness details.
    Example:
        evaluator = Evaluator(metrics_list=['ndcg', 'map', 'mrr'], device=0)
        evaluator.load_embeddings("qry.jsonl", "cand.jsonl")
        results = evaluator.calculate_metrics(top_k=100)
        evaluator.save_prediction_details("pred_details.jsonl")
    """

    def __init__(self, metrics_list: Optional[List[str]] = None, device: int | str = "cpu"):
        self.metrics_list = metrics_list or ["hit", "ndcg", "precision", "recall", "mrr"]
        self.device = device
        self.prediction_details = []  # Store per-query prediction details

    def _load_single_file(self, file_path: str):
        """Load embeddings from JSONL file, deduplicated by ID"""
        data_dict = {}
        if not os.path.exists(file_path):
            print(f"⚠️ File not found: {file_path}")
            return None, None, None
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    data_dict[data['id']] = {
                        "embedding": data['embedding'],
                        "metadata": data.get('metadata', {}),
                    }
                except (json.JSONDecodeError, KeyError):
                    continue
        
        if not data_dict:
            return None, None, None
            
        # Fix: explicitly save ID list to avoid lost ordering
        ids = list(data_dict.keys())
        embeds = np.array([v["embedding"] for v in data_dict.values()])
        metas = [v["metadata"] for v in data_dict.values()]
        return ids, embeds, metas
    
    def load_embeddings(self, qry_file: str, cand_file: str):
        self.qry_ids, self.qry_embeds, self.qry_metas = self._load_single_file(qry_file)
        self.cand_ids, self.cand_embeds, self.cand_metas = self._load_single_file(cand_file)
        
        if self.qry_embeds is not None and self.cand_embeds is not None:
            print(f"✅ Loaded {len(self.qry_embeds)} queries, {len(self.cand_embeds)} candidates")
        return self
        
    def calculate_metrics(self, top_k: int = 1000, scope: str = "global"):
        if self.qry_embeds is None or len(self.qry_embeds) == 0:
            return None
            
        print(f"Query: {self.qry_embeds.shape}, Candidate: {self.cand_embeds.shape}")
        
        # Pre-build ID to index mapping for fast lookup
        cand_id_to_idx = {meta.get("candidate_id"): i for i, meta in enumerate(self.cand_metas)}
        cand_labels = [meta.get("candidate_id") for meta in self.cand_metas]
        
        # Device setup
        device = torch.device(f"cuda:{self.device}" if isinstance(self.device, int) and torch.cuda.is_available() else self.device)
        
        # Normalize embeddings for cosine similarity
        # q_tensor = torch.nn.functional.normalize(
        #     torch.tensor(self.qry_embeds, dtype=torch.bfloat16).to(device), p=2, dim=-1
        # )
        # c_tensor = torch.nn.functional.normalize(
        #     torch.tensor(self.cand_embeds, dtype=torch.bfloat16).to(device), p=2, dim=-1
        # )
        q_tensor = torch.tensor(self.qry_embeds, dtype=torch.bfloat16).to(device)
        c_tensor = torch.tensor(self.cand_embeds, dtype=torch.bfloat16).to(device)
        pred_dicts = []
        self.prediction_details = []  # Clear history
        skipped = 0
        
        for i in range(len(self.qry_metas)):
            gt_info = self.qry_metas[i]
            label = gt_info.get("ground_truth")
            if label is None:
                skipped += 1
                continue
            rel_labels = label if isinstance(label, list) else [label]
            
            q_vec = q_tensor[i:i+1]
            scores = torch.matmul(q_vec, c_tensor.T).squeeze(0)  # (num_candidates,)
            
            prediction = []
            scored_locals = []

            if scope == "local":
                local_cand_ids = gt_info.get("candidate_ids", [])
                if not local_cand_ids:
                    skipped += 1
                    continue
                    
                for cid in local_cand_ids:
                    idx = cand_id_to_idx.get(cid)
                    if idx is not None:
                        scored_locals.append((cid, scores[idx].item()))
                        
                scored_locals.sort(key=lambda x: x[1], reverse=True)
                prediction = [cid for cid, _ in scored_locals[:top_k]]
                

                    
            else:
                # Global
                k = min(top_k, scores.size(0))
                _, top_indices = torch.topk(scores, k=k)
                prediction = [cand_labels[idx] for idx in top_indices.cpu().numpy()]
                
                    
            # Collect prediction details
            self.prediction_details.append({
                "query_id": self.qry_ids[i],
                "ground_truth": rel_labels,
                "prediction": prediction,
                "hit@1": rel_labels[0]==prediction[0],
                "hit@5": rel_labels[0] in prediction[:5],
                "hit@10": rel_labels[0] in prediction[:10],
            })
            
            pred_dicts.append({
                "prediction": prediction,
                "label": rel_labels,
                "rel_scores": gt_info.get("rel_scores"),
            })
            
        if skipped > 0:
            print(f"⚠️ Skipped {skipped} queries")
        print(f"📊 Valid predictions: {len(pred_dicts)} (scope={scope})")
        
        if not pred_dicts:
            return None
        
        # Compute and format metrics
        metrics = RankingMetrics(self.metrics_list)
        results = metrics.evaluate(pred_dicts)
        return {k: round(v * 100, 3) for k, v in results.items()}
    
    def save_prediction_details(self, output_path: str):
        """Save prediction correctness details to JSONL"""
        if not self.prediction_details:
            print("⚠️ No prediction details to save. Run calculate_metrics() first.")
            return
            
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        correct_cnt = sum(1 for d in self.prediction_details if d["hit@1"])
        wrong_cnt = len(self.prediction_details) - correct_cnt
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for item in self.prediction_details:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
                
        print(f"💾 Prediction details saved: {output_path}")
        print(f"   ✅ Correct: {correct_cnt} | ❌ Wrong: {wrong_cnt} | Total: {len(self.prediction_details)}")
    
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
            print(f"💾 Saved metrics to: {save_path}")