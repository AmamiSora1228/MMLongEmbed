#!/usr/bin/env python3
"""
Multi-modal Embedding Evaluation Script
Supports query/candidate encoding + ranking metrics evaluation
"""
import os
import time
import traceback
from datetime import timedelta
from pathlib import Path
from dataclasses import asdict
from transformers import HfArgumentParser
PROJECT_ROOT = Path(__file__).resolve().parents[1]
from mmlongembed.src.data.manager import DataManager
from mmlongembed.src.utils.evaluator import Evaluator
from mmlongembed.src.model.manager import MultiGPUManager
from mmlongembed.src.arguments import DataArguments, ModelArguments

# # 最短但语义清晰
# BATCH_BY_LENGTH = {
#     "32k": 2, "16k": 4, "8k": 4, "4k": 8, "2k": 16, "1k": 32
# }
def main():
    """Main entry point"""
    total_start_time = time.time()
    parser = HfArgumentParser((DataArguments, ModelArguments))
    data_args, model_args = parser.parse_args_into_dataclasses()
    if not data_args.output_dir:data_args.output_dir = str(PROJECT_ROOT / "outputs")
    if not data_args.data_basedir:data_args.data_basedir = str(PROJECT_ROOT / "data")
    # Initialize manager and data loader
    manager = MultiGPUManager(**asdict(model_args))
    data_mgr = DataManager(**asdict(data_args))
    
    try:
        manager.deploy_all()
        for eval_qry_dataset, eval_cand_dataset,task_name,dataset_parser,dataset_name,scope in data_mgr.prepare_data():
            dataset_start_time = time.time()
            print(model_args.model_name_or_path)
            output_path = os.path.join(data_args.output_dir, os.path.basename(model_args.model_name_or_path), task_name,dataset_parser, dataset_name)
            if dataset_parser==dataset_name:
                print(f"\n📊 [Task] Processing dataset: {dataset_parser}")
            else:
                print(f"\n📊 [Task] Processing dataset: {dataset_parser}_{dataset_name}")
            print(f"  Query size: {len(eval_qry_dataset)}, Candidate size: {len(eval_cand_dataset)}")
            print(f"  Dispatch Size per GPU: {model_args.dispatch_batch_size}")
            print(f"  Model Inference Batch: {model_args.infer_batch_size}")

            manager.run_inference(eval_qry_dataset, model_args, data_args, output_path, side="qry")
            manager.run_inference(eval_cand_dataset, model_args, data_args, output_path, side="cand")
            # Evaluate metrics
            evaluator = Evaluator(device=int(model_args.gpu_ids.split(",")[0]))
            evaluator.load_embeddings(os.path.join(output_path, "qry.jsonl"), os.path.join(output_path, "cand.jsonl"))
            results = evaluator.calculate_metrics(scope=scope)
            evaluator.save_and_report(results=results, save_path=os.path.join(output_path, "metrics.json"))
            evaluator.save_prediction_details(os.path.join(output_path, "details.jsonl"))
            # Calculate dataset execution time
            dataset_time = timedelta(seconds=int(time.time() - dataset_start_time))
            print(f"⏱️  [Time] Dataset '{dataset_name}' finished in: {dataset_time}")

    except Exception as e:
        print(f"❌ [Error] Runtime Exception: {e}")
        traceback.print_exc()
    finally:
        manager.close_all()
        # Calculate total execution time
        total_time = timedelta(seconds=int(time.time() - total_start_time))
        print("🛑 [System] Cluster shut down.")
        print(f"🚀 [Time] Total execution time: {total_time}\n")
        
if __name__ == "__main__":
    main()