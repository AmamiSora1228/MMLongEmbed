#!/usr/bin/env python3
"""
Multi-modal Embedding Evaluation Script
Supports query/candidate encoding + ranking metrics evaluation
"""
import os
import traceback
from dataclasses import asdict
from transformers import HfArgumentParser
from longvlm2vec.src.data.manager import DataManager
from longvlm2vec.src.utils.evaluator import Evaluator
from longvlm2vec.src.model.manager import MultiGPUManager
from longvlm2vec.src.arguments import DataArguments, ModelArguments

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
            output_path = os.path.join(data_args.output_dir, os.path.basename(model_args.model_name_or_path),dataset_name)
            os.makedirs(output_path, exist_ok=True)
            print(f"\n📊 [Task] Processing dataset: {dataset_name}")
            
            # Calculate batch size based on GPU count and concurrency
            batch_size = model_args.batch_size


            print(f"  Query size: {len(eval_qry_dataset)}, Candidate size: {len(eval_cand_dataset)}")
            print(f"  Batch size: {batch_size}")

            manager.run_inference(eval_qry_dataset,batch_size,data_args,output_path,side="qry")
            manager.run_inference(eval_cand_dataset,batch_size,data_args,output_path,side="cand")

            # Evaluate metrics
            evaluator = Evaluator(device=int(model_args.gpu_ids.split(",")[0]))
            evaluator.load_embeddings(os.path.join(output_path, f"qry.jsonl"), os.path.join(output_path, f"cand.jsonl"))
            results = evaluator.calculate_metrics()
            evaluator.save_and_report(results=results, save_path=os.path.join(output_path, f"metrics.json"))

    except Exception as e:
        print(f"❌ [Error] Runtime Exception: {e}")
        traceback.print_exc()
    finally:
        manager.close_all()
        print("🛑 [System] Cluster shut down.")
        
if __name__ == "__main__":
    main()