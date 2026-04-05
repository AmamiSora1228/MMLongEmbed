

import json
import logging
import os
import queue
import time
import threading
from torch.utils.data import DataLoader
from multiprocessing import Process, Queue, Event, set_start_method
from typing import List, Dict, Any, Optional
from tqdm import tqdm
from mmlongembed.src.data.collator import MultimodalEvalDataCollator
from mmlongembed.src.model.backbone import WORKER_REGISTRY
from mmlongembed.src.utils.decorators import timer

logger = logging.getLogger("MultiGPUManager")
set_start_method('spawn', force=True)


def worker_process(
    gpu_id: int,
    task_queue: Queue,
    result_queue: Queue,
    stop_event: Event,
    model_config: Dict[str, Any],
    worker_id: int
):
    if isinstance(gpu_id, (list, tuple)):
        cuda_visible = ",".join(str(g) for g in gpu_id)
    else:
        cuda_visible = str(gpu_id)
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible
    os.environ["WORKER_ID"] = str(worker_id)
    
    
    logger.info(f"[Worker {worker_id}] Started on GPU {gpu_id}")
    
    try:
        worker_cls = WORKER_REGISTRY[model_config["model_backbone"]]
        worker = worker_cls(
            model_name_or_path=model_config["model_name_or_path"],
            tensor_parallel_size=int(model_config["tensor_parallel_size"]),
            torch_dtype=model_config["torch_dtype"],
            trust_remote_code=model_config["trust_remote_code"],
            low_cpu_mem_usage=model_config["low_cpu_mem_usage"],
            attn_implementation=model_config.get("attn_implementation"),
            max_length=model_config["max_length"],
            default_instruction=model_config["default_instruction"],
            min_pixels=model_config["min_pixels"],
            max_pixels=model_config["max_pixels"],
            fps=model_config["fps"],
            num_frames=model_config["num_frames"],
            max_frames=model_config["max_frames"],
            total_pixels=model_config["total_pixels"],
        )
        
        deploy_config = model_config.get("deploy_config", {})
        worker.deploy(**deploy_config)
        
        result_queue.put((-1, f"worker_{worker_id}_init", True, None, None))
        logger.info(f"[Worker {worker_id}] Model deployed")
        
    except Exception as e:
        logger.error(f"[Worker {worker_id}] Init failed: {e}")
        result_queue.put((-1, f"worker_{worker_id}_init", False, None, str(e)))
        return
    
    processed = 0
    while not stop_event.is_set():
        try:
            task = task_queue.get(timeout=0.1)
        except queue.Empty:
            continue
        
        # 解包批次数据：(起始索引, ID列表, 输入列表, 元数据列表, 额外参数)
        batch_start_id, batch_query_ids, batch_inputs, batch_metas, kwargs = task
        
        try:
            # ✅ 直接传递整个 batch，利用底层高效并行
            batch_embeddings = worker.get_embeddings(batch_inputs, **kwargs)
            
            # ✅ 一次性返回整批结果
            result_queue.put((batch_start_id, batch_query_ids, True, batch_embeddings, None))
            processed += len(batch_query_ids)
            
        except Exception as e:
            import traceback  
            error_detail = f"{e}\n{traceback.format_exc()}"
            logger.error(f"[Worker {worker_id}] Batch {batch_start_id} (size={len(batch_query_ids)}) failed: {error_detail}")
            
            # 整批标记为失败
            result_queue.put((batch_start_id, batch_query_ids, False, None, error_detail))
    
    logger.info(f"[Worker {worker_id}] Processed {processed} samples, shutting down")
    try:
        if hasattr(worker, 'release_memory'):
            worker.release_memory()
    except:
        pass

class MultiGPUManager:

    def __init__(
        self,
        model_name_or_path: str,
        model_backbone: str,
        gpu_ids: str,
        tensor_parallel_size: int = 1,
        dtype: str = "bfloat16",
        trust_remote_code: bool = True,
        low_cpu_mem_usage: bool = True,
        attn_implementation: Optional[str] = None,
        max_length: int = 8192,
        default_instruction: str = "Represent the user's input.",
        min_pixels: int = 28*28*4,
        max_pixels: int = 1280*28*28,
        fps: float = 1.0,
        num_frames: int = 64,
        max_frames: int = 64,
        total_pixels: int = 10*28*28*768,
        **kwargs,
    ):
        self.model_name_or_path = model_name_or_path
        self.model_backbone = model_backbone
        

        all_gpus = [int(x.strip()) for x in gpu_ids.split(",") if x.strip()]
        if not all_gpus:
            raise ValueError("No valid GPU ids provided")
        
        if len(all_gpus) % tensor_parallel_size != 0:
                raise ValueError(
                    f"GPUs ({len(all_gpus)}) must be divisible by tensor_parallel_size ({tensor_parallel_size})"
                )
        gpu_groups = [
            all_gpus[i:i + tensor_parallel_size] 
            for i in range(0, len(all_gpus), tensor_parallel_size)
        ]
            
        self.worker_gpus = gpu_groups  
        self.tensor_parallel_size = tensor_parallel_size
        self.model_config = {
            "model_name_or_path": model_name_or_path,
            "model_backbone": model_backbone,
            "torch_dtype": dtype,
            "trust_remote_code": trust_remote_code,
            "low_cpu_mem_usage": low_cpu_mem_usage,
            "attn_implementation": attn_implementation,
            "max_length": max_length,
            "default_instruction": default_instruction,
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "fps": fps,
            "num_frames": num_frames,
            "max_frames": max_frames,
            "total_pixels": total_pixels,
            "deploy_config": {},
            "tensor_parallel_size": tensor_parallel_size,
        }
        
  
        self.task_queue = Queue()
        self.result_queue = Queue()
        self.stop_event = Event()
        self.worker_processes = []
        self.file_lock = threading.Lock()
        
        logger.info(f"Initialized {len(self.worker_gpus)} workers on GPUs {all_gpus}")
        
    
    def deploy_all(self, deploy_config: Optional[Dict[str, Any]] = None):

        self.model_config["deploy_config"] = deploy_config or {}
        
        for worker_id, gpu_id in enumerate(self.worker_gpus):
            p = Process(
                target=worker_process,
                args=(
                    gpu_id,
                    self.task_queue,
                    self.result_queue,
                    self.stop_event,
                    self.model_config,
                    worker_id
                )
            )
            p.start()
            self.worker_processes.append(p)
        

        logger.info("Waiting for workers to initialize...")
        initialized = 0
        failed = 0
        timeout = 300
        start = time.time()
        
        while initialized + failed < len(self.worker_processes):
            if time.time() - start > timeout:
                raise TimeoutError("Worker initialization timeout")
            
            try:
                result = self.result_queue.get(timeout=1.0)
                task_id, _, success, _, error = result
                if task_id == -1:  
                    if success:
                        initialized += 1
                    else:

                        failed += 1
                        logger.error(f"Worker init failed: {error}")
            except queue.Empty:
                continue
        
        if failed > 0:
            raise RuntimeError(f"{failed} workers failed to initialize")
        
        logger.info(f"All {initialized} workers ready")
    
    def _sync_write(self, output_file: str, data: dict):
        with self.file_lock:
            with open(output_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(data, ensure_ascii=False) + "\n")
    
    def batch_embedding(
        self,
        inputs: List[Any],
        query_ids: List[Any],
        output_file: Optional[str] = None,
        metadatas: Optional[List[Dict]] = None,
        batch_size: int = 1, 
        **kwargs
    ) -> List[Any]:

        if metadatas is None:
            metadatas = [None] * len(inputs)
        
        if not (len(inputs) == len(query_ids) == len(metadatas)):
            raise ValueError("Length mismatch")
        
        n = len(inputs)
        results = [None] * n
        
        logger.info(f"Submitting {n} tasks in batches of {batch_size}...")
        
        import threading

        def submit_tasks():
            for i in range(0, n, batch_size):
                end_idx = min(i + batch_size, n)
                batch_inputs = inputs[i:end_idx]
                batch_ids = query_ids[i:end_idx]
                batch_metas = metadatas[i:end_idx]
                
                task = (i, batch_ids, batch_inputs, batch_metas, kwargs)
                self.task_queue.put(task)
            
        submit_thread = threading.Thread(target=submit_tasks)
        submit_thread.start()

        completed = threading.Event()
        completed_count = [0]
        failed_count = [0]
        
        def collect():
            while completed_count[0] + failed_count[0] < n:
                try:
                    result = self.result_queue.get(timeout=0.5)
                    batch_start_id, batch_query_ids, success, batch_embeddings, error = result
                    
                    if batch_start_id < 0:  # 初始化信号
                        continue
                    
                    if success:
                        # ✅ 直接展开 batch 结果（worker 返回的是 list）
                        for offset, (query_id, emb) in enumerate(zip(batch_query_ids, batch_embeddings)):
                            idx = batch_start_id + offset
                            results[idx] = emb
                            completed_count[0] += 1
                            
                            if output_file:
                                meta = metadatas[idx] or {}
                                meta["id"] = query_id
                                save_data = {"id": query_id, "embedding": emb}
                                meta_clean = {k: v for k, v in meta.items() if k != "id"}
                                if meta_clean:
                                    save_data["metadata"] = meta_clean
                                self._sync_write(output_file, save_data)
                    else:
                        # 整批失败，全部标记为 None
                        logger.error(f"Batch {batch_start_id}-{batch_start_id+len(batch_query_ids)-1} failed: {error}")
                        for offset in range(len(batch_query_ids)):
                            idx = batch_start_id + offset
                            results[idx] = None
                            failed_count[0] += 1
                            
                except queue.Empty:
                    continue
            completed.set()
        
        collector = threading.Thread(target=collect)
        
        collector.start()
        submit_thread.join()
        with tqdm(total=n, desc="Embedding") as pbar:
            last = 0
            while not completed.is_set():
                curr = completed_count[0] + failed_count[0]
                if curr > last:
                    pbar.update(curr - last)
                    last = curr
        
        collector.join()
        logger.info(f"Done: {completed_count[0]} success, {failed_count[0]} failed")
        return results
    
    def run_inference(self,dataset,model_args,data_args,output_path,side):
        output_path = os.path.join(output_path, f"{side}.jsonl")
        processed_ids = self.get_processed_ids(output_path)
        if len(processed_ids) > 0:
            print(f"🔄 [Checkpoint] Found {len(processed_ids)} already processed {side} embeddings.")
        ids = [example["dataset_infos"]["id"] for example in dataset]
        keep_indices = [i for i, _id in enumerate(ids) if _id not in processed_ids]
        dataset = [dataset[i] for i in keep_indices]
        if not dataset:
            return None
        collate_fn = MultimodalEvalDataCollator(data_args, side)
        loader = DataLoader(
            dataset=dataset,
            batch_size=model_args.dispatch_batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=4,       
            pin_memory=True,
            prefetch_factor=2, 
            persistent_workers=True
        )
        for batch_inputs, dataset_infos in tqdm(loader, desc=f"🧬 [Encoding {side}]"):
            ids = [example["id"] for example in dataset_infos]
            self.batch_embedding(
                inputs=batch_inputs,
                query_ids=ids,          
                output_file=output_path,
                metadatas=dataset_infos,
                batch_size=model_args.infer_batch_size,
            )
    
    def get_processed_ids(self,file_path: str) -> set:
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
    
    def close_all(self):
        logger.info("Shutting down workers...")
        self.stop_event.set()
        while not self.task_queue.empty():
            try:
                self.task_queue.get_nowait()
            except:
                break

        for p in self.worker_processes:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        
        logger.info("All workers shut down")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close_all()
        return False

