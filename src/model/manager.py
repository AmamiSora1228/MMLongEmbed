import itertools
import json
import logging
import threading
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from tqdm import tqdm

from longvlm2vec.src.model.backbone import WORKER_REGISTRY
logger = logging.getLogger("MultiGPUManager")


class MultiGPUManager:
    """
    Administrative shell for managing multiple workers across GPUs.
    Supports tensor parallelism: each model instance can span multiple GPUs.
    """
    
    def __init__(
        self, 
        model_name_or_path: str,
        model_backbone: str,
        gpu_ids: str, 
        tensor_parallel_size: int = 1,
        concurrency_per_gpu: int = 4, 
        torch_dtype: str= "bfloat16",
    ):
        self.model_name_or_path = model_name_or_path
        self.model_backbone = model_backbone
        self.tensor_parallel_size = tensor_parallel_size
        self.torch_dtype = torch_dtype
        
        # Parse GPU ID list
        all_gpus = [int(x.strip()) for x in gpu_ids.split(",") if x.strip()]
        if not all_gpus:
            raise ValueError("No valid GPU ids provided")
        
        # Validate divisibility: total GPUs must be divisible by TP size
        if len(all_gpus) % tensor_parallel_size != 0:
            raise ValueError(
                f"Total GPUs ({len(all_gpus)}) must be divisible by "
                f"tensor_parallel_size ({tensor_parallel_size}). "
                f"Remainder: {len(all_gpus) % tensor_parallel_size}"
            )
        
        # Group GPUs by tensor_parallel_size
        # Example: gpus=[0,1,2,3], tp=2 → [[0,1], [2,3]]
        self.gpu_groups = [
            all_gpus[i:i + tensor_parallel_size] 
            for i in range(0, len(all_gpus), tensor_parallel_size)
        ]
        
        # Retrieve worker class from registry
        if model_backbone not in WORKER_REGISTRY:
            raise ValueError(
                f"Unknown backbone: {model_backbone}. "
                f"Available: {list(WORKER_REGISTRY.keys())}"
            )
        
        worker_cls = WORKER_REGISTRY[model_backbone]
        
        # Instantiate workers, each assigned to a GPU group
        self.workers = []
        for i, gpu_group in enumerate(self.gpu_groups):
            try:
                worker = worker_cls(
                    model_name_or_path=self.model_name_or_path,
                    torch_dtype=self.torch_dtype,
                    gpu_id=gpu_group[0],      # Primary GPU for compatibility
                    gpu_ids=gpu_group,        # All GPUs in this group
                    tensor_parallel_size=len(gpu_group)for id {meta.get('id', 'unknown')}
                )
                self.workers.append(worker)
                logger.info(f"Worker {i} initialized on GPUs {gpu_group}")
            except Exception as e:
                logger.error(f"Failed to create worker {i} on GPUs {gpu_group}: {e}")
                raise
        
        # Least-connections load balancing tracker
        self.worker_loads = [0] * len(self.workers)
        self.load_lock = threading.Lock()
        
        # Global concurrency control
        total_concurrency = len(self.workers) * concurrency_per_gpu
        self.semaphore = threading.Semaphore(total_concurrency)
        self.file_lock = threading.Lock()
        
        # Thread pool for parallel execution
        self.executor = ThreadPoolExecutor(max_workers=total_concurrency)
        
        logger.info(
            f"Initialized {len(self.workers)} workers "
            f"(TP={tensor_parallel_size} each) across {len(all_gpus)} GPUs"
        )

    def _get_least_busy_worker(self) -> int:
        """Select worker with minimum active tasks (least-connections strategy)."""
        with self.load_lock:
            return self.worker_loads.index(min(self.worker_loads))

    def deploy_all(self, deploy_config: Optional[Dict[str, Any]] = None):
        """
        Deploy all workers. Each worker handles its own multi-GPU initialization
        via device_map or tensor parallelism internally.
        """
        deploy_config = deploy_config or {}
        for i, worker in enumerate(self.workers):
            try:
                worker.deploy(**deploy_config)
                logger.info(f"Worker {i} (GPUs {self.gpu_groups[i]}) deployed")
            except Exception as e:
                logger.error(f"Worker {i} deployment failed: {e}")
                raise

    def _process_single(
        self, 
        worker_idx: int, 
        messages: Any, 
        meta: Optional[Dict], 
        output_file: Optional[str], 
        **kwargs
    ):
        """
        Process a single task under semaphore control.
        Tracks load count for load balancing.
        """
        with self.semaphore:
            # Increment load counter for selected worker
            with self.load_lock:
                self.worker_loads[worker_idx] += 1
            
            try:
                worker = self.workers[worker_idx]
                vec = worker.get_embeddings(messages, **kwargs)
                
                # Atomic file write if output path specified
                if output_file:
                    save_data = {"embedding": vec}
                    if meta:
                        save_data["metadata"] = meta
                    self._sync_write(output_file, save_data)
                
                return vec
                
            except Exception as e:
                logger.error(
                    f"Error on worker {worker_idx} "
                    f"(GPUs {self.gpu_groups[worker_idx]}) "
                    f"for id {meta.get('id', 'unknown')}: {e}"
                )
                raise
            
            finally:
                # Decrement load counter regardless of success/failure
                with self.load_lock:
                    self.worker_loads[worker_idx] -= 1

    def _sync_write(self, output_file: str, data: dict):
        """Thread-safe JSON line write."""
        with self.file_lock:
            with open(output_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(data, ensure_ascii=False) + "\n")
                f.flush()

    def batch_embedding(
        self, 
        inputs: List[Any], 
        query_ids: List[Any], 
        output_file: Optional[str] = None,
        metadatas: Optional[List[Dict]] = None, 
        **kwargs
    ) -> List[Any]:
        """
        Batch inference with dynamic load balancing.
        Distributes tasks to workers using least-connections strategy.
        """
        if metadatas is None:
            metadatas = [None] * len(inputs)
            
        if not (len(inputs) == len(query_ids) == len(metadatas)):
            raise ValueError("inputs, query_ids, and metadatas must have same length")

        results = [None] * len(inputs)
        futures = {}
        
        # Submit tasks with dynamic worker selection
        for i, (inp, q_id, meta) in enumerate(zip(inputs, query_ids, metadatas)):
            meta_copy = dict(meta) if meta else {}
            meta_copy["id"] = q_id

            # Select least busy worker (accounting for TP > 1 internally)
            worker_idx = self._get_least_busy_worker()
            future = self.executor.submit(
                self._process_single, 
                worker_idx, inp, meta, output_file, **kwargs
            )
            futures[future] = i
        
        # Collect results with progress bar
        for future in tqdm(as_completed(futures), total=len(inputs), desc="Embedding"):
            i = futures[future]
            try:
                results[i] = future.result()
            except Exception as e:
                logger.error(f"Task failed for id {query_ids[i]}: {e}")
                results[i] = None  # Or re-raise based on error handling policy
        
        return results

    def close_all(self):
        """Graceful shutdown: stop executor and release all GPU memory."""
        logger.info("Shutting down workers...")
        
        # Wait for all pending tasks to complete
        self.executor.shutdown(wait=True)
        
        # Release each worker's resources
        for i, worker in enumerate(self.workers):
            try:
                if hasattr(worker, 'release_memory'):
                    worker.release_memory()
                logger.info(f"Worker {i} (GPUs {self.gpu_groups[i]}) released")
            except Exception as e:
                logger.error(f"Error releasing worker {i}: {e}")

    def __enter__(self):
        """Context manager entry."""
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup."""
        self.close_all()
        return False

    def __del__(self):
        """Ensure cleanup on unexpected termination."""
        try:
            self.close_all()
        except:
            pass