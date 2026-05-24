#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MultiGPUManager: Multi-GPU inference manager (optimized version)
Optimizations over original:
  1. Prefetch pipeline: CPU preprocessing overlaps with GPU forward via ready_queue
  2. BatchWriter: bulk disk I/O instead of per-sample writes
  3. Clean double-buffer: ready_queue(maxsize=2) decouples CPU/GPU threads
"""

import json
import logging
import os
import queue
import threading
import time
from multiprocessing import Process, Queue, Event, set_start_method
from typing import List, Dict, Any, Optional
from torch.utils.data import DataLoader
from tqdm import tqdm
from mmlongembed.src.data.collator import MultimodalEvalDataCollator
from mmlongembed.src.model.backbone import WORKER_REGISTRY

logger = logging.getLogger("MultiGPUManager")
set_start_method('spawn', force=True)

# Communication protocol: 6-element tuple
# (batch_idx, sample_ids, batch_metas, success, data, error_msg)


class BatchWriter:
    """Thread-safe batch writer: accumulates results and flushes in bulk."""

    def __init__(self, output_file: str, flush_interval: int = 100,
                 max_buffer_bytes: int = 16 * 1024 * 1024):
        self.output_file = output_file
        self.flush_interval = flush_interval
        self.max_buffer_bytes = max_buffer_bytes
        self._buffer: List[str] = []
        self._buffer_bytes = 0
        self._lock = threading.Lock()

    def write(self, data: dict):
        line = json.dumps(data, ensure_ascii=False) + "\n"
        with self._lock:
            self._buffer.append(line)
            self._buffer_bytes += len(line.encode("utf-8"))
            if len(self._buffer) >= self.flush_interval or self._buffer_bytes >= self.max_buffer_bytes:
                self._flush_unlocked()

    def flush(self):
        with self._lock:
            self._flush_unlocked()

    def _flush_unlocked(self):
        if not self._buffer:
            return
        with open(self.output_file, "a", encoding="utf-8") as f:
            f.writelines(self._buffer)
        self._buffer.clear()
        self._buffer_bytes = 0

    def close(self):
        self.flush()


def worker_process(
    gpu_id: int,
    task_queue: Queue,
    result_queue: Queue,
    stop_event: Event,
    model_config: Dict[str, Any],
    worker_id: int
):
    """Worker process with prefetch pipeline for CPU/GPU overlap."""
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
            gpu_id=cuda_visible,
        )

        deploy_config = model_config.get("deploy_config", {})
        worker.deploy(**deploy_config)

        result_queue.put((-1, [], [], True, f"worker_{worker_id}_init", None))
        logger.info(f"[Worker {worker_id}] Model deployed")

    except Exception as e:
        import traceback
        error_detail = f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}"
        logger.error(f"[Worker {worker_id}] Init failed:\n{error_detail}")
        result_queue.put((-1, [], [], False, None, error_detail))
        return

    # Check if worker supports split preprocess/forward for CPU/GPU overlap
    has_prefetch = (
        hasattr(worker, 'preprocess') and callable(worker.preprocess) and
        hasattr(worker, 'forward_from_preprocessed') and callable(worker.forward_from_preprocessed)
    )

    if has_prefetch:
        logger.info(f"[Worker {worker_id}] Prefetch pipeline enabled")
    else:
        logger.info(f"[Worker {worker_id}] Prefetch pipeline not available (passthrough mode)")

    # Double-buffer: prefetch thread puts preprocessed tasks here,
    # main thread pulls and runs GPU forward.
    # maxsize=2 ensures at most 1 extra preprocessed batch is buffered.
    ready_queue = queue.Queue(maxsize=2)

    def prefetch_loop():
        """Background thread: pull tasks, run CPU preprocessing, put in ready_queue.
        While GPU runs batch N, this thread preprocesses batch N+1 on CPU."""
        while not stop_event.is_set():
            try:
                task = task_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            batch_idx, sample_ids, batch_inputs, batch_metas, kwargs = task

            if has_prefetch:
                try:
                    preprocessed = worker.preprocess(batch_inputs)
                    ready_queue.put((batch_idx, sample_ids, batch_metas,
                                     ('preprocessed', preprocessed), kwargs, None))
                except Exception as e:
                    import traceback
                    ready_queue.put((batch_idx, sample_ids, batch_metas,
                                     None, kwargs, f"{e}\n{traceback.format_exc()}"))
            else:
                # Passthrough: no preprocessing, just forward raw inputs
                ready_queue.put((batch_idx, sample_ids, batch_metas,
                                 ('raw', batch_inputs), kwargs, None))

    pf_thread = threading.Thread(target=prefetch_loop, daemon=True)
    pf_thread.start()

    processed = 0

    # Main loop: take preprocessed tasks from ready_queue and run GPU forward
    while not stop_event.is_set():
        try:
            item = ready_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        batch_idx, sample_ids, batch_metas, data, kwargs, error = item

        if error is not None:
            result_queue.put((batch_idx, sample_ids, batch_metas, False, None, error))
            continue

        try:
            data_type, data_content = data
            if data_type == 'preprocessed':
                embeddings = worker.forward_from_preprocessed(data_content, **kwargs)
            else:
                embeddings = worker.get_embeddings(inputs=data_content, **kwargs)

            result_queue.put((batch_idx, sample_ids, batch_metas, True, embeddings, None))
            processed += len(sample_ids)

        except Exception as e:
            import traceback
            error_detail = f"{e}\n{traceback.format_exc()}"
            logger.error(f"[Worker {worker_id}] Batch {batch_idx} (size={len(sample_ids)}) failed: {error_detail}")
            result_queue.put((batch_idx, sample_ids, batch_metas, False, None, error_detail))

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
        checkpoint_path: Optional[str] = None,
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
            "deploy_config": {"checkpoint_path": checkpoint_path} if checkpoint_path else {},
            "tensor_parallel_size": tensor_parallel_size,
        }

        self.task_queue = Queue()
        self.result_queue = Queue()
        self.stop_event = Event()
        self.worker_processes = []
        self.file_lock = threading.Lock()

        logger.info(f"Initialized {len(self.worker_gpus)} workers on GPUs {all_gpus}")

    def deploy_all(self, deploy_config: Optional[Dict[str, Any]] = None):
        """Start all Worker processes and wait for initialization"""
        if deploy_config:
            self.model_config["deploy_config"].update(deploy_config)

        original_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")

        for worker_id, gpu_id in enumerate(self.worker_gpus):
            cuda_visible = ",".join(str(g) for g in gpu_id) if isinstance(gpu_id, (list, tuple)) else str(gpu_id)
            os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible

            p = Process(
                target=worker_process,
                args=(gpu_id, self.task_queue, self.result_queue,
                      self.stop_event, self.model_config, worker_id)
            )
            p.start()
            self.worker_processes.append(p)

        if original_cuda is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = original_cuda
        else:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)

        logger.info("Waiting for workers to initialize...")
        initialized = 0
        failed = 0
        timeout = 30000000000
        start = time.time()

        while initialized + failed < len(self.worker_processes):
            if time.time() - start > timeout:
                raise TimeoutError("Worker initialization timeout")
            try:
                result = self.result_queue.get(timeout=1.0)
                batch_idx, sample_ids, batch_metas, success, data, error_msg = result
                if batch_idx == -1:
                    if success:
                        initialized += 1
                    else:
                        failed += 1
                        logger.error(f"Worker init failed: {error_msg}")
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
        sample_ids: List[str],
        output_file: Optional[str] = None,
        metadatas: Optional[List[Dict]] = None,
        batch_size: int = 1,
        **kwargs
    ) -> List[Any]:
        if metadatas is None:
            metadatas = [None] * len(inputs)
        if not (len(inputs) == len(sample_ids) == len(metadatas)):
            raise ValueError("Length mismatch: inputs, sample_ids, metadatas")

        n = len(inputs)
        results = [None] * n
        logger.info(f"Submitting {n} tasks in batches of {batch_size}...")

        writer = BatchWriter(output_file) if output_file else None

        def submit_tasks():
            for i in range(0, n, batch_size):
                end_idx = min(i + batch_size, n)
                task = (i, sample_ids[i:end_idx], inputs[i:end_idx],
                        metadatas[i:end_idx], kwargs)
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
                    batch_idx, batch_sample_ids, batch_metas, success, batch_embeddings, error_msg = result
                    if batch_idx < 0:
                        continue
                    if success:
                        for offset, (sid, meta, emb) in enumerate(zip(batch_sample_ids, batch_metas, batch_embeddings)):
                            idx = batch_idx + offset
                            results[idx] = emb
                            completed_count[0] += 1
                            if writer:
                                meta_clean = {k: v for k, v in (meta or {}).items() if k != "id"}
                                save_data = {"id": sid, "embedding": emb}
                                if meta_clean:
                                    save_data["metadata"] = meta_clean
                                writer.write(save_data)
                    else:
                        logger.error(f"Batch {batch_idx}-{batch_idx+len(batch_sample_ids)-1} failed: {error_msg}")
                        for offset in range(len(batch_sample_ids)):
                            idx = batch_idx + offset
                            results[idx] = None
                            failed_count[0] += 1
                except queue.Empty:
                    continue
            if writer:
                writer.close()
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

    def run_inference(self, dataset, model_args, data_args, output_path, side):
        os.makedirs(output_path, exist_ok=True)
        file_side = "qry" if side in ["query", "qry"] else "cand"
        output_file_path = os.path.join(output_path, f"{file_side}.jsonl")

        processed_ids = self.get_processed_ids(output_file_path)
        logger.info(f"Already processed {side} samples: {len(processed_ids)}")

        filtered_dataset = []
        for item in dataset:
            original_id = str(item.get("id", f"missing_id_{len(filtered_dataset)}"))
            if original_id in processed_ids:
                continue
            item_copy = item.copy()
            if "metadata" not in item_copy:
                item_copy["metadata"] = {}
            else:
                item_copy["metadata"] = item_copy["metadata"].copy()
            item_copy["metadata"]["_original_id"] = original_id
            filtered_dataset.append(item_copy)

        if not filtered_dataset:
            logger.info(f"No new samples to process for {side}")
            return None

        total_samples = len(filtered_dataset)
        logger.info(f"Processing {total_samples} {side} samples (shuffle enabled)")

        collate_fn = MultimodalEvalDataCollator(
            data_args=data_args,
            encode_side='qry' if side in ['query', 'qry'] else 'cand'
        )
        loader = DataLoader(
            dataset=filtered_dataset,
            batch_size=model_args.dispatch_batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=4,
            pin_memory=True,
            prefetch_factor=2,
            persistent_workers=True
        )

        completed_count = [0]
        failed_count = [0]
        writer = BatchWriter(output_file_path, flush_interval=100)

        def collector():
            with tqdm(total=total_samples, desc=f"[{side} inference]") as pbar:
                while completed_count[0] + failed_count[0] < total_samples:
                    try:
                        result = self.result_queue.get(timeout=1.0)
                        batch_idx, batch_sample_ids, batch_metas, success, batch_embeddings, error_msg = result
                        if batch_idx == -1:
                            if not success:
                                logger.error(f"Worker status: {error_msg}")
                            continue
                        if success:
                            for sid, meta, emb in zip(batch_sample_ids, batch_metas, batch_embeddings):
                                meta_clean = {k: v for k, v in meta.items() if k != "id"}
                                save_data = {"id": sid, "embedding": emb, "metadata": meta_clean}
                                writer.write(save_data)
                                completed_count[0] += 1
                                pbar.update(1)
                        else:
                            logger.error(f"Batch {batch_idx} failed: {error_msg}")
                            failed_count[0] += len(batch_sample_ids)
                            pbar.update(len(batch_sample_ids))
                    except queue.Empty:
                        if self.stop_event.is_set():
                            break
            writer.close()

        col_thread = threading.Thread(target=collector)
        col_thread.start()
        batch_idx = 0
        infer_bs = model_args.infer_batch_size

        for batch_inputs, batch_metas in loader:
            n = len(batch_inputs)
            for i in range(0, n, infer_bs):
                sub_inputs = batch_inputs[i : i + infer_bs]
                sub_metas = batch_metas[i : i + infer_bs]
                sub_sample_ids = [meta.get("id", f"unknown_{batch_idx}_{j}") for j, meta in enumerate(sub_metas)]
                self.task_queue.put((batch_idx, sub_sample_ids, sub_inputs, sub_metas, {}))
                batch_idx += 1

        col_thread.join()
        logger.info(f"{side} extraction complete: {completed_count[0]} succeeded, {failed_count[0]} failed")

    def get_processed_ids(self, file_path: str) -> set:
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
