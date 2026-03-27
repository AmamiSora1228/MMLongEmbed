
import os
import json
import httpx
import signal
import subprocess
import asyncio
import itertools
from typing import List, Dict, Any ,Literal
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm
from longvlm2vec.src.utils.decorators import timer
from longvlm2vec.src.utils.tools import *

import base64
import io
from openai import OpenAI
from openai._types import NOT_GIVEN, NotGiven
from openai.types.create_embedding_response import CreateEmbeddingResponse
from PIL import Image

async def create_chat_embeddings(
    client: AsyncOpenAI, 
    messages: list,
    model: str,
    encoding_format: Literal["base64", "float"] = "float",
    continue_final_message: bool = True,
    add_special_tokens: bool = True,
) -> CreateEmbeddingResponse:
    return await client.post(
        "embeddings",
        cast_to=CreateEmbeddingResponse,
        body={
            "messages": messages,
            "model": model,
            "encoding_format": encoding_format,
            "continue_final_message": continue_final_message,
            "add_special_tokens": add_special_tokens,
        },
    )

class VLLMWorker:
    """Manages a vLLM instance on a single GPU."""
    def __init__(self, model_name: str, port: int, gpu_id: str):
        self.model_name = model_name
        self.port = port
        self.gpu_id = str(gpu_id)
        self.process = None
        self.client = None
        self.actual_model_name = None

    def deploy(self, log_dir: str = "./logs", **deploy_params):
        """Builds command and launches the vLLM server using deployment-specific params."""
        os.makedirs(log_dir, exist_ok=True)
        log_file_path = os.path.join(log_dir, f"vllm_gpu{self.gpu_id}_port{self.port}.log")
        abs_log_path = os.path.abspath(log_file_path)

        # Base mandatory params for embedding tasks
        vllm_params = {
            "model": self.model_name,  
            "port": self.port,          
            "host": "0.0.0.0",      
            "runner": "pooling",  
            "trust_remote_code": True,   
            "dtype": "bfloat16",        
        }

        # Override defaults with any provided deploy_params (from dataclass)
        vllm_params.update(deploy_params)

        # Build CLI command
        cmd = ["python", "-m", "vllm.entrypoints.openai.api_server"]
        # Assuming dict_to_args converts {"key": "val"} to ["--key", "val"]
        
        cmd.extend(dict_to_args(vllm_params))

        env = os.environ.copy()
        print(cmd)
        env["CUDA_VISIBLE_DEVICES"] = self.gpu_id
        
        print(f"\n" + "="*75)
        print(f"🚀 [GPU {self.gpu_id}] Launching vLLM on Port {self.port}...")
        print(f"📝 [LOG] {abs_log_path}")
        print("="*75)

        self.log_file = open(log_file_path, "w")
        self.process = subprocess.Popen(
            cmd, env=env, stdout=self.log_file, stderr=self.log_file, text=True
        )
        self.client = AsyncOpenAI(
            base_url=f"http://127.0.0.1:{self.port}/v1", 
            api_key="EMPTY",

        )

    async def wait_until_ready(self):
        """Health check loop waiting for the /v1/models endpoint."""
        while True:
            try:
                models = await self.client.models.list()
                if models and models.data:
                    self.actual_model_name = models.data[0].id
                    print(f"✅ [Port {self.port}] Worker is ONLINE.")
                    print(f"📋 [Port {self.port}] Model name: {self.actual_model_name}")
                break
            except Exception as e:
                print(f"⏳ [Port {self.port}] Waiting for vLLM... ({e})")
                await asyncio.sleep(5) 

    async def async_embedding(self, messages: Any, **kwargs):
        """Sends an embedding request to this specific worker."""
        # For multimodal, input_data is a List[Dict] (the 'content' list)
        model_name = self.actual_model_name if self.actual_model_name else self.model_name
        response = await create_chat_embeddings(
                        self.client,
                        messages=messages,
                        model="Qwen3-VL-Embedding-8B",
                        continue_final_message=True, 
                        add_special_tokens=True)
        return response.data[0].embedding

    def close(self):
        """Gracefully terminate the vLLM subprocess."""
        if self.process and self.process.poll() is None:
            os.kill(self.process.pid, signal.SIGTERM)

class MultiGPUVLLMManager:
    """Administrative shell for managing multiple workers across GPUs."""
    def __init__(self, model_name: str, gpu_ids: str, base_port: int, concurrency_per_gpu: int, log_dir: str):
        self.model_name = model_name
        self.gpu_list = gpu_ids.split(",")
        self.base_port = base_port
        self.log_dir = log_dir
        
        self.workers = [
            VLLMWorker(self.model_name, self.base_port + i, gid)
            for i, gid in enumerate(self.gpu_list)
        ]
        self.worker_cycle = itertools.cycle(self.workers)
        # Controls global concurrency across the cluster
        self.semaphore = asyncio.Semaphore(len(self.workers) * concurrency_per_gpu)
        self.file_lock = asyncio.Lock()

    def deploy_all(self, deploy_config: Dict[str, Any]):
        """Starts all workers. Cleans up config to avoid parameter collision."""
        print(f"📦 Deploying cluster with {len(self.workers)} workers...")
        
        # Scrub keys that are handled by the Manager/Worker init to avoid 'multiple values' errors
        scrubbed_config = deploy_config.copy()
        for key in ["log_dir", "model", "port", "gpu_ids", "model_name"]:
            scrubbed_config.pop(key, None)

        for worker in self.workers:
            worker.deploy(log_dir=self.log_dir, **scrubbed_config)

    async def wait_all(self):
        """Wait for all cluster workers to pass health checks."""
        await asyncio.gather(*(w.wait_until_ready() for w in self.workers))

    async def batch_embedding(self, inputs: List[Any], query_ids: List[Any], output_file: str, metadatas: List[Dict] = None, **kwargs):
        async def dispatched_task(messages, q_id, meta):
            async with self.semaphore:
                worker = next(self.worker_cycle)
                vec = await worker.async_embedding(messages, **kwargs)
                if output_file:
                    async with self.file_lock:
                        with open(output_file, "a", encoding="utf-8") as f:
                            save_data = {"id": q_id, "embedding": vec}
                            if meta:
                                save_data["metadata"] = meta
                            f.write(json.dumps(save_data) + "\n")
                return vec

        if metadatas is None:
            metadatas = [None] * len(inputs)
        tasks = [dispatched_task(inp, i, m) for inp, i, m in zip(inputs, query_ids, metadatas)]
        return await tqdm.gather(*tasks, desc="Embedding Extraction")

    def close_all(self):
        """Shutdown all workers in the cluster."""
        for w in self.workers: w.close()