import torch
import logging
from typing import List, Dict, Any
# 确保你的相对路径/绝对路径正确
from mmlongembed.src.model.backbone.embedders.jina_embeddings_v4 import JinaV4Embedder
from .base import BaseModelWorker

logger = logging.getLogger(__name__)

class JinaEWorker(BaseModelWorker): # 假设 BaseModelWorker 在你的环境中存在
    def deploy(self, **kwargs):
        self.model = JinaV4Embedder(
            model_name_or_path=self.model_name_or_path,
            torch_dtype=self.torch_dtype,
            device_map=self.device_map,
            trust_remote_code=self.trust_remote_code,
            low_cpu_mem_usage=self.low_cpu_mem_usage,
            attn_implementation=self.attn_implementation,
            max_length=self.max_length,
            default_instruction=self.default_instruction,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
            fps=self.fps,
            num_frames=self.num_frames,
            max_frames=self.max_frames,
            total_pixels=self.total_pixels,
            **self.extra_kwargs,
            **kwargs
        )
        self.device = self.model.device
        return self

    def get_embeddings(self, inputs: List[Dict[str, Any]], normalize: bool = True, task_label: str = "text-matching", prompt_name: str = None, **kwargs):
        if self.model is None:
            raise RuntimeError("Model not deployed. Call .deploy() first.")
        
        with torch.no_grad():
            embeddings = self.model.process(
                inputs, 
                normalize=normalize,
                task_label=task_label,
                prompt_name=prompt_name,
                **kwargs
            )
            
        # 兼容 Tensor 和 List[Tensor] 的转换
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().tolist()
        elif isinstance(embeddings, list):
            embeddings = [e.cpu().tolist() if isinstance(e, torch.Tensor) else e for e in embeddings]
            
        return embeddings