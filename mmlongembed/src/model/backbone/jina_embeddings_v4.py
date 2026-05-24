import torch
import logging
from typing import List, Dict, Any
# Ensure import paths are correct
from mmlongembed.src.model.backbone.embedders.jina_embeddings_v4 import JinaV4Embedder
from .base import BaseModelWorker

logger = logging.getLogger(__name__)

class JinaEWorker(BaseModelWorker):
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
            
        # Handle both Tensor and List[Tensor] conversions
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().tolist()
        elif isinstance(embeddings, list):
            embeddings = [e.cpu().tolist() if isinstance(e, torch.Tensor) else e for e in embeddings]
            
        return embeddings