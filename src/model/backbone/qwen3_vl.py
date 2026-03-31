import torch
import logging
from typing import List, Dict, Any
from longvlm2vec.src.model.backbone.embedders.qwen3_vl import Qwen3VLEmbedder
from .base import BaseModelWorker

logger = logging.getLogger(__name__)

class Qwen3VLEWorker(BaseModelWorker):
    def deploy(self, **kwargs):
        self.model = Qwen3VLEmbedder(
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

    def get_embeddings(self, inputs: List[Dict[str, Any]], normalize: bool = True, **kwargs):
        if self.model is None:
            raise RuntimeError("Model not deployed. Call .deploy() first.")
        
        with torch.no_grad():
            embeddings = self.model.process([inputs], normalize=normalize)
            
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().tolist()
            
        return embeddings