import torch
import logging
from typing import List, Dict, Any
from longvlm2vec.src.model.backbone.embedders.qwen3 import Qwen3VLEmbedder
from .base import BaseModelWorker

logger = logging.getLogger(__name__)

class Qwen3VLEWorker(BaseModelWorker):
    def deploy(self, **kwargs):
        logger.info(f"Deploying Qwen3VLEmbedder from {self.model_name_or_path} on GPUs {self.gpu_ids}")
        self.model = Qwen3VLEmbedder(
            model_name_or_path=self.model_name_or_path, 
            torch_dtype=self.torch_dtype,
            device_map="auto" if len(self.gpu_ids) > 1 else {"": self.device},
            **kwargs
        )
        return self

    def get_embeddings(self, inputs: List[Dict[str, Any]], normalize: bool = True, **kwargs):
        if self.model is None:
            raise RuntimeError("Model not deployed. Call .deploy() first.")
        
        with torch.no_grad():
            embeddings = self.model.process(inputs, normalize=normalize)
            
        # Convert to JSON-serializable format and move to CPU to free GPU memory
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().tolist()
            
        return embeddings