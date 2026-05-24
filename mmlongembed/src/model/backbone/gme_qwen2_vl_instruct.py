import torch
import logging
from typing import List, Dict, Any
# Ensure import paths are correct
from mmlongembed.src.model.backbone.embedders.gme_qwen2_vl_instruct import GmeEmbedder
from .base import BaseModelWorker

logger = logging.getLogger(__name__)

class GmeEWorker(BaseModelWorker):
    def deploy(self, **kwargs):
        self.model = GmeEmbedder(
            model_name_or_path=self.model_name_or_path,
            torch_dtype=getattr(self, 'torch_dtype', torch.float16),
            device_map=getattr(self, 'device_map', None),
            trust_remote_code=getattr(self, 'trust_remote_code', True),
            default_instruction=getattr(self, 'default_instruction', ""),
            **getattr(self, 'extra_kwargs', {}),
            **kwargs
        )
        self.device = self.model.device
        return self

    def get_embeddings(self, inputs: List[Dict[str, Any]], normalize: bool = True, **kwargs):
        if self.model is None:
            raise RuntimeError("Model not deployed. Call .deploy() first.")
        
        with torch.no_grad():
            embeddings = self.model.process(
                inputs, 
                normalize=normalize,
                **kwargs
            )
            
        # Return List[List[float]] for external callers
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().tolist()
            
        return embeddings