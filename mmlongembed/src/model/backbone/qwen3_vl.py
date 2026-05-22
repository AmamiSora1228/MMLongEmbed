import torch
import logging
from typing import List, Dict, Any
from mmlongembed.src.model.backbone.embedders.qwen3_vl import Qwen3VLEmbedder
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

    def preprocess(self, inputs: List[Dict[str, Any]]):
        """CPU-heavy preprocessing: format inputs + tokenize + vision processing.
        Returns preprocessed tensors (still on CPU) for later GPU forward."""
        conversations = [self.model.format_model_input(ele) for ele in inputs]
        processed_inputs = self.model._preprocess_inputs(conversations)
        return processed_inputs

    def forward_from_preprocessed(self, processed_inputs, normalize: bool = True, **kwargs):
        """GPU forward: move preprocessed tensors to device and run model."""
        processed_inputs = {k: v.to(self.model.model.device) for k, v in processed_inputs.items()}
        with torch.no_grad():
            outputs = self.model.forward(processed_inputs)
        embeddings = self.model._pooling_last(outputs['last_hidden_state'], outputs['attention_mask'])
        if normalize:
            import torch.nn.functional as F
            embeddings = F.normalize(embeddings, p=2, dim=-1)
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().tolist()
        return embeddings

    def get_embeddings(self, inputs: List[Dict[str, Any]], normalize: bool = True, **kwargs):
        if self.model is None:
            raise RuntimeError("Model not deployed. Call .deploy() first.")

        with torch.no_grad():
            embeddings = self.model.process(inputs, normalize=normalize)

        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().tolist()

        return embeddings