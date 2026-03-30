import torch
import logging
from abc import ABC, abstractmethod
from typing import Any, List, Dict, Optional, Union

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Worker")

class BaseModelWorker(ABC):
    def __init__(
        self, 
        model_name_or_path: str, 
        gpu_id: int = 0,                    # Primary GPU for data placement
        gpu_ids: Optional[List[int]] = None, # All GPUs in group (for TP > 1)
        tensor_parallel_size: int = 1,
        torch_dtype: str = "bfloat16",
        **kwargs
    ):
        self.model_name_or_path = model_name_or_path
        self.gpu_id = gpu_id                # Fix: store primary GPU ID
        self.gpu_ids = gpu_ids or [gpu_id]  # Fix: store all GPUs
        self.tensor_parallel_size = tensor_parallel_size
        self.torch_dtype = torch_dtype      # Fix: store dtype string
        self.model = None
        
        # Determine device for data placement
        self.device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
        
        logger.info(
            f"Worker configured for GPUs: {self.gpu_ids} "
            f"(primary: {gpu_id}, TP={tensor_parallel_size})"
        )

    @abstractmethod
    def deploy(self, **kwargs) -> None:
        """Load model weights to assigned GPU(s)."""
        pass

    @abstractmethod
    def get_embeddings(self, inputs: List[Dict[str, Any]], **kwargs) -> Any:
        """Run inference and return embeddings."""
        pass

    def release_memory(self) -> None:
        """Release GPU memory and cleanup."""
        if self.model is not None:
            del self.model
            self.model = None
            
        if torch.cuda.is_available():
            # Fix: synchronize before clearing cache to ensure operations complete
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            
        logger.info(f"Model on GPU {self.gpu_id} released.")