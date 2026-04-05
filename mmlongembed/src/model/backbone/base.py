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
        tensor_parallel_size: int = 1,
        torch_dtype: str = "bfloat16",
        device_map: Optional[Union[str, Dict]] = None,
        trust_remote_code: bool = True,
        low_cpu_mem_usage: bool = True,
        attn_implementation: Optional[str] = None,
        max_length: int = 8192,
        default_instruction: str = "Represent the user's input.",
        min_pixels: int = 28 * 28 * 4,
        max_pixels: int = 1280 * 28 * 28,
        fps: float = 1.0,
        num_frames: int = 64,
        max_frames: int = 64,
        total_pixels: int = 10 * 28 * 28 * 768,
        **kwargs
    ):
        self.model_name_or_path = model_name_or_path
        self.tensor_parallel_size = tensor_parallel_size
        self.torch_dtype = torch_dtype
        self.device_map = device_map
        self.trust_remote_code = trust_remote_code
        self.low_cpu_mem_usage = low_cpu_mem_usage
        self.attn_implementation = attn_implementation
        self.max_length = max_length
        self.default_instruction = default_instruction
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.fps = fps
        self.num_frames = num_frames
        self.max_frames = max_frames
        self.total_pixels = total_pixels
        self.extra_kwargs = kwargs
        
        self.model = None
        self.device = None

    @abstractmethod
    def deploy(self, **kwargs) -> None:
        pass

    @abstractmethod
    def get_embeddings(self, inputs: List[Dict[str, Any]], **kwargs) -> Any:
        pass

    def release_memory(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        logger.info(f"Model on GPU {self.gpu_id} released.")