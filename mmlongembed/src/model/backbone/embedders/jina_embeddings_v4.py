import torch
import torch.nn.functional as F
import numpy as np
import logging
from PIL import Image
from typing import Optional, List, Dict, Any

from transformers import AutoModel

logger = logging.getLogger(__name__)

# Constants for configuration
MAX_LENGTH = 32768
IMAGE_BASE_FACTOR = 16
IMAGE_FACTOR = IMAGE_BASE_FACTOR * 2
MIN_PIXELS = 4 * IMAGE_FACTOR * IMAGE_FACTOR
MAX_PIXELS = 8500 * IMAGE_FACTOR * IMAGE_FACTOR 
FPS = 1
MAX_FRAMES = 64
FRAME_MAX_PIXELS = 768 * IMAGE_FACTOR * IMAGE_FACTOR
MAX_TOTAL_PIXELS = 10 * FRAME_MAX_PIXELS

class JinaV4Embedder():
    def __init__(
        self, 
        model_name_or_path: str = "jinaai/jina-embeddings-v4", 
        max_length: int = MAX_LENGTH,
        min_pixels: int = MIN_PIXELS,
        max_pixels: int = MAX_PIXELS,
        total_pixels: int = MAX_TOTAL_PIXELS,
        fps: float = FPS,
        num_frames: int = MAX_FRAMES,
        max_frames: int = MAX_FRAMES,
        gpu_id: str="1",
        default_instruction: str = "",
        **kwargs
    ):
        self.gpu_id = str(gpu_id)
        self.max_length = max_length
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.total_pixels = total_pixels
        self.fps = fps
        self.num_frames = num_frames
        self.max_frames = max_frames
        self.default_instruction = default_instruction
        
        if torch.cuda.is_available():
            target_device = f"cuda:{self.gpu_id}" if self.gpu_id.isdigit() else "cuda"
        else:
            target_device = "cpu"
        device_map = kwargs.pop("device_map", {"": target_device})
        
        torch_dtype = kwargs.pop("torch_dtype", torch.bfloat16)
        trust_remote_code = kwargs.pop("trust_remote_code", True)
        attn_implementation = kwargs.pop("attn_implementation", "sdpa")
        
        self.model = AutoModel.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
            attn_implementation=attn_implementation,     
            device_map=device_map,
            torch_dtype=torch_dtype,
            **kwargs
        ).to("cuda")
        
        self.device = next(self.model.parameters()).device
        self.model.eval()
        print(f"Model successfully loaded and strictly pinned to: {self.device}")

    def process(self, inputs: List[Dict[str, Any]], normalize: bool = True, task_label: str = "text-matching", prompt_name: Optional[str] = None, return_multivector: bool = False) -> Any:
        text_indices, text_data = [], []
        image_indices, image_data = [], []
        
        for idx, ele in enumerate(inputs):
            content_list = ele.get('content_list', [])
            instruction = ele.get('instruction', self.default_instruction)
            
            texts = []
            images = []
            
            for item in content_list:
                if item.get("type") == "text":
                    texts.append(item.get("text", ""))
                elif item.get("type") == "image":
                    images.append(item.get("image", item.get("image_url")))
            
            if images and images[0]:
                image_indices.append(idx)
                image_data.append(images[0])
            else:
                final_text = ""
                if instruction:
                    final_text += f"{instruction}\n"
                if texts:
                    final_text += "\n".join(texts)
                text_indices.append(idx)
                text_data.append(final_text.strip())

        results = [None] * len(inputs)

        with torch.no_grad():
            if text_data:
                text_kwargs = {"prompt_name": prompt_name} if prompt_name else {}
                
                text_embeddings = self.model.encode_text(
                    texts=text_data,
                    task=task_label,
                    max_length=self.max_length,
                    return_multivector=return_multivector,
                    **text_kwargs
                )
                
                for i, original_idx in enumerate(text_indices):
                    emb = text_embeddings[i]
                    if isinstance(emb, np.ndarray):
                        emb = torch.from_numpy(emb)
                    elif not isinstance(emb, torch.Tensor):
                        emb = torch.tensor(emb, dtype=torch.float32)
                    results[original_idx] = emb.to(self.device)

            if image_data:
                image_embeddings = self.model.encode_image(
                    images=image_data,
                    task=task_label,
                    return_multivector=return_multivector
                )
                
                for i, original_idx in enumerate(image_indices):
                    emb = image_embeddings[i]
                    if isinstance(emb, np.ndarray):
                        emb = torch.from_numpy(emb)
                    elif not isinstance(emb, torch.Tensor):
                        emb = torch.tensor(emb, dtype=torch.float32)
                    results[original_idx] = emb.to(self.device)

        try:
            embeddings = torch.stack(results)
        except RuntimeError:
            embeddings = results

        if normalize and not return_multivector:
            if isinstance(embeddings, torch.Tensor):
                embeddings = F.normalize(embeddings, p=2, dim=-1)
            else:
                embeddings = [F.normalize(e, p=2, dim=-1) for e in embeddings]

        return embeddings