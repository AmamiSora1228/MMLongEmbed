from typing import Dict, Type
from .qwen3_vl import Qwen3VLEWorker
from .mllama import LlamaVisionEmbedderWorker
WORKER_REGISTRY: Dict[str, Type] = {
    "qwen3_vl": Qwen3VLEWorker,
    "llama_v": LlamaVisionEmbedderWorker,
    # "qwen2_5_vl": Qwen2Worker,
    # "llava_next": LlavaNextWorker,
    # "phi3_v": Phi3Worker,
}

