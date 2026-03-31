from typing import Dict, Type
from .qwen3_vl import Qwen3VLEWorker
from .vlm2vec import VLM2VecWorker

WORKER_REGISTRY: Dict[str, Type] = {
    "qwen3_vl": Qwen3VLEWorker,
    "vlm2vec": VLM2VecWorker,
    # "qwen2_5_vl": Qwen2Worker,
    # "llava_next": LlavaNextWorker,
    # "phi3_v": Phi3Worker,
}

