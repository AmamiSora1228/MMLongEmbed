from typing import Dict, Type
from qwen3 import Qwen3VLEWorker

WORKER_REGISTRY: Dict[str, Type] = {
    "qwen3": Qwen3VLEWorker,
    # "qwen2_vl": Qwen2Worker,
    # "qwen2_5_vl": Qwen2Worker,
    # "llava_next": LlavaNextWorker,
    # "phi3_v": Phi3Worker,
}

