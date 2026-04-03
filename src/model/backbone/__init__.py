from typing import Dict, Type
from .qwen3_vl import Qwen3VLEWorker
from .jinaai import JinaAIEmbedder
WORKER_REGISTRY: Dict[str, Type] = {
    "qwen3_vl": Qwen3VLEWorker,
    "jinaai": JinaAIEmbedder,
    # "qwen2_5_vl": Qwen2Worker,
    # "llava_next": LlavaNextWorker,
    # "phi3_v": Phi3Worker,
}

