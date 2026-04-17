from typing import Dict, Type
from .qwen3_vl import Qwen3VLEWorker
WORKER_REGISTRY: Dict[str, Type] = {
    "qwen3_vl": Qwen3VLEWorker,
}

