# from typing import Dict, Type
# from .qwen3_vl import Qwen3VLEWorker
# WORKER_REGISTRY: Dict[str, Type] = {
#     "qwen3_vl": Qwen3VLEWorker,
# }

import importlib
from typing import Dict, Type

class _LazyWorkerRegistry:
    def __init__(self, registry: Dict[str, tuple]):
        self._registry = registry

    def __getitem__(self, key: str) -> Type:
        if key not in self._registry:
            raise KeyError(f"Unknown model backbone: {key}")
        module_name, class_name = self._registry[key]
        module = importlib.import_module(module_name, package=__package__)
        return getattr(module, class_name)

    def __contains__(self, key: str) -> bool:
        return key in self._registry

    def keys(self):
        return self._registry.keys()

    def __iter__(self):
        return iter(self._registry.keys())

    def __len__(self):
        return len(self._registry)

    def get(self, key: str, default=None):
        if key in self._registry:
            return self[key]
        return default

WORKER_REGISTRY = _LazyWorkerRegistry({
    "gme_qwen2_vl_instruct": (".gme_qwen2_vl_instruct", "GmeEWorker"),
    "rzen": (".rzen_worker", "RzenEWorker"),
    "embed_rl_qwen3_vl": (".embed_rl_qwen3_vl_worker", "EmbedRLQwen3VLWorker"),
    "e5_omni": (".e5_omni_worker", "E5OmniWorker"),
    "mm_embed": (".mm_embed_worker", "MMEmbedWorker"),
    "ume_r1": (".ume_r1_worker", "UmeR1Worker"),
    "qwen3_vl": (".qwen3_vl", "Qwen3VLEWorker"),
    "vlm2vec_v2": (".VLM2Vec_V2", "VLM2VecWorker"),
    "jina_embeddings_v4": (".jina_embeddings_v4", "JinaEWorker"),
    "doubao": (".doubao_worker", "DoubaoAPIWorker"),
})
