import logging
import torch

from typing import List, Dict, Any

from .base import BaseModelWorker

from mmlongembed.src.model.backbone.embedders.ume_r1_embedder import (
    UmeR1Embedder
)

logger = logging.getLogger(__name__)


class UmeR1Worker(BaseModelWorker):

    def deploy(self, **kwargs):

        self.model = UmeR1Embedder(

            model_name_or_path=self.model_name_or_path,

            torch_dtype=getattr(
                self,
                "torch_dtype",
                torch.bfloat16
            ),

            device_map=getattr(
                self,
                "device_map",
                "auto"
            ),

            default_instruction=getattr(
                self,
                "default_instruction",
                ""
            ),

            video_num_frames=getattr(
                self,
                "video_num_frames",
                8
            ),

            max_new_tokens=getattr(
                self,
                "max_new_tokens",
                64
            ),

            **getattr(
                self,
                "extra_kwargs",
                {}
            ),

            **kwargs
        )

        self.device = self.model.device

        logger.info(
            f"UME-R1 worker deployed on: {self.device}"
        )

        return self

    @torch.inference_mode()
    def get_embeddings(
        self,
        inputs: List[Dict[str, Any]],
        normalize: bool = True,
        **kwargs
    ):

        if self.model is None:

            raise RuntimeError(
                "Model not deployed."
            )

        embeddings = self.model.process(
            inputs,
            normalize=normalize,
            **kwargs
        )

        if isinstance(
            embeddings,
            torch.Tensor
        ):

            embeddings = (
                embeddings
                .float()
                .cpu()
                .tolist()
            )

        return embeddings