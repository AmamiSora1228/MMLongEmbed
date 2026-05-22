import torch
import logging

from typing import List, Dict, Any

from mmlongembed.src.model.backbone.embedders.rzen_embedder import (
    RzenEmbedder,
    fetch_image,
)

from .base import BaseModelWorker


logger = logging.getLogger(__name__)


class RzenEWorker(BaseModelWorker):

    def deploy(self, **kwargs):

        deploy_args = {
            "model_name": getattr(
                self,
                'model_name_or_path',
                "qihoo360/RzenEmbed"
            ),

            "device": (
                f"cuda:{getattr(self, 'gpu_id', '0')}"
                if torch.cuda.is_available()
                else "cpu"
            ),

            "attn_implementation": getattr(
                self,
                'attn_implementation',
                "flash_attention_2"
            ),

            "max_length": getattr(
                self,
                'max_length',
                8192
            ),

            "min_image_tokens": getattr(
                self,
                'min_image_tokens',
                256
            ),

            "max_image_tokens": getattr(
                self,
                'max_image_tokens',
                1280
            ),

            "min_video_tokens": getattr(
                self,
                'min_video_tokens',
                160
            ),

            "max_video_tokens": getattr(
                self,
                'max_video_tokens',
                180
            ),
        }

        deploy_args.update(
            getattr(self, 'extra_kwargs', {})
        )

        deploy_args.update(kwargs)

        self.model = RzenEmbedder(**deploy_args)

        self.device = self.model.device

        return self

    # =====================================================
    # convert List[Dict] -> texts/images
    # =====================================================

    def _parse_inputs(
        self,
        inputs: List[Dict[str, Any]]
    ):

        texts = []
        images = []

        for ele in inputs:

            content_list = ele.get("content_list", [])

            instruction = ele.get("instruction", "")

            text_parts = []
            image_parts = []

            for item in content_list:

                item_type = item.get("type")

                if item_type == "text":

                    text_parts.append(
                        item.get("text", "")
                    )

                elif item_type == "image":

                    image_value = item.get(
                        "image",
                        item.get("image_url")
                    )

                    if image_value is not None:

                        # support video(list)
                        if isinstance(image_value, list):

                            image_parts.append([
                                fetch_image(x)
                                for x in image_value
                            ])

                        else:

                            image_parts.append(
                                fetch_image(image_value)
                            )

            text = "\n".join(text_parts).strip()

            if instruction:
                text = instruction + text

            texts.append(text if text else None)

            if len(image_parts) == 0:
                images.append(None)

            elif len(image_parts) == 1:
                images.append(image_parts[0])

            else:
                images.append(image_parts)

        return texts, images

    # =====================================================
    # embeddings
    # =====================================================

    def preprocess(self, inputs: List[Dict[str, Any]]):
        """CPU-heavy: parse inputs into texts and images."""
        texts, images = self._parse_inputs(inputs)
        has_text = any(t is not None for t in texts)
        has_image = any(i is not None for i in images)
        texts = texts if has_text else None
        images = images if has_image else None
        return (texts, images)

    def forward_from_preprocessed(self, preprocessed, normalize: bool = True, **kwargs):
        """GPU forward from preprocessed (texts, images)."""
        texts, images = preprocessed
        with torch.no_grad():
            embeddings = self.model.get_fused_embeddings(
                texts=texts,
                images=images,
                **kwargs
            )
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().tolist()
        return embeddings

    def get_embeddings(
        self,
        inputs: List[Dict[str, Any]],
        normalize: bool = True,
        **kwargs
    ):

        if self.model is None:
            raise RuntimeError(
                "Model not deployed. Call .deploy() first."
            )

        texts, images = self._parse_inputs(inputs)

        # avoid all None
        has_text = any(t is not None for t in texts)
        has_image = any(i is not None for i in images)

        texts = texts if has_text else None
        images = images if has_image else None

        with torch.no_grad():

            embeddings = self.model.get_fused_embeddings(
                texts=texts,
                images=images,
                **kwargs
            )

        if isinstance(embeddings, torch.Tensor):

            embeddings = embeddings.cpu().tolist()

        return embeddings