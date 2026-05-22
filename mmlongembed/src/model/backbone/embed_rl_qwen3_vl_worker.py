import torch
import torch.nn.functional as F
import logging

from typing import List, Dict, Any

from mmlongembed.src.model.backbone.embedders.embed_rl_qwen3_vl import (
    EmbedRLQwen3VLEmbedder
)

from .base import BaseModelWorker

logger = logging.getLogger(__name__)


class EmbedRLQwen3VLWorker(BaseModelWorker):

    def deploy(self, **kwargs):

        self.model = EmbedRLQwen3VLEmbedder(
            model_name_or_path=self.model_name_or_path,

            torch_dtype=getattr(
                self,
                'torch_dtype',
                torch.bfloat16
            ),

            trust_remote_code=getattr(
                self,
                'trust_remote_code',
                True
            ),

            default_instruction=getattr(
                self,
                'default_instruction',
                ""
            ),

            **getattr(
                self,
                'extra_kwargs',
                {}
            ),

            **kwargs
        )

        self.device = self.model.device

        return self

    def preprocess(self, inputs: List[Dict[str, Any]]):
        """CPU-heavy preprocessing for all samples in batch."""
        preprocessed_list = []
        for ele in inputs:
            content_list = ele.get("content_list", [])
            instruction = ele.get("instruction", self.model.default_instruction)

            texts = []
            images = []
            videos = []
            video_params = ele.get("video_params", None)

            for item in content_list:
                item_type = item.get("type")
                if item_type == "text":
                    texts.append(item.get("text", ""))
                elif item_type == "image":
                    images.append(item.get("image", item.get("image_url")))
                elif item_type == "video":
                    video_value = item.get("video", item.get("video_url"))
                    if isinstance(video_value, list):
                        videos.extend(video_value)
                    else:
                        videos.append(video_value)

            joined_text = "\n".join(texts).strip()
            if instruction:
                final_text = f"{instruction}\n{joined_text}"
            else:
                final_text = joined_text

            image_path = images[0] if len(images) > 0 else None

            messages = self.model.prepare_single_message(
                text=final_text,
                image_path=image_path,
                video_paths=videos if len(videos) > 0 else None,
                video_params=video_params
            )

            from qwen_vl_utils import process_vision_info
            image_inputs, video_inputs, video_kwargs = process_vision_info(
                [messages],
                return_video_kwargs=True,
                image_patch_size=16,
                return_video_metadata=True
            )

            text_input = self.model.processor.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )

            model_inputs = self.model.processor(
                text=[text_input],
                images=image_inputs if image_inputs else None,
                videos=video_inputs if video_inputs else None,
                video_metadata=None,
                do_resize=True,
                padding=True,
                return_tensors="pt",
                **video_kwargs
            )
            preprocessed_list.append(model_inputs)

        return preprocessed_list

    def forward_from_preprocessed(self, preprocessed_list, normalize: bool = True, **kwargs):
        """GPU forward: run model on preprocessed inputs."""
        results = []
        with torch.no_grad():
            for model_inputs in preprocessed_list:
                model_inputs = model_inputs.to(self.model.device)
                outputs = self.model.model.model(**model_inputs, return_dict=True)
                embed = self.model.get_embedding_reps(
                    outputs.last_hidden_state,
                    model_inputs["input_ids"],
                    self.model.emb_token_id
                )
                embed = F.normalize(embed, p=2, dim=-1)
                results.append(embed.squeeze(0))

        embeddings = torch.stack(results, dim=0)
        if normalize:
            embeddings = F.normalize(embeddings, p=2, dim=-1)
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

        with torch.no_grad():

            embeddings = self.model.process(
                inputs,
                normalize=normalize,
                **kwargs
            )

        if isinstance(embeddings, torch.Tensor):

            embeddings = embeddings.cpu().tolist()

        return embeddings