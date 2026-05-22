import torch
import logging

from typing import List, Dict, Any

from mmlongembed.src.model.backbone.embedders.e5_omni_embedder import (
    E5OmniEmbedder
)

from .base import BaseModelWorker

logger = logging.getLogger(__name__)


class E5OmniWorker(BaseModelWorker):

    def deploy(self, **kwargs):

        self.model = E5OmniEmbedder(
            model_name_or_path=self.model_name_or_path,

            torch_dtype=getattr(
                self,
                'torch_dtype',
                torch.bfloat16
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
        """CPU-heavy preprocessing: parse inputs, prepare messages, tokenize."""
        preprocessed_list = []
        for ele in inputs:
            content_list = ele.get("content_list", [])
            instruction = ele.get("instruction", self.model.default_instruction)

            texts = []
            images = []
            videos = []
            audios = []

            for item in content_list:
                item_type = item.get("type")
                if item_type == "text":
                    texts.append(item.get("text", ""))
                elif item_type == "image":
                    val = item.get("image", item.get("image_url"))
                    if isinstance(val, list): images.extend(val)
                    elif val: images.append(val)
                elif item_type == "video":
                    val = item.get("video", item.get("video_url"))
                    if isinstance(val, list): videos.extend(val)
                    elif val: videos.append(val)
                elif item_type == "audio":
                    val = item.get("audio", item.get("audio_url"))
                    if isinstance(val, list): audios.extend(val)
                    elif val: audios.append(val)

            joined_text = "\n".join([t for t in texts if t]).strip()
            if instruction:
                final_text = f"{instruction}\n{joined_text}" if joined_text else instruction
            else:
                final_text = joined_text

            message = self.model.prepare_message(
                text=final_text if final_text else None,
                image_paths=images if images else None,
                video_paths=videos if videos else None,
                audio_paths=audios if audios else None,
            )

            template_out = self.model.processor.apply_chat_template(
                message, tokenize=False, add_generation_prompt=True
            )
            text_str = (template_out[0] if isinstance(template_out, list) else template_out) + ""

            from qwen_omni_utils import process_mm_info
            audio_inputs, image_inputs, video_inputs = process_mm_info(
                message, use_audio_in_video=True
            )

            model_inputs = self.model.processor(
                text=text_str,
                audio=audio_inputs,
                images=image_inputs,
                videos=video_inputs,
                return_tensors="pt",
                padding="longest",
            )
            preprocessed_list.append(model_inputs)

        return preprocessed_list

    def forward_from_preprocessed(self, preprocessed_list, **kwargs):
        """GPU forward on preprocessed inputs."""
        results = []
        with torch.no_grad():
            for model_inputs in preprocessed_list:
                for k in model_inputs:
                    model_inputs[k] = model_inputs[k].to(self.model.device)

                import torch as _torch
                cache_position = _torch.arange(0, model_inputs["input_ids"].shape[1], device=self.model.device)
                model_inputs = self.model.model.prepare_inputs_for_generation(
                    **model_inputs, use_cache=True, cache_position=cache_position
                )

                model_outputs = self.model.model(**model_inputs, return_dict=True, output_hidden_states=True)
                last_hidden_state = model_outputs.hidden_states[-1]
                reps = last_hidden_state[:, -1]
                reps = _torch.nn.functional.normalize(reps, p=2, dim=-1)
                results.append(reps.squeeze(0))

        if len(results) > 0:
            embeddings = torch.stack(results, dim=0)
        else:
            embeddings = torch.tensor([]).to(self.model.device)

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
                "Model not deployed."
            )

        with torch.no_grad():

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
                embeddings.cpu().tolist()
            )

        return embeddings