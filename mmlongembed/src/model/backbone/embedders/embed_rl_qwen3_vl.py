import os
import torch
import torch.nn.functional as F
import logging

from typing import Optional, List, Dict, Any

from transformers import (
    Qwen3VLForConditionalGeneration,
    AutoProcessor
)

from qwen_vl_utils import process_vision_info

logger = logging.getLogger(__name__)


# =========================================================
# VIDEO CONFIG
# =========================================================

VIDEO_MIN_PIXELS = 128 * 32 * 32
VIDEO_MAX_PIXELS = 300 * 32 * 32
VIDEO_TOTAL_PIXELS = 300 * 32 * 32 * 8

FPS = 2.0
FPS_MAX_FRAMES = 8


class EmbedRLQwen3VLEmbedder:

    def __init__(
        self,
        model_name_or_path: str,
        gpu_id: str = "0",
        default_instruction: str = "",
        max_text_length: int = 512,
        **kwargs
    ):

        self.gpu_id = str(gpu_id)
        self.default_instruction = default_instruction
        self.max_text_length = max_text_length
        self.max_length = kwargs.pop('max_length', 32768)

        if torch.cuda.is_available():

            target_device = (
                f"cuda:{self.gpu_id}"
                if self.gpu_id.isdigit()
                else "cuda"
            )

        else:
            target_device = "cpu"

        torch_dtype = kwargs.pop(
            "torch_dtype",
            torch.bfloat16
        )

        trust_remote_code = kwargs.pop(
            "trust_remote_code",
            True
        )

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
            low_cpu_mem_usage=True,
            device_map="auto",
            **kwargs
        ).eval()

        self.processor = AutoProcessor.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            fix_mistral_regex=True
        )

        # =====================================================
        # emb token
        # =====================================================

        self.emb_token = "<emb>"

        if self.emb_token not in self.processor.tokenizer.get_vocab():

            self.processor.tokenizer.add_tokens(
                [self.emb_token]
            )

            # VERY IMPORTANT
            self.model.resize_token_embeddings(
                len(self.processor.tokenizer)
            )

        self.emb_token_id = (
            self.processor.tokenizer.convert_tokens_to_ids(
                self.emb_token
            )
        )

        self.device = next(
            self.model.parameters()
        ).device

        print(
            f"Model loaded.\n"
            f"Device: {self.device}\n"
            f"Embedding token id: {self.emb_token_id}"
        )

    # =========================================================
    # embedding reps
    # =========================================================

    def get_embedding_reps(
        self,
        last_hidden_state,
        input_ids,
        embedding_token_id
    ):

        if embedding_token_id is None:
            return last_hidden_state[:, -1, :]

        embedding_idx = (
            input_ids == embedding_token_id
        )

        batch_size = last_hidden_state.shape[0]

        embedding_pos = []

        for i in range(batch_size):

            positions = torch.where(
                embedding_idx[i]
            )[0]

            if len(positions) > 0:
                embedding_pos.append(
                    positions[-1]
                )
            else:
                embedding_pos.append(
                    input_ids.shape[1] - 1
                )

        embedding_pos = torch.tensor(
            embedding_pos,
            device=last_hidden_state.device
        )

        reps = last_hidden_state[
            torch.arange(
                batch_size,
                device=last_hidden_state.device
            ),
            embedding_pos
        ]

        return reps

    # =========================================================
    # prepare messages
    # =========================================================

    def prepare_single_message(
        self,
        text: Optional[str],
        image_path: Optional[str] = None,
        video_paths: Optional[List[str]] = None,
        video_params: Optional[Dict] = None,
    ):

        text = (
            text.strip()[:self.max_text_length]
            if text else ""
        )

        user_content = []

        # =====================================================
        # IMAGE
        # =====================================================

        if image_path and os.path.exists(image_path):

            user_content.append({
                "type": "image",
                "image": image_path,
                "min_pixels": 128 * 32 * 32,
                "max_pixels": 768 * 32 * 32
            })

        # =====================================================
        # VIDEO
        # =====================================================

        if video_paths and len(video_paths) > 0:

            video_params = video_params or {}

            default_params = {
                "total_pixels": VIDEO_TOTAL_PIXELS,
                "min_pixels": VIDEO_MIN_PIXELS,
                "max_pixels": VIDEO_MAX_PIXELS,
                "max_frames": FPS_MAX_FRAMES,
                "sample_fps": FPS,
            }

            default_params.update(video_params)

            user_content.append({
                "type": "video",
                "video": video_paths,
                "total_pixels": default_params["total_pixels"],
                "min_pixels": default_params["min_pixels"],
                "max_pixels": default_params["max_pixels"],
                "max_frames": default_params["max_frames"],
                "sample_fps": default_params["sample_fps"],
            })

        # =====================================================
        # TEXT
        # =====================================================

        if text:

            user_content.append({
                "type": "text",
                "text": text
            })

        # official prompt

        user_content.append({
            "type": "text",
            "text": "Summarize the above content in one word:"
        })

        messages = [
            {
                "role": "user",
                "content": user_content,
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "<emb>"
                    }
                ],
            }
        ]

        return messages

    # =========================================================
    # encode single
    # =========================================================

    def encode_single(
        self,
        text: Optional[str],
        image_path: Optional[str] = None,
        video_paths: Optional[List[str]] = None,
        video_params: Optional[Dict] = None,
    ):

        messages = self.prepare_single_message(
            text=text,
            image_path=image_path,
            video_paths=video_paths,
            video_params=video_params
        )

        image_inputs, video_inputs, video_kwargs = process_vision_info(
            [messages],
            return_video_kwargs=True,
            image_patch_size=16,
            return_video_metadata=True
        )

        text_input = (
            self.processor.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
        )

        model_inputs = self.processor(
            text=[text_input],
            images=image_inputs if image_inputs else None,
            videos=video_inputs if video_inputs else None,
            video_metadata=None,
            do_resize=True,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            **video_kwargs
        )

        # -------------------------------------------------
        # head + tail truncation for long sequences
        # -------------------------------------------------

        seq_len = model_inputs["input_ids"].shape[1]

        if seq_len > self.max_length:

            half = self.max_length // 2
            tail = self.max_length - half  # handles odd max_length

            # input_ids: keep first half + last half
            model_inputs["input_ids"] = torch.cat(
                [
                    model_inputs["input_ids"][:, :half],
                    model_inputs["input_ids"][:, -tail:],
                ],
                dim=1,
            )

            # attention_mask: same slicing
            model_inputs["attention_mask"] = torch.cat(
                [
                    model_inputs["attention_mask"][:, :half],
                    model_inputs["attention_mask"][:, -tail:],
                ],
                dim=1,
            )

            # position_ids: regenerate as continuous
            if "position_ids" in model_inputs:
                model_inputs["position_ids"] = torch.arange(
                    self.max_length,
                    dtype=model_inputs["position_ids"].dtype,
                ).unsqueeze(0)

            # if all image tokens were cut, remove pixel_values / image_grid_thw
            image_token_id = getattr(
                self.model.config, "image_token_id", None
            )

            if image_token_id is not None:

                has_image_tokens = (
                    model_inputs["input_ids"] == image_token_id
                ).any()

                if not has_image_tokens:

                    model_inputs.pop("pixel_values", None)
                    model_inputs.pop("image_grid_thw", None)

            logger.warning(
                f"Head+tail truncation: {seq_len} -> {self.max_length} tokens"
            )

        model_inputs = model_inputs.to(self.device)

        with torch.no_grad():

            outputs = self.model.model(
                **model_inputs,
                return_dict=True
            )

        embed = self.get_embedding_reps(
            outputs.last_hidden_state,
            model_inputs["input_ids"],
            self.emb_token_id
        )

        embed = F.normalize(
            embed,
            p=2,
            dim=-1
        )

        return embed.squeeze(0)

    # =========================================================
    # process
    # =========================================================

    def process(
        self,
        inputs: List[Dict[str, Any]],
        normalize: bool = True,
        **kwargs
    ):

        results = []

        with torch.no_grad():

            for ele in inputs:

                content_list = ele.get(
                    "content_list",
                    []
                )

                instruction = ele.get(
                    "instruction",
                    self.default_instruction
                )

                texts = []
                images = []
                videos = []

                video_params = ele.get(
                    "video_params",
                    None
                )

                for item in content_list:

                    item_type = item.get("type")

                    # TEXT
                    if item_type == "text":

                        texts.append(
                            item.get("text", "")
                        )

                    # IMAGE
                    elif item_type == "image":

                        images.append(
                            item.get(
                                "image",
                                item.get("image_url")
                            )
                        )

                    # VIDEO
                    elif item_type == "video":

                        video_value = item.get(
                            "video",
                            item.get("video_url")
                        )

                        if isinstance(video_value, list):
                            videos.extend(video_value)
                        else:
                            videos.append(video_value)

                joined_text = "\n".join(
                    texts
                ).strip()

                if instruction:

                    final_text = (
                        f"{instruction}\n{joined_text}"
                    )

                else:
                    final_text = joined_text

                image_path = (
                    images[0]
                    if len(images) > 0
                    else None
                )

                emb = self.encode_single(
                    text=final_text,
                    image_path=image_path,
                    video_paths=videos if len(videos) > 0 else None,
                    video_params=video_params
                )

                results.append(emb)

        embeddings = torch.stack(
            results,
            dim=0
        )

        if normalize:

            embeddings = F.normalize(
                embeddings,
                p=2,
                dim=-1
            )

        return embeddings