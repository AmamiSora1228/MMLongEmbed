from __future__ import annotations

import logging
from typing import List, Dict, Any, Optional

import torch
import torch.nn.functional as F

from torch import nn
from PIL import Image

from .src.model.model import MMEBModel
from .src.arguments import ModelArguments
from .src.model.processor import (
    load_processor,
    QWEN2_VL,
    VLM_IMAGE_TOKENS,
)


logger = logging.getLogger(__name__)


class VLM2VecEmbedder:

    def __init__(
        self,
        model_name: str = "/storage/lcm_lab/sora/lab/embedding/model/Qwen2-VL-7B-Instruct",
        checkpoint_path: str = "/storage/lcm_lab/sora/lab/embedding/model/VLM2Vec-Qwen2VL-7B",
        gpu_id: str = "0",
        default_instruction: str = "",
        video_num_frames: int = 8,
        normalize: bool = True,
        pooling: str = "last",
        torch_dtype=torch.bfloat16,
        **kwargs
    ):

        self.default_instruction = default_instruction

        self.video_num_frames = video_num_frames

        self.max_length = kwargs.pop('max_length', 32768)

        self.normalize = normalize

        model_args = ModelArguments(

            model_name=model_name,

            checkpoint_path=checkpoint_path,

            pooling=pooling,

            normalize=normalize,

            model_backbone="qwen2_vl",

            lora=True,
        )

        logger.info(
            f"Loading VLM2Vec model: {checkpoint_path}"
        )

        self.processor = load_processor(
            model_args
        )
        
        # =====================================================
        # FIX QWEN2VL IMAGE PROCESSOR CONFIG
        # =====================================================

        image_processor = self.processor.image_processor

        if getattr(image_processor, "max_pixels", None) is None:

            image_processor.max_pixels = 1280 * 28 * 28

        if getattr(image_processor, "min_pixels", None) is None:

            image_processor.min_pixels = 4 * 28 * 28

        logger.info(
            f"image_processor.max_pixels = "
            f"{image_processor.max_pixels}"
        )

        logger.info(
            f"image_processor.min_pixels = "
            f"{image_processor.min_pixels}"
        )

        self.model = MMEBModel.load(
            model_args
        )

        if torch.cuda.is_available():

            self.device = (
                f"cuda"
            )

        else:

            self.device = "cpu"

        self.model = self.model.to(
            self.device,
            dtype=torch.bfloat16
        )

        self.model.eval()

        logger.info(
            f"VLM2Vec loaded on device: {self.device}"
        )

    # =====================================================
    # HEAD+TAIL TRUNCATION
    # =====================================================

    def _head_tail_truncate(self, inputs):
        """Apply head+tail truncation if input sequence exceeds max_length."""
        input_ids = inputs["input_ids"]
        seq_len = input_ids.shape[1]

        if seq_len <= self.max_length:
            return inputs

        half = self.max_length // 2
        logger.warning(
            f"Sequence length {seq_len} exceeds max_length "
            f"{self.max_length}. Applying head+tail truncation "
            f"(keeping first {half} + last {half} tokens)."
        )

        # Head + tail truncation for input_ids
        inputs["input_ids"] = torch.cat(
            [input_ids[:, :half], input_ids[:, -half:]],
            dim=1
        )

        # Head + tail truncation for attention_mask
        if "attention_mask" in inputs:
            attention_mask = inputs["attention_mask"]
            inputs["attention_mask"] = torch.cat(
                [attention_mask[:, :half], attention_mask[:, -half:]],
                dim=1
            )

        # Regenerate position_ids if present (continuous from 0)
        if "position_ids" in inputs:
            inputs["position_ids"] = torch.arange(
                inputs["input_ids"].shape[1],
                dtype=torch.long
            ).unsqueeze(0)

        # Check if all image tokens were cut; if so, remove
        # pixel_values and image_grid_thw
        if "pixel_values" in inputs and "image_grid_thw" in inputs:
            try:
                image_token_id = self.processor.tokenizer.convert_tokens_to_ids(
                    "<|image_pad|>"
                )
            except Exception:
                image_token_id = None

            if image_token_id is not None:
                truncated_ids = inputs["input_ids"]
                has_image_tokens = (
                    truncated_ids == image_token_id
                ).any().item()
                if not has_image_tokens:
                    logger.warning(
                        "All image tokens were cut during "
                        "head+tail truncation. Removing "
                        "pixel_values and image_grid_thw."
                    )
                    inputs.pop("pixel_values", None)
                    inputs.pop("image_grid_thw", None)

        return inputs

    # =====================================================
    # VIDEO
    # =====================================================

    def extract_video_frames(
        self,
        video_path,
        num_frames=8
    ):

        cap = cv2.VideoCapture(video_path)

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:

            cap.release()

            raise ValueError(
                f"Cannot read video: {video_path}"
            )

        frame_indices = np.linspace(
            0,
            total_frames - 1,
            num_frames,
            dtype=int
        )

        frames = []

        for idx in frame_indices:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                idx
            )

            success, frame = cap.read()

            if not success:
                continue

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frame = Image.fromarray(frame)

            frames.append(frame)

        cap.release()

        if len(frames) == 0:

            raise ValueError(
                f"No valid frames extracted: {video_path}"
            )

        return frames

    # =====================================================
    # BUILD QUERY TEXT
    # =====================================================

    def build_query_text(
        self,
        text=""
    ):

        prefix = VLM_IMAGE_TOKENS[QWEN2_VL]

        if text:

            return (
                f"{prefix} "
                f"Represent the given image "
                f"with the following question: "
                f"{text}"
            )

        return (
            f"{prefix} "
            f"Represent the given image."
        )

    # =====================================================
    # IMAGE/TEXT EMBEDDING
    # =====================================================

    @torch.inference_mode()
    def get_query_embedding(
        self,
        text="",
        image=None
    ):

        prompt = self.build_query_text(
            text=text
        )

        inputs = self.processor(
            text=prompt,
            images=image,
            return_tensors="pt"
        )

        # Head+tail truncation for long sequences (before moving to device)
        inputs = self._head_tail_truncate(inputs)

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        # =====================================
        # VERY IMPORTANT
        # official code requirement
        # =====================================

        if "pixel_values" in inputs:

            if inputs["pixel_values"].dim() == 4:

                inputs["pixel_values"] = (
                    inputs["pixel_values"]
                    .unsqueeze(0)
                )

        if "image_grid_thw" in inputs:

            if inputs["image_grid_thw"].dim() == 2:

                inputs["image_grid_thw"] = (
                    inputs["image_grid_thw"]
                    .unsqueeze(0)
                )

        outputs = self.model(
            qry=inputs
        )

        emb = outputs["qry_reps"]

        if self.normalize:

            emb = F.normalize(
                emb,
                p=2,
                dim=-1
            )

        return emb[0]

    # =====================================================
    # TEXT EMBEDDING
    # =====================================================

    @torch.inference_mode()
    def get_text_embedding(
        self,
        text
    ):

        inputs = self.processor(
            text=text,
            images=None,
            return_tensors="pt"
        )

        # Head+tail truncation for long sequences (before moving to device)
        inputs = self._head_tail_truncate(inputs)

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        outputs = self.model(
            tgt=inputs
        )

        emb = outputs["tgt_reps"]

        if self.normalize:

            emb = F.normalize(
                emb,
                p=2,
                dim=-1
            )

        return emb[0]

    # =====================================================
    # VIDEO EMBEDDING
    # =====================================================

    @torch.inference_mode()
    def get_video_embedding(
        self,
        text="",
        video_path=None
    ):

        frames = self.extract_video_frames(
            video_path,
            num_frames=self.video_num_frames
        )

        frame_embs = []

        for frame in frames:

            emb = self.get_query_embedding(
                text=text,
                image=frame
            )

            frame_embs.append(emb)

        frame_embs = torch.stack(
            frame_embs,
            dim=0
        )

        video_emb = frame_embs.mean(dim=0)

        video_emb = F.normalize(
            video_emb,
            p=2,
            dim=-1
        )

        return video_emb

    # =====================================================
    # SINGLE SAMPLE
    # =====================================================

    def process_single(
        self,
        ele: Dict[str, Any]
    ):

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

        for item in content_list:

            item_type = item.get("type")

            # -------------------------
            # TEXT
            # -------------------------

            if item_type == "text":

                texts.append(
                    item.get("text", "")
                )

            # -------------------------
            # IMAGE
            # -------------------------

            elif item_type == "image":

                images.append(
                    item.get(
                        "image",
                        item.get("image_url")
                    )
                )

            # -------------------------
            # VIDEO
            # -------------------------

            elif item_type == "video":

                videos.append(
                    item.get(
                        "video",
                        item.get("video_url")
                    )
                )

        joined_text = "\n".join(texts).strip()

        if instruction:

            final_text = (
                f"{instruction}\n{joined_text}"
            )

        else:

            final_text = joined_text

        # =====================================
        # VIDEO
        # =====================================

        if len(videos) > 0:

            emb = self.get_video_embedding(
                text=final_text,
                video_path=videos[0]
            )

        # =====================================
        # IMAGE + TEXT
        # =====================================

        elif len(images) > 0:

            image = images[0]

            if isinstance(image, str):

                image = Image.open(image)

            emb = self.get_query_embedding(
                text=final_text,
                image=image
            )

        # =====================================
        # TEXT ONLY
        # =====================================

        else:

            emb = self.get_text_embedding(
                final_text
            )

        return emb

    # =====================================================
    # PROCESS BATCH
    # =====================================================

    @torch.inference_mode()
    def process(
        self,
        inputs: List[Dict[str, Any]],
        normalize=True,
        **kwargs
    ):

        embeddings = []

        for idx, ele in enumerate(inputs):

            try:

                emb = self.process_single(
                    ele
                )

                embeddings.append(emb)

            except Exception as e:

                logger.exception(
                    f"Failed on sample idx={idx}: {e}"
                )

                raise e

        embeddings = torch.stack(
            embeddings,
            dim=0
        )

        if normalize:

            embeddings = F.normalize(
                embeddings,
                p=2,
                dim=-1
            )

        return embeddings
