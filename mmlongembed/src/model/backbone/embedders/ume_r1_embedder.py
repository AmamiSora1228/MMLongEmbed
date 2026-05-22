import logging
from typing import List, Dict, Any

import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F

from transformers import (
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
)

from qwen_vl_utils import process_vision_info


logger = logging.getLogger(__name__)


class UmeR1Embedder:

    def __init__(
        self,
        model_name_or_path: str = "zhibinlan/UME-R1-7B",
        gpu_id: str = "0",
        default_instruction: str = "",
        video_num_frames: int = 8,
        max_new_tokens: int = 256,
        torch_dtype=torch.bfloat16,
        attn_implementation: str = "flash_attention_2",
        device_map="auto",
        **kwargs
    ):

        self.default_instruction = default_instruction
        self.video_num_frames = video_num_frames
        self.max_new_tokens = max_new_tokens
        self.max_length = kwargs.pop('max_length', 32768)

        logger.info(f"Loading UME-R1 model: {model_name_or_path}")

        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
            device_map="auto",
            **kwargs
        )

        self.processor = AutoProcessor.from_pretrained(
            model_name_or_path
        )

        self.device = next(self.model.parameters()).device

        self.model.eval()

        self.gen_emb_id = (
            self.processor.tokenizer.convert_tokens_to_ids(
                "<gen_emb>"
            )
        )

        logger.info(f"<gen_emb> token id: {self.gen_emb_id}")

        self.embedding_prompt = """
Represent the given input with the following query.

First think about the semantic meaning of the multimodal input.

Then summarize the input briefly.

Finally output <gen_emb> to represent the entire input.
""".strip()

        logger.info(
            f"UME-R1 loaded successfully on device: {self.device}"
        )

    # =====================================================
    # VIDEO FRAME EXTRACTION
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
                f"No valid frames extracted from {video_path}"
            )

        return frames

    # =====================================================
    # BUILD MESSAGES
    # =====================================================

    def build_message(
        self,
        text="",
        images=None,
        video_frames=None
    ):

        content = []

        # -------------------------
        # IMAGE
        # -------------------------

        if images is not None:

            for image in images:

                content.append({
                    "type": "image",
                    "image": image
                })

        # -------------------------
        # VIDEO
        # -------------------------

        if video_frames is not None:

            for frame in video_frames:

                content.append({
                    "type": "image",
                    "image": frame
                })

        # -------------------------
        # TEXT
        # -------------------------

        if text:

            final_text = (
                "Represent the given input "
                "with the following query:\n"
                f"{text}\n"
                "<disc_emb>\n"
                f"{self.embedding_prompt}"
            )

        else:

            final_text = (
                "Represent the given multimodal input.\n"
                "<disc_emb>\n"
                f"{self.embedding_prompt}"
            )

        content.append({
            "type": "text",
            "text": final_text
        })

        return [
            {
                "role": "user",
                "content": content
            }
        ]

    # =====================================================
    # FIND GEN_EMB POSITION
    # =====================================================

    def find_gen_emb_position(
        self,
        token_ids
    ):

        for idx in range(
            len(token_ids) - 1,
            -1,
            -1
        ):

            if token_ids[idx] == self.gen_emb_id:
                return idx

        return -1

    # =====================================================
    # GENERATE
    # =====================================================

    @torch.inference_mode()
    def generate_response(
        self,
        model_inputs
    ):

        outputs = self.model.generate(
            **model_inputs,

            max_new_tokens=self.max_new_tokens,

            min_new_tokens=32,

            do_sample=False,

            temperature=None,

            top_p=None,

            use_cache=True,

            output_hidden_states=False,

            return_dict_in_generate=True,

            eos_token_id=self.gen_emb_id,
        )

        return outputs

    # =====================================================
    # FORWARD FOR STABLE EMBEDDING EXTRACTION
    # =====================================================

    @torch.inference_mode()
    def forward_full_sequence(
        self,
        sequences
    ):

        outputs = self.model(
            input_ids=sequences,
            output_hidden_states=True,
            return_dict=True
        )

        return outputs

    # =====================================================
    # EXTRACT EMBEDDING
    # =====================================================

    def extract_embedding(
        self,
        generated_outputs,
        model_inputs
    ):

        full_sequences = generated_outputs.sequences

        # ==========================================
        # SECOND FORWARD
        # more stable than generate.hidden_states
        # ==========================================

        forward_outputs = self.forward_full_sequence(
            full_sequences
        )

        hidden_states = (
            forward_outputs.hidden_states[-1]
        )

        embeddings = []

        generated_ids_trimmed = [

            out_ids[len(in_ids):]

            for in_ids, out_ids in zip(
                model_inputs.input_ids,
                full_sequences
            )
        ]

        decoded_texts = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False
        )

        for batch_idx, sequence_ids in enumerate(
            full_sequences
        ):

            decoded = decoded_texts[batch_idx]

            logger.debug(
                f"Decoded output:\n{decoded}"
            )

            # =====================================
            # find <gen_emb>
            # =====================================

            positions = (
                sequence_ids == self.gen_emb_id
            ).nonzero(as_tuple=False)

            # =====================================
            # fallback
            # =====================================

            if len(positions) == 0:

                logger.warning(
                    "<gen_emb> not found. "
                    "Using last token embedding."
                )

                pos = len(sequence_ids) - 1

            else:

                pos = positions[-1].item()

            emb = hidden_states[
                batch_idx,
                pos,
                :
            ]

            emb = F.normalize(
                emb,
                p=2,
                dim=-1
            )

            embeddings.append(emb)

        embeddings = torch.stack(
            embeddings,
            dim=0
        )

        return embeddings

    # =====================================================
    # PROCESS SINGLE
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

        # =====================================
        # PARSE INPUT
        # =====================================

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

        # =====================================
        # TEXT
        # =====================================

        joined_text = "\n".join(texts).strip()

        if instruction:

            final_text = (
                f"{instruction}\n{joined_text}"
            )

        else:

            final_text = joined_text

        # =====================================
        # VIDEO FRAMES
        # =====================================

        video_frames = None

        if len(videos) > 0:

            video_frames = self.extract_video_frames(
                videos[0],
                num_frames=self.video_num_frames
            )

        # =====================================
        # BUILD MESSAGE
        # =====================================

        messages = self.build_message(
            text=final_text,
            images=images,
            video_frames=video_frames
        )

        # =====================================
        # CHAT TEMPLATE
        # =====================================

        text_input = (
            self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        )

        # =====================================
        # PROCESS VISION
        # =====================================

        image_inputs, video_inputs = (
            process_vision_info(messages)
        )

        # =====================================
        # TOKENIZE
        # =====================================

        model_inputs = self.processor(
            text=[text_input],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        # =====================================
        # HEAD+TAIL TRUNCATION
        # =====================================

        if model_inputs.input_ids.shape[1] > self.max_length:

            half = self.max_length // 2

            logger.warning(
                f"Input length {model_inputs.input_ids.shape[1]} "
                f"exceeds max_length {self.max_length}. "
                f"Applying head+tail truncation "
                f"(keep first {half} + last {half} tokens)."
            )

            model_inputs["input_ids"] = torch.cat(
                [
                    model_inputs.input_ids[:, :half],
                    model_inputs.input_ids[:, -half:],
                ],
                dim=1,
            )

            model_inputs["attention_mask"] = torch.cat(
                [
                    model_inputs.attention_mask[:, :half],
                    model_inputs.attention_mask[:, -half:],
                ],
                dim=1,
            )

            if "position_ids" in model_inputs:

                seq_len = model_inputs.input_ids.shape[1]

                model_inputs["position_ids"] = (
                    torch.arange(seq_len, dtype=torch.long)
                    .unsqueeze(0)
                )

            # =====================================
            # CHECK IF IMAGE TOKENS WERE CUT
            # =====================================

            if "pixel_values" in model_inputs:

                image_token_id = (
                    self.processor.tokenizer.convert_tokens_to_ids(
                        "<|image_pad|>"
                    )
                )

                kept_ids = model_inputs.input_ids

                has_image_tokens = (
                    kept_ids == image_token_id
                ).any()

                if not has_image_tokens:

                    logger.warning(
                        "All image tokens were removed by "
                        "truncation. Dropping pixel_values "
                        "and image_grid_thw."
                    )

                    del model_inputs["pixel_values"]

                    if "image_grid_thw" in model_inputs:

                        del model_inputs["image_grid_thw"]

        model_inputs = model_inputs.to(
            self.device
        )

        # =====================================
        # GENERATE
        # =====================================

        generated_outputs = self.generate_response(
            model_inputs
        )

        # =====================================
        # EXTRACT EMBEDDING
        # =====================================

        embedding = self.extract_embedding(
            generated_outputs,
            model_inputs
        )[0]

        return embedding

    # =====================================================
    # PROCESS BATCH
    # =====================================================

    @torch.inference_mode()
    def process(
        self,
        inputs: List[Dict[str, Any]],
        normalize: bool = True,
        **kwargs
    ):

        all_embeddings = []

        for idx, ele in enumerate(inputs):

            try:

                emb = self.process_single(ele)

                all_embeddings.append(emb)

            except Exception as e:

                logger.exception(
                    f"Failed on sample idx={idx}: {e}"
                )

                raise e

        embeddings = torch.stack(
            all_embeddings,
            dim=0
        )

        if normalize:

            embeddings = F.normalize(
                embeddings,
                p=2,
                dim=-1
            )

        return embeddings