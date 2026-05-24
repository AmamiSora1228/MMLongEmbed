import torch
import torch.nn.functional as F
import logging

from typing import Optional, List, Dict, Any
from transformers import (
    AutoProcessor,
    Qwen2_5OmniThinkerForConditionalGeneration
)

from qwen_omni_utils import process_mm_info

logger = logging.getLogger(__name__)

class E5OmniEmbedder:

    def __init__(
        self,
        model_name_or_path: str,
        processor_name_or_path: str = None,
        gpu_id: str = "0",
        default_instruction: str = "",
        max_text_length: int = 32768,
        **kwargs
    ):
        self.gpu_id = str(gpu_id)
        self.default_instruction = default_instruction
        self.max_text_length = max_text_length
        self.max_length = max_text_length

        # =====================================================
        # DEVICE
        # =====================================================
        if torch.cuda.is_available():
            target_device = f"cuda:{self.gpu_id}" if self.gpu_id.isdigit() else "cuda"
        else:
            target_device = "cpu"

        torch_dtype = kwargs.pop("torch_dtype", torch.bfloat16)
        attn_implementation = kwargs.pop("attn_implementation", "flash_attention_2")

        # =====================================================
        # PROCESSOR
        # =====================================================
        self.processor = AutoProcessor.from_pretrained(
            processor_name_or_path,
            trust_remote_code=True
        )
        self.processor.tokenizer.padding_side = "left"

        # =====================================================
        # MODEL (with explicit device_map, aligned with official code)
        # =====================================================
        # Strip any device_map that may have been passed via kwargs
        kwargs.pop("device_map", None) 
        
        self.model = (
            Qwen2_5OmniThinkerForConditionalGeneration
            .from_pretrained(
                model_name_or_path,
                torch_dtype=torch_dtype,
                attn_implementation=attn_implementation,
                trust_remote_code=True,
                device_map="auto",
                **kwargs
            )
        ).eval()

        self.model.padding_side = "left"
        self.device = next(self.model.parameters()).device

        print(f"Model loaded.\nDevice: {self.device}")

    def prepare_message(self, text=None, image_paths=None, video_paths=None, audio_paths=None):
        content = []
        if text: content.append({"type": "text", "text": text})
        if image_paths:
            for p in image_paths: content.append({"type": "image", "image": p})
        if video_paths:
            for p in video_paths: content.append({"type": "video", "video": p})
        if audio_paths:
            for p in audio_paths: content.append({"type": "audio", "audio": p})
        
        return [{"role": "user", "content": content}]

    def encode_single(self, text=None, image_paths=None, video_paths=None, audio_paths=None, strict_official_bug=False):
        message = self.prepare_message(text, image_paths, video_paths, audio_paths)

        template_out = self.processor.apply_chat_template(
            message,
            tokenize=False,
            add_generation_prompt=True
        )

        texts = (template_out[0] if isinstance(template_out, list) else template_out) + "<|endoftext|>"

        audio_inputs, image_inputs, video_inputs = process_mm_info(message, use_audio_in_video=True)

        inputs = self.processor(
            text=texts,
            audio=audio_inputs,
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=self.max_length,
        )

        # Head+tail truncation for sequences that still exceed max_length
        if inputs["input_ids"].shape[1] > self.max_length:
            seq_len = inputs["input_ids"].shape[1]
            half = self.max_length // 2
            tail_start = seq_len - (self.max_length - half)

            head_ids = inputs["input_ids"][:, :half]
            tail_ids = inputs["input_ids"][:, tail_start:]
            inputs["input_ids"] = torch.cat([head_ids, tail_ids], dim=1)

            head_mask = inputs["attention_mask"][:, :half]
            tail_mask = inputs["attention_mask"][:, tail_start:]
            inputs["attention_mask"] = torch.cat([head_mask, tail_mask], dim=1)

            if "position_ids" in inputs:
                inputs["position_ids"] = torch.arange(
                    0, self.max_length, device=inputs["position_ids"].device
                ).unsqueeze(0)

            # If image tokens were cut, remove pixel_values / image_grid_thw
            image_token_id = getattr(self.model.config, "image_token_id", None)
            if image_token_id is not None:
                remaining_ids = inputs["input_ids"]
                if not (remaining_ids == image_token_id).any():
                    inputs.pop("pixel_values", None)
                    inputs.pop("image_grid_thw", None)

            logger.warning(
                "Head+tail truncation applied: seq_len=%d -> max_length=%d",
                seq_len, self.max_length,
            )

        for k in inputs:
            inputs[k] = inputs[k].to(self.device)

        cache_position = torch.arange(0, inputs["input_ids"].shape[1], device=self.device)
        inputs = self.model.prepare_inputs_for_generation(**inputs, use_cache=True, cache_position=cache_position)

        with torch.no_grad():
            model_outputs = self.model(**inputs, return_dict=True, output_hidden_states=True)

        last_hidden_state = model_outputs.hidden_states[-1]
        reps = last_hidden_state[:, -1]
        reps = torch.nn.functional.normalize(reps, p=2, dim=-1)

        return reps.squeeze(0)

    # =========================================================
    # process (fixed: fuse modalities + restore Instruction)
    # =========================================================

    def process(
        self,
        inputs: List[Dict[str, Any]],
        **kwargs
    ):
        results = []
        strict_bug = kwargs.get("strict_official_bug", False)

        with torch.no_grad():
            for ele in inputs:
                content_list = ele.get("content_list", [])

                # 1. Extract instruction
                instruction = ele.get("instruction", self.default_instruction)

                texts = []
                images = []
                videos = []
                audios = []

                # 2. Collect and merge all modalities under current element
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

                # 3. Concatenate text with instruction
                joined_text = "\n".join([t for t in texts if t]).strip()
                if instruction:
                    final_text = f"{instruction}\n{joined_text}" if joined_text else instruction
                else:
                    final_text = joined_text

                # 4. Single call to encode_single, one element -> one joint vector
                emb = self.encode_single(
                    text=final_text if final_text else None,
                    image_paths=images if images else None,
                    video_paths=videos if videos else None,
                    audio_paths=audios if audios else None,
                    strict_official_bug=strict_bug
                )
                results.append(emb)

        # 5. Stack and return
        if len(results) > 0:
            embeddings = torch.stack(results, dim=0)
        else:
            embeddings = torch.tensor([]).to(self.device)

        return embeddings

if __name__ == "__main__":
    embedder = E5OmniEmbedder(
        model_name_or_path='path/to/e5-omni-7B',
        processor_name_or_path="path/to/Qwen2.5-Omni-7B"
    )

    example_query = 'Query: What country does this place belong to?'
    example_text_1 = "空气是指大气层中由不同气体和各类飘浮在其中的固体与液体颗粒（大气颗粒与气溶胶）所组成的气态混合物。地球大气层的空气主要由78.1%的氮气、20.9%氧气、0.9%的氩气和1~4%的水蒸气组成，其成分并不是固定的，随着高度、气压、温度的改变和对流情况不同，局部空气的组成比例也会改变。空气在大气层（特别是对流层）中的流动形成了风和曳流、气旋、龙卷等自然现象，而空气中飘浮的颗粒则形成了云、雾、霾和沙尘暴等短期天气情况。空气在海洋和陆地之间跨区域流动所承载的湿度和热能传导也是水循环和气候变率与变化的关键一环。"
    example_text_2 = "水（化学式：H2O）是一种无机化合物，在常温且无杂质中是无色[1]无味不导电的透明液体，也会通过蒸发产生气态的水蒸气（这种蒸发可以发生在任何温度下，同时取决于与空气接触的表面积和湿度差）。在标准大气压下，水的凝固点是0 °C（32 °F；273 K），沸点是100 °C（212 °F；373 K）。"
    img1_url = 'https://cdn.contexttravel.com/image/upload/w_1500,q_60/v1574869648/blog/Facts%20about%20the%20Eiffel%20Tower/eiffelhero.jpg'
    img2_url = 'https://trumpwhitehouse.archives.gov/wp-content/uploads/2021/01/40508989563_514189250a_o-1500x720.jpg'

    query = [{'role': 'user', 'content': [{'type': 'text', 'text': example_query}]}]
    image_1 = [{'role': 'user', 'content': [{'type': 'image', 'image': img1_url}]}]
    image_2 = [{'role': 'user', 'content': [{'type': 'image', 'image': img2_url}]}]

    # ==================================
    # 1. Normal logic (bug-fixed version)
    # ==================================
    query_emb = embedder.encode_single(text=example_query, strict_official_bug=False)
    text_1_emb = embedder.encode_single(text=image_1, strict_official_bug=False)
    text_2_emb = embedder.encode_single(text=image_2, strict_official_bug=False)

    sim = torch.cosine_similarity(query_emb, text_1_emb, dim=0)
    sim_2 = torch.cosine_similarity(query_emb, text_2_emb, dim=0)
    print(f"Normal logic similarity: {sim.item()}")
    print(f"Normal logic similarity (text 2): {sim_2.item()}")

    # ==================================
    # 2. Official suspected-bug logic (reproduce official potential mistake)
    # ==================================
    query_emb_bug = embedder.encode_single(text=example_query, strict_official_bug=True)
    text_1_emb_bug = embedder.encode_single(text=example_text_1, strict_official_bug=True)
    text_2_emb_bug = embedder.encode_single(text=example_text_2, strict_official_bug=True)

    sim_bug = torch.cosine_similarity(query_emb_bug, text_1_emb_bug, dim=0)
    sim_2_bug = torch.cosine_similarity(query_emb_bug, text_2_emb_bug, dim=0)
    print(f"Official bug-logic similarity: {sim_bug.item()}")
    print(f"Official bug-logic similarity (text 2): {sim_2_bug.item()}")


    # Official expected values: Text similarities: 0.3359375 0.2490234375