from __future__ import annotations

import os
import math
import base64
import logging
import requests

from io import BytesIO
from typing import Optional, List, Dict, Any, Union

from PIL import Image

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm.autonotebook import tqdm

from transformers import AutoProcessor, AutoConfig
from transformers.models.qwen2_vl import Qwen2VLForConditionalGeneration
from transformers.utils.versions import require_version


# =========================================================
# transformers version check
# =========================================================

require_version(
    "transformers<4.52.0",
    "The remote code has some issues with transformers>=4.52.0, "
    "please downgrade: pip install transformers==4.51.3"
)

logger = logging.getLogger(__name__)


# =========================================================
# Official image preprocess logic
# =========================================================

IMAGE_FACTOR = 28
MIN_PIXELS = 4 * 28 * 28
MAX_PIXELS = 16384 * 28 * 28
MAX_RATIO = 200


def round_by_factor(number: int, factor: int) -> int:
    return round(number / factor) * factor


def ceil_by_factor(number: int, factor: int) -> int:
    return math.ceil(number / factor) * factor


def floor_by_factor(number: int, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize(
    height: int,
    width: int,
    factor: int = IMAGE_FACTOR,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS
) -> tuple[int, int]:

    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))

    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = floor_by_factor(height / beta, factor)
        w_bar = floor_by_factor(width / beta, factor)

    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)

    if max(h_bar, w_bar) / min(h_bar, w_bar) > MAX_RATIO:

        logging.warning(
            f"Absolute aspect ratio must be smaller than "
            f"{MAX_RATIO}, got {max(h_bar, w_bar) / min(h_bar, w_bar)}"
        )

        if h_bar > w_bar:
            h_bar = w_bar * MAX_RATIO
        else:
            w_bar = h_bar * MAX_RATIO

    return int(h_bar), int(w_bar)


def fetch_image(
    image: Union[str, Image.Image],
    size_factor: int = IMAGE_FACTOR,
    max_pixels: int = MAX_PIXELS,
) -> Image.Image:

    image_obj = None

    if isinstance(image, Image.Image):
        image_obj = image

    elif image.startswith("http://") or image.startswith("https://"):
        headers = {'User-Agent': 'My User Agent 1.0'}
        image_obj = Image.open(
            requests.get(image, headers=headers, stream=True).raw
        )

    elif image.startswith("file://"):
        image_obj = Image.open(image[7:])

    elif image.startswith("data:image"):

        if "base64," in image:
            _, base64_data = image.split("base64,", 1)
            data = base64.b64decode(base64_data)
            image_obj = Image.open(BytesIO(data))

    else:
        image_obj = Image.open(image)

    if image_obj is None:
        raise ValueError(
            f"Unrecognized image input, support local path, "
            f"http url, base64 and PIL.Image, got {image}"
        )

    image = image_obj.convert("RGB")

    width, height = image.size

    resized_height, resized_width = smart_resize(
        height,
        width,
        factor=size_factor,
        min_pixels=MIN_PIXELS,
        max_pixels=max_pixels,
    )

    image = image.resize((resized_width, resized_height))

    return image


# =========================================================
# dataloader collate
# =========================================================

def custom_collate_fn(batch):
    return batch


# =========================================================
# Main model
# =========================================================

class RzenEmbedder(nn.Module):

    def __init__(
        self,
        model_name: str = "qihoo360/RzenEmbed",
        model_path: Optional[str] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        min_image_tokens: int = 256,
        max_image_tokens: int = 1280,
        min_video_tokens: int = 160,
        max_video_tokens: int = 180,
        max_length: int = 2000,
        attn_implementation: str = "flash_attention_2",
        processor: Optional[AutoProcessor] = None,
        **kwargs,
    ) -> None:

        super().__init__()

        model_name = model_path or model_name

        config = AutoConfig.from_pretrained(
            model_name,
            trust_remote_code=True
        )

        config._attn_implementation = attn_implementation
        config.padding_side = "right"
        config.use_cache = False

        # Distribute model across available GPUs.
        # device_map="auto" (even with max_memory) can still cram the whole
        # model onto GPU 0, leaving no room for activations at 32K seq len.
        # Instead, build an explicit device map that evenly splits decoder
        # layers across all visible GPUs.
        n_gpus = torch.cuda.device_count()

        if n_gpus > 1:
            num_layers = config.num_hidden_layers

            device_map = {
                "model.embed_tokens": 0,
                "model.rotary_emb": 0,   # RoPE 跟 embed_tokens 绑定
                "visual": n_gpus - 1,
            }

            base = num_layers // n_gpus
            rem  = num_layers % n_gpus

            layer_idx = 0
            for gpu_id in range(n_gpus):
                n_layers = base + (1 if gpu_id in range(rem) else 0)
                if gpu_id == 0 or gpu_id == n_gpus - 1:
                    n_layers = max(1, n_layers - 1) if n_gpus > 2 else n_layers

                for _ in range(n_layers):
                    if layer_idx < num_layers:
                        device_map[f"model.layers.{layer_idx}"] = gpu_id
                        layer_idx += 1

            while layer_idx < num_layers:
                device_map[f"model.layers.{layer_idx}"] = max(0, n_gpus - 2)
                layer_idx += 1

            device_map["model.norm"] = n_gpus - 1
            device_map["lm_head"] = n_gpus - 1

            logger.info(f"Device map: {device_map}")
        else:
            device_map = "auto"


        if n_gpus > 1:
            
            self.base = Qwen2VLForConditionalGeneration.from_pretrained(
                model_name,
                config=config,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                device_map=device_map,      # ← 只传这个
                trust_remote_code=True
            )
        else:
            self.base = Qwen2VLForConditionalGeneration.from_pretrained(
                model_name,
                config=config,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                device_map="auto",
                trust_remote_code=True
            )
        self.base.eval()

        self.normalize = True
        self.device = next(self.base.parameters()).device
        print(self.device)

        logger.info(f"model.device: {str(self.base.device)}")
        if hasattr(self.base, 'hf_device_map'):
            logger.info(f"Model device map: {self.base.hf_device_map}")

        # -------------------------------------------------
        # image processor
        # -------------------------------------------------

        min_pixels = min_image_tokens * 28 * 28
        max_pixels = max_image_tokens * 28 * 28

        self.max_length = max_length
        self.min_image_tokens = min_image_tokens
        self.max_image_tokens = max_image_tokens

        if processor is None:
            processor = AutoProcessor.from_pretrained(
                model_name,
                min_pixels=min_pixels,
                max_pixels=max_pixels
            )

        self.processor = processor
        self.processor.tokenizer.padding_side = 'right'

        # -------------------------------------------------
        # default prompt
        # -------------------------------------------------

        self.defualt_instruction = 'You are a helpful assistant.'
        self.sep = ' '

        # -------------------------------------------------
        # video processor
        # -------------------------------------------------

        min_pixels_video = min_video_tokens * 28 * 28
        max_pixels_video = max_video_tokens * 28 * 28

        self.qwen2vl_video_processor = AutoProcessor.from_pretrained(
            model_name,
            min_pixels=min_pixels_video,
            max_pixels=max_pixels_video
        )

        self.qwen2vl_video_processor.tokenizer.padding_side = 'right'

    # =====================================================
    # forward
    # =====================================================

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        pooling_mask: Optional[torch.LongTensor] = None,
        **kwargs
    ) -> torch.Tensor:

        # Save attention_mask for pooling before it gets modified
        if pooling_mask is None:
            pooling_mask = attention_mask

        if inputs_embeds is None:

            embed_device = next(self.base.model.embed_tokens.parameters()).device
            if input_ids is not None and input_ids.device != embed_device:
                input_ids = input_ids.to(embed_device)
            if attention_mask is not None and attention_mask.device != embed_device:
                attention_mask = attention_mask.to(embed_device)
            if position_ids is not None and position_ids.device != embed_device:
                position_ids = position_ids.to(embed_device)
            
            inputs_embeds = self.base.model.embed_tokens(input_ids)
            has_image = (
                (pixel_values is not None)
                and any([pv is not None for pv in pixel_values])
            )

            # 🔥 找到 forward() 方法中的 has_image 分支，替换为简化版：

            if has_image:
                visual_device = next(self.base.visual.parameters()).device

                if type(pixel_values) is list:
                    pixel_values = torch.cat(
                        [torch.from_numpy(pv) for pv in pixel_values]
                    ).to(visual_device)
                    image_grid_thw = torch.cat(
                        [torch.from_numpy(thw) for thw in image_grid_thw]
                    ).to(visual_device)

                pixel_values = pixel_values.to(visual_device).type(
                    self.base.visual.get_dtype()
                )
                image_grid_thw = image_grid_thw.to(visual_device)

                # 视觉编码（保持 chunked 逻辑）
                num_images = image_grid_thw.shape[0]
                if num_images > 1:
                    patch_counts = (
                        image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]
                    ).tolist()
                    image_embeds_list = []
                    patch_start = 0
                    for i in range(num_images):
                        patch_end = patch_start + patch_counts[i]
                        emb = self.base.visual(
                            pixel_values[patch_start:patch_end],
                            grid_thw=image_grid_thw[i:i + 1],
                        )
                        image_embeds_list.append(emb)
                        patch_start = patch_end
                    image_embeds = torch.cat(image_embeds_list, dim=0)
                else:
                    image_embeds = self.base.visual(
                        pixel_values,
                        grid_thw=image_grid_thw,
                    )

                image_embeds = image_embeds.to(inputs_embeds.device)
                
                # 🔥🔥🔥 安全对齐赋值（关键修复） 🔥🔥🔥
                image_mask = (input_ids == self.base.config.image_token_id)
                n_needed = image_mask.sum().item()
                n_available = image_embeds.shape[0]
                
                if n_needed != n_available:
                    if n_needed < n_available:
                        image_embeds = image_embeds[:n_needed]
                    else:
                        padding = torch.zeros(
                            n_needed - n_available,
                            image_embeds.shape[1],
                            dtype=image_embeds.dtype,
                            device=image_embeds.device
                        )
                        image_embeds = torch.cat([image_embeds, padding], dim=0)
                
                inputs_embeds[image_mask] = image_embeds
                
                # 清理显存
                del pixel_values, image_grid_thw, image_embeds
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


        # With flash_attention_2, passing a 2D attention_mask to the model
        # can trigger eager attention fallback which creates a [1, seq, seq] tensor.
        # Flash attention handles causality internally, so we only pass attention_mask
        # when there is actual padding (not all 1s).
        has_padding = (
            attention_mask is not None
            and attention_mask.sum() < attention_mask.numel()
        )
        model_attention_mask = attention_mask if has_padding else None

        outputs = self.base.model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=model_attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
        )

        left_padding = (
            pooling_mask is not None
            and pooling_mask[:, -1].sum() == pooling_mask.shape[0]
        )

        if left_padding or pooling_mask is None:
            embeddings = outputs.last_hidden_state[:, -1]
        else:
            # =================== 替换开始 ===================
            # 1. 获取目标设备和 batch size
            target_device = outputs.last_hidden_state.device
            batch_size = outputs.last_hidden_state.shape[0]

            # 2. 强制将 pooling_mask 转移到目标设备
            pooling_mask = pooling_mask.to(target_device)

            # 3. 计算 sequence_lengths，并强制指定为 long 类型和目标设备
            sequence_lengths = (pooling_mask.sum(dim=1) - 1).to(
                dtype=torch.long, 
                device=target_device
            )

            # 4. 生成 batch_indices，并强制指定为 long 类型和目标设备
            batch_indices = torch.arange(
                batch_size, 
                dtype=torch.long, 
                device=target_device
            )

            # 5. 安全索引
            embeddings = outputs.last_hidden_state[batch_indices, sequence_lengths]
            # =================== 替换结束 ===================

        if self.normalize:
            embeddings = F.normalize(
                embeddings,
                p=2,
                dim=1
            )

        return embeddings.contiguous()

    # =====================================================
    # image process helper
    # =====================================================

    def _process_images(self, images, max_pixels=MAX_PIXELS):
        if isinstance(images, Image.Image) or isinstance(images, str):
            return [fetch_image(images, size_factor=IMAGE_FACTOR, max_pixels=max_pixels)]

        return [fetch_image(i, size_factor=IMAGE_FACTOR, max_pixels=max_pixels) for i in images]

    # =====================================================
    # embed
    # =====================================================

    def embed(
        self, 
        texts: List[str],
        images: List[Image.Image],
        **kwargs
    ):

        # detect video
        if images is not None and any(isinstance(item, list) for item in images):
            is_video = True
        else:
            is_video = False

        if texts is None and images is None:
            raise ValueError(
                "Either texts or images must be provided"
            )

        batch_size = (
            len(texts)
            if texts is not None
            else len(images)
        )

        input_texts = []
        input_images = []

        instruction = self.defualt_instruction

        for i in range(batch_size):

            text = texts[i] if texts is not None else None
            image = images[i] if images is not None else None

            input_str = ""

            processed_image = None

            if image is not None:

                processed_image = self._process_images(image)

                input_images += processed_image

                input_str += (
                    "<|vision_start|><|image_pad|><|vision_end|>"
                    * len(processed_image)
                )

            if text is not None:
                input_str += text

            msg = (
                f"<|im_start|>system\n"
                f"{instruction}<|im_end|>\n"
                f"<|im_start|>user\n"
                f"{input_str}<|im_end|>\n"
                f"<|im_start|>assistant\n"
                f"<|endoftext|>"
            )

            input_texts.append(msg)

        if len(input_images) == 0:
            input_images = None
        if is_video:
            inputs = self.qwen2vl_video_processor(
                text=input_texts,
                images=input_images,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )

        else:

            inputs = self.processor(
                text=input_texts,
                images=input_images,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )


        with torch.no_grad():
            embeddings = self.forward(**inputs)

        return embeddings

    # =====================================================
    # encode
    # =====================================================

    def encode(
        self,
        sentences: List[str],
        *,
        prompt_name=None,
        **kwargs
    ):

        return self.get_fused_embeddings(
            texts=sentences,
            prompt_name=prompt_name,
            **kwargs
        )

    # =====================================================
    # image embeddings
    # =====================================================

    def get_image_embeddings(
        self,
        images: Union[List[Image.Image], DataLoader],
        **kwargs
    ):

        return self.get_fused_embeddings(
            images=images,
            **kwargs
        )

    # =====================================================
    # text embeddings
    # =====================================================

    def get_text_embeddings(
        self,
        texts: List[str],
        **kwargs
    ):

        return self.get_fused_embeddings(
            texts=texts,
            **kwargs
        )

    # =====================================================
    # unified embeddings
    # =====================================================

    def get_fused_embeddings(
        self,
        texts: List[str] = None,
        images: Union[List[Image.Image], DataLoader] = None,
        **kwargs
    ):

        assert texts or images, (
            "Either 'texts' or 'images' must be provided "
            "- both cannot be None or empty"
        )

        instruction = kwargs.pop('instruction', None)

        if instruction is not None:

            if texts is not None:
                texts = [
                    instruction + text
                    for text in texts
                ]

            else:
                texts = [instruction] * len(images)

        # -------------------------------------------------
        # image loader
        # -------------------------------------------------

        if isinstance(images, DataLoader):

            image_loader = images
            batch_size = image_loader.batch_size

            image_loader.dataset.transform = None

        else:

            batch_size = kwargs.pop('batch_size', 32)

            if images is None:

                image_loader = None

            else:

                image_loader = DataLoader(
                    images,
                    batch_size=batch_size,
                    shuffle=False,
                    collate_fn=custom_collate_fn,
                    num_workers=min(
                        math.floor(os.cpu_count() / 2),
                        8
                    ),
                )

        # -------------------------------------------------
        # batch count
        # -------------------------------------------------

        if texts is None:

            assert image_loader is not None
            n_batch = len(image_loader)

        else:

            n_batch = (
                len(texts) // batch_size
                + int(len(texts) % batch_size > 0)
            )

            image_loader = image_loader or [None] * n_batch

        # -------------------------------------------------
        # embedding loop
        # -------------------------------------------------

        all_embeddings = list()

        none_batch = [None] * batch_size

        show_progress_bar = kwargs.pop(
            'show_progress_bar',
            False
        )

        pbar = tqdm(
            total=n_batch,
            disable=not show_progress_bar,
            mininterval=1,
            miniters=10,
            desc='encode'
        )

        for n, img_batch in zip(
            range(0, n_batch * batch_size, batch_size),
            image_loader
        ):

            text_batch = (
                none_batch[:len(img_batch)]
                if texts is None
                else texts[n: n + batch_size]
            )

            img_batch = (
                none_batch[:len(text_batch)]
                if img_batch is None
                else img_batch
            )

            embeddings = self.embed(
                texts=text_batch,
                images=img_batch,
                **kwargs
            )

            pbar.update(1)

            all_embeddings.append(
                embeddings.cpu()
            )

        pbar.close()

        all_embeddings = torch.cat(
            all_embeddings,
            dim=0
        )

        return all_embeddings


# =========================================================
# example
# =========================================================

if __name__ == '__main__':

    rzen = RzenEmbedder("qihoo360/RzenEmbed")

    queries = [
        "A curious kitten and a gentle puppy share a moment of connection on the grass.",
        "Fresh fridge full of berries yogurt milk and snacks."
    ]

    candidates = [
        "assets/example1.jpg",
        "assets/example2.jpg",
    ]

    query_instruction = (
        "Find me an everyday image that matches the given caption: "
    )

    candidate_instruction = (
        "Represent the given image."
    )

    query_embeds = rzen.get_fused_embeddings(
        instruction=query_instruction,
        texts=queries
    )

    candidate_embeds = rzen.get_fused_embeddings(
        instruction=candidate_instruction,
        images=candidates
    )

    similarity_scores = query_embeds @ candidate_embeds.T

    print(similarity_scores)