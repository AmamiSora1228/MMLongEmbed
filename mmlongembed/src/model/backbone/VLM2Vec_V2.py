# import logging
# from typing import List, Dict, Any

# import torch

# from mmlongembed.src.model.backbone.embedders.vlm2vec_embedder import (
#     VLM2VecEmbedder
# )

# from .base import BaseModelWorker


# logger = logging.getLogger(__name__)


# class VLM2VecWorker(BaseModelWorker):

#     # =====================================================
#     # DEPLOY
#     # =====================================================

#     def deploy(self, **kwargs):

#         deploy_args = {

#             # -------------------------------------------------
#             # qwen2vl base model
#             # -------------------------------------------------

#             "model_name": getattr(
#                 self,
#                 "model_name_or_path",
#                 "Qwen2-VL-7B-Instruct"
#             ),

#             # -------------------------------------------------
#             # vlm2vec checkpoint
#             # -------------------------------------------------

#             "checkpoint_path": getattr(
#                 self,
#                 "checkpoint_path",
#                 "VLM2Vec-V2.0"
#             ),

#             # -------------------------------------------------
#             # gpu
#             # -------------------------------------------------

#             "gpu_id": getattr(
#                 self,
#                 "gpu_id",
#                 "0"
#             ),

#             # -------------------------------------------------
#             # pooling
#             # -------------------------------------------------

#             "pooling": getattr(
#                 self,
#                 "pooling",
#                 "last"
#             ),

#             # -------------------------------------------------
#             # normalize
#             # -------------------------------------------------

#             "normalize": getattr(
#                 self,
#                 "normalize",
#                 True
#             ),

#             # -------------------------------------------------
#             # lora
#             # -------------------------------------------------

#             "lora": getattr(
#                 self,
#                 "lora",
#                 True
#             ),

#             # -------------------------------------------------
#             # backbone
#             # -------------------------------------------------

#             "model_backbone": getattr(
#                 self,
#                 "model_backbone",
#                 "qwen2_vl"
#             ),

#             # -------------------------------------------------
#             # instruction
#             # -------------------------------------------------

#             "default_instruction": getattr(
#                 self,
#                 "default_instruction",
#                 ""
#             ),

#             # -------------------------------------------------
#             # video
#             # -------------------------------------------------

#             "video_num_frames": getattr(
#                 self,
#                 "video_num_frames",
#                 8
#             ),

#             # -------------------------------------------------
#             # dtype
#             # -------------------------------------------------

#             "torch_dtype": getattr(
#                 self,
#                 "torch_dtype",
#                 torch.bfloat16
#             ),
#         }

#         # extra kwargs

#         deploy_args.update(
#             getattr(self, "extra_kwargs", {})
#         )

#         deploy_args.update(kwargs)

#         logger.info(
#             f"Deploying VLM2Vec with args:\n{deploy_args}"
#         )

#         self.model = VLM2VecEmbedder(
#             **deploy_args
#         )

#         self.device = self.model.device

#         logger.info(
#             f"VLM2Vec deployed on device: {self.device}"
#         )

#         return self

#     # =====================================================
#     # GET EMBEDDINGS
#     # =====================================================

#     @torch.inference_mode()
#     def get_embeddings(
#         self,
#         inputs: List[Dict[str, Any]],
#         normalize: bool = True,
#         **kwargs
#     ):

#         if self.model is None:

#             raise RuntimeError(
#                 "Model not deployed. "
#                 "Call .deploy() first."
#             )

#         embeddings = self.model.process(
#             inputs=inputs,
#             normalize=normalize,
#             **kwargs
#         )

#         # tensor -> list

#         if isinstance(
#             embeddings,
#             torch.Tensor
#         ):

#             embeddings = (
#                 embeddings
#                 .float()
#                 .cpu()
#                 .tolist()
#             )

#         return embeddings

import os
import copy
import base64
import logging
from io import BytesIO
from typing import List, Dict, Any
import requests
from PIL import Image

import torch
import torch.nn.functional as F

# Import VLM2Vec dependencies (ensure sys.path is correctly set)
from .embedders.src.arguments import ModelArguments, DataArguments
from .embedders.src.model.model import MMEBModel
from .embedders.src.model.processor import load_processor, QWEN2_VL, VLM_IMAGE_TOKENS, Qwen2_VL_process_fn
from .embedders.src.utils.basic_utils import batch_to_device

# BaseModelWorker should already exist
from .base import BaseModelWorker

logger = logging.getLogger(__name__)

class VLM2VecWorker(BaseModelWorker):
    def deploy(self, **kwargs):
        """
        Deploy the VLM2Vec model locally.

        VLM2Vec requires two paths:
          - model_name_or_path: base Qwen2-VL model (e.g., Qwen2-VL-7B-Instruct)
          - checkpoint_path: VLM2Vec LoRA checkpoint (e.g., VLM2Vec-V2.0)
        """
        self.model_name = kwargs.get(
            "model_name_or_path",
            getattr(self, "model_name_or_path", None)
        )
        self.checkpoint_path = kwargs.get(
            "checkpoint_path",
            getattr(self, "checkpoint_path", None)
        )
        self.device = kwargs.get("device", "cuda")

        logger.info(f"Loading VLM2Vec base model from {self.model_name} to {self.device}...")
        if self.checkpoint_path:
            logger.info(f"  VLM2Vec checkpoint: {self.checkpoint_path}")

        # Configure model arguments
        model_args = ModelArguments(
            model_name=self.model_name,
            checkpoint_path=self.checkpoint_path,
            pooling='last',
            normalize=True,
            model_backbone='qwen2_vl',
            lora=True
        )
        data_args = DataArguments()

        # Load Processor and Model
        self.processor = load_processor(model_args, data_args)
        self.model = MMEBModel.load(model_args)
        self.model = self.model.to(self.device, dtype=torch.bfloat16)
        self.model.eval()

        logger.info("VLM2Vec model deployed successfully.")
        return self

    def _parse_image(self, image_data: Any) -> Image.Image:
        """
        """
        Internal helper: parse local path, Base64 string, or URL into a PIL Image.
        """
        """
        if isinstance(image_data, Image.Image):
            return image_data

        if isinstance(image_data, str):
            # Handle Base64 format
            if image_data.startswith("data:image"):
                base64_str = image_data.split(",")[1]
                image_bytes = base64.b64decode(base64_str)
                return Image.open(BytesIO(image_bytes)).convert("RGB")
            
            # Handle HTTP/HTTPS URLs
            if image_data.startswith(("http://", "https://")):
                response = requests.get(image_data, timeout=10)
                response.raise_for_status()
                return Image.open(BytesIO(response.content)).convert("RGB")
            
            # Handle local file path
            if os.path.exists(image_data):
                return Image.open(image_data).convert("RGB")
            else:
                raise FileNotFoundError(f"Image file not found: {image_data}")

        raise ValueError(f"Unsupported image format: {type(image_data)}")

    def format_input(self, ele: Dict[str, Any]) -> Dict[str, Any]:
        """
        Internal helper: parse content_list and instruction.
        Returns a single data structure conforming to VLM2Vec (Qwen2-VL) batch processing.
        """
        content = list(copy.deepcopy(ele.get('content_list', [])))
        instruction = ele.get('instruction')
        
        text_parts = []
        images = []

        # 1. Extract text and images
        for item in content:
            item_type = item.get("type")
            if item_type == "text":
                text_val = item.get("text")
                if text_val is not None and str(text_val).strip() != "":
                    text_parts.append(str(text_val).strip())
            elif item_type == "image":
                img_data = item.get("image") or item.get("image_url")
                if img_data:
                    images.append(self._parse_image(img_data))

        # Prepend instruction as a prompt prefix
        if instruction is not None and str(instruction).strip() != "":
            text_parts.insert(0, str(instruction).strip())

        final_text = " ".join(text_parts)

        # 2. Inject multimodal image tokens (per QWEN2_VL requirements)
        if images:
            # Assume each image corresponds to a set of vision tokens
            img_tokens = VLM_IMAGE_TOKENS[QWEN2_VL] * len(images)
            final_text = f"{img_tokens} {final_text}".strip()
            
            # If single image, unpack; if multi-image, keep as list
            final_image = images[0] if len(images) == 1 else images
        else:
            final_image = None

        return {
            "text": final_text,
            "image": final_image
        }

    def get_embeddings(self, inputs: List[Dict[str, Any]], normalize: bool = True, **kwargs) -> List[List[float]]:
        """
        Core method: takes a list of input dicts, assembles and feeds them into VLM2Vec to extract dense vectors.
        """
        if getattr(self, "model", None) is None:
            raise RuntimeError("Model not deployed. Call .deploy() first.")

        batch_texts = []
        batch_images = []

        # 1. Assemble batch data
        for ele in inputs:
            formatted = self.format_input(ele)
            batch_texts.append(formatted["text"])
            batch_images.append(formatted["image"])

        processor_inputs = {
            "text": batch_texts,
            "images": batch_images
        }

        # 2. Process batch with Qwen2_VL-specific Processor
        model_inputs = Qwen2_VL_process_fn(processor_inputs, self.processor)
        model_inputs = batch_to_device(model_inputs, self.device)

        # 3. Forward pass
        with torch.autocast(device_type=self.device.split(":")[0], dtype=torch.bfloat16):
            with torch.no_grad():
                # For unified embedding requests, typically call qry_reps to extract representations
                # (following the example qry parameter pattern)
                outputs = self.model(qry=model_inputs)["qry_reps"]

        # 4. Normalize (L2 Normalize)
        if normalize:
            outputs = F.normalize(outputs, p=2, dim=-1)

        # 5. Convert to native Python list and return
        return outputs.float().cpu().tolist()