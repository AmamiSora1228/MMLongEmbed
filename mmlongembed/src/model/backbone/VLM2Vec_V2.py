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
#                 "/storage/lcm_lab/sora/lab/embedding/model/Qwen2-VL-7B-Instruct"
#             ),

#             # -------------------------------------------------
#             # vlm2vec checkpoint
#             # -------------------------------------------------

#             "checkpoint_path": getattr(
#                 self,
#                 "checkpoint_path",
#                 "/storage/lcm_lab/sora/lab/embedding/model/VLM2Vec-V2.0"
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

# 导入 VLM2Vec 相关的依赖 (请确保 sys.path 已经正确 append)
from .embedders.src.arguments import ModelArguments, DataArguments
from .embedders.src.model.model import MMEBModel
from .embedders.src.model.processor import load_processor, QWEN2_VL, VLM_IMAGE_TOKENS, Qwen2_VL_process_fn
from .embedders.src.utils.basic_utils import batch_to_device

# 假设 BaseModelWorker 已经存在
from .base import BaseModelWorker

logger = logging.getLogger(__name__)

class VLM2VecWorker(BaseModelWorker):
    def deploy(self, **kwargs):
        """
        本地部署 VLM2Vec 模型。
        """
        # 优先从 kwargs 获取模型路径，若无则使用默认路径或实例属性
        self.model_name = kwargs.get(
            "model_name_or_path", 
            getattr(self, "model_name_or_path", "/storage/lcm_lab/sora/lab/embedding/model/VLM2Vec")
        )
        self.device = kwargs.get("device", "cuda")

        logger.info(f"Loading VLM2Vec model from {self.model_name} to {self.device}...")

        # 配置模型参数
        model_args = ModelArguments(
            model_name=self.model_name,
            pooling='last',
            normalize=True,
            model_backbone='qwen2_vl',
            lora=True
        )
        data_args = DataArguments()

        # 加载 Processor 和 模型
        self.processor = load_processor(model_args, data_args)
        self.model = MMEBModel.load(model_args)
        self.model = self.model.to(self.device, dtype=torch.bfloat16)
        self.model.eval()

        logger.info("VLM2Vec model deployed successfully.")
        return self

    def _parse_image(self, image_data: Any) -> Image.Image:
        """
        内部辅助方法：将本地路径、Base64 字符串或 URL 解析为 PIL Image。
        """
        if isinstance(image_data, Image.Image):
            return image_data

        if isinstance(image_data, str):
            # 处理 Base64 格式
            if image_data.startswith("data:image"):
                base64_str = image_data.split(",")[1]
                image_bytes = base64.b64decode(base64_str)
                return Image.open(BytesIO(image_bytes)).convert("RGB")
            
            # 处理网络 URL
            if image_data.startswith(("http://", "https://")):
                response = requests.get(image_data, timeout=10)
                response.raise_for_status()
                return Image.open(BytesIO(response.content)).convert("RGB")
            
            # 处理本地路径
            if os.path.exists(image_data):
                return Image.open(image_data).convert("RGB")
            else:
                raise FileNotFoundError(f"Image file not found: {image_data}")

        raise ValueError(f"Unsupported image format: {type(image_data)}")

    def format_input(self, ele: Dict[str, Any]) -> Dict[str, Any]:
        """
        内部辅助方法：解析 content_list 和 instruction。
        返回符合 VLM2Vec (Qwen2-VL) batch 处理规范的单条数据结构。
        """
        content = list(copy.deepcopy(ele.get('content_list', [])))
        instruction = ele.get('instruction')
        
        text_parts = []
        images = []

        # 1. 提取文本和图片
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

        # 将 instruction 视作前置提示拼接
        if instruction is not None and str(instruction).strip() != "":
            text_parts.insert(0, str(instruction).strip())

        final_text = " ".join(text_parts)

        # 2. 注入多模态图像 Token (根据 QWEN2_VL 的要求)
        if images:
            # 假设每个图像对应一组 vision tokens
            img_tokens = VLM_IMAGE_TOKENS[QWEN2_VL] * len(images)
            final_text = f"{img_tokens} {final_text}".strip()
            
            # 如果单条只有 1 张图，解包为单个 Image；如果有多图，保持 list
            final_image = images[0] if len(images) == 1 else images
        else:
            final_image = None

        return {
            "text": final_text,
            "image": final_image
        }

    def get_embeddings(self, inputs: List[Dict[str, Any]], normalize: bool = True, **kwargs) -> List[List[float]]:
        """
        核心方法：接收一组输入（字典列表），拼接后送入 VLM2Vec 提取稠密向量。
        """
        if getattr(self, "model", None) is None:
            raise RuntimeError("Model not deployed. Call .deploy() first.")

        batch_texts = []
        batch_images = []

        # 1. 组装 Batch 数据
        for ele in inputs:
            formatted = self.format_input(ele)
            batch_texts.append(formatted["text"])
            batch_images.append(formatted["image"])

        processor_inputs = {
            "text": batch_texts,
            "images": batch_images
        }

        # 2. 调用 Qwen2_VL 特定的 Processor 处理 Batch
        model_inputs = Qwen2_VL_process_fn(processor_inputs, self.processor)
        model_inputs = batch_to_device(model_inputs, self.device)

        # 3. 前向计算
        with torch.autocast(device_type=self.device.split(":")[0], dtype=torch.bfloat16):
            with torch.no_grad():
                # 对于统一 Embedding 请求，通常调用 qry_reps 提取表征
                # （这里延续你示例代码的 qry 参数逻辑）
                outputs = self.model(qry=model_inputs)["qry_reps"]

        # 4. 归一化 (L2 Normalize)
        if normalize:
            outputs = F.normalize(outputs, p=2, dim=-1)

        # 5. 转换为原生 Python List 返回
        return outputs.float().cpu().tolist()