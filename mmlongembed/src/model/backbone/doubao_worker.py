import os
import copy
import time
import base64
import requests
import logging
import torch
import torch.nn.functional as F
from PIL import Image
from io import BytesIO
from typing import List, Dict, Any
from .base import BaseModelWorker

logger = logging.getLogger(__name__)

class DoubaoAPIWorker(BaseModelWorker):
    def deploy(self, **kwargs):
        """
        对于 API 调用，不需要实际加载模型到 GPU。
        这里我们主要用于初始化 API 相关的配置。
        """
        # 建议优先从环境变量或 kwargs 读取，避免硬编码
        self.api_key = kwargs.get("api_key") or os.environ.get("ARK_API_KEY", "ark-8db9de42-d760-4762-af02-d8b33a5564e0-f58e1")
        if not self.api_key:
            logger.warning("ARK_API_KEY is not set. Please ensure it is provided before calling get_embeddings.")
        
        # 将 model_name_or_path 作为 API 调用的模型版本名称
        self.api_model_name = getattr(self, "model_name_or_path", "doubao-embedding-vision-250615")
        self.api_endpoint = "https://ark.cn-beijing.volces.com/api/v3/embeddings/multimodal"
        
        self.session = requests.Session()
        
        # 设为一个标志位，表明已"部署"（初始化完毕）
        self.model = "api_initialized" 
        self.device = "api"
        
        return self

    def _image_to_base64_url(self, image_data: Any) -> str:
        """
        内部辅助方法：将本地路径或 PIL 图片统一转换为标准的 JPEG Base64 URL 格式。
        自动过滤异常尺寸的图片（如 1x1 占位图）。
        """
        # 1. 解析来源
        if isinstance(image_data, str):
            if image_data.startswith(("http://", "https://", "data:image")):
                return image_data
            
            if not os.path.exists(image_data):
                raise FileNotFoundError(f"Image file not found: {image_data}")
            img = Image.open(image_data)
            
        elif isinstance(image_data, Image.Image):
            img = image_data
            
        else:
            raise ValueError(f"Unsupported image format: {type(image_data)}")

        # 2. 统一格式清洗与尺寸修复
        try:
            # 【新增】尺寸底线检查：火山 API 最小要求 14 像素
            width, height = img.size
            min_dim = 14
            if width < min_dim or height < min_dim:
                new_width = max(min_dim, width)
                new_height = max(min_dim, height)
                # 使用 NEAREST（最近邻）插值，放大 1x1 的纯色图最快且无损
                img = img.resize((new_width, new_height), Image.Resampling.NEAREST)
                # logger.info(f"Auto-resized tiny image from {width}x{height} to {new_width}x{new_height} to satisfy API limits.")

            buffered = BytesIO()
            if img.mode != "RGB":
                img = img.convert("RGB")
            
            img.save(buffered, format="JPEG")
            encoded = base64.b64encode(buffered.getvalue()).decode('utf-8')
            return f"data:image/jpeg;base64,{encoded}"
        except Exception as e:
            logger.error(f"Error encoding image to JPEG base64: {e}")
            raise RuntimeError(f"Image conversion failed: {e}")

    def format_api_input(self, ele: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        内部辅助方法：将原本的 inputs 格式转换为火山引擎 API 接受的单次 input 格式。
        自动过滤掉空的文本节点，防止触发 MissingParameter 400 报错。
        """
        content = list(copy.deepcopy(ele.get('content_list', [])))
        api_input = []
        
        for item in content:
            item_type = item.get("type")
            if item_type == "text":
                text_val = item.get("text")
                # 💡 核心修复：只有当文本确实存在且去除了首尾空格后不为空时，才加入列表
                if text_val is not None and str(text_val).strip() != "":
                    api_input.append({
                        "type": "text", 
                        "text": str(text_val)
                    })
            elif item_type == "image":
                # 兼容原有代码的键名
                img_data = item.get("image") or item.get("image_url") 
                if img_data:
                    img_url = self._image_to_base64_url(img_data)
                    api_input.append({
                        "type": "image_url",
                        "image_url": {
                            "url": img_url
                        }
                    })
        
        # 将 instruction 追加为文本（同样做非空校验）
        instruction = ele.get('instruction')
        if instruction is not None and str(instruction).strip() != "":
            api_input.append({
                "type": "text", 
                "text": str(instruction)
            })
            
        return api_input

    def get_embeddings(self, inputs: List[Dict[str, Any]], normalize: bool = True, **kwargs):
        """
        通过 HTTP 请求调用火山引擎多模态 Embedding API。
        会自动处理输入格式的转换、Base64编码以及最终向量的 Normalization。
        """
        if self.model is None:
            raise RuntimeError("API config not deployed. Call .deploy() first.")
            
        if not self.api_key:
            raise ValueError("ARK_API_KEY is missing. Cannot make API request.")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        all_embeddings = []

        for ele in inputs:
            api_input = self.format_api_input(ele)
            
            payload = {
                "model": self.api_model_name,
                "input": api_input
            }
            payload.update(kwargs)

            # 💡 最多重试 6 次
            max_retries = 6
            for attempt in range(max_retries):
                try:
                    # 💡 改动 1：使用 self.session.post 替代 requests.post
                    response = self.session.post(self.api_endpoint, headers=headers, json=payload, timeout=120)
                    
                    # 💡 改动 2：拦截 429 (限流) 以及 500 以上 (服务端网络抖动) 的错误，触发重试
                    if response.status_code == 429 or response.status_code >= 500:
                        sleep_time = 2 ** (attempt + 1)
                        logger.warning(f"API 波动 (HTTP {response.status_code}). 正在等待 {sleep_time} 秒后重试 (第 {attempt+1}/{max_retries} 次)...")
                        time.sleep(sleep_time)
                        continue 
                        
                    # 对于 400 等客户端级别的致命错误，直接抛出，因为重试也没用
                    if not response.ok:
                        error_msg = f"HTTP {response.status_code} - API Error Info: {response.text}"
                        logger.error(error_msg)
                        raise RuntimeError(error_msg)

                    response_data = response.json()
                    
                    if "data" in response_data:
                        data_obj = response_data["data"]
                        if isinstance(data_obj, list) and len(data_obj) > 0:
                            all_embeddings.append(data_obj[0]["embedding"])
                        elif isinstance(data_obj, dict) and "embedding" in data_obj:
                            all_embeddings.append(data_obj["embedding"])
                        else:
                            raise RuntimeError(f"解析 Embedding 失败，未知的 data 结构: {response_data}")
                    else:
                        raise RuntimeError(f"API 响应结构异常: {response_data}")
                    
                    # 成功获取数据，跳出重试循环
                    break 

                # 💡 改动 3：同时捕获 RequestException 和 RuntimeError，防止 Worker 意外死亡
                except (requests.exceptions.RequestException, RuntimeError) as e:
                    logger.error(f"第 {attempt+1} 次请求异常: {e}")
                    if attempt == max_retries - 1:
                        logger.critical("达到最大重试次数，放弃当前批次。")
                        # 返回空向量或者抛错交由上层处理
                        raise e
                    # 网络请求报错同样适用指数退避等待
                    time.sleep(2 ** (attempt + 1))

        # 2. 如果开启 normalize，借助 torch 进行 L2 归一化并转回 list
        if normalize and all_embeddings:
            embeddings_tensor = torch.tensor(all_embeddings, dtype=torch.float32)
            embeddings_tensor = F.normalize(embeddings_tensor, p=2, dim=-1)
            all_embeddings = embeddings_tensor.cpu().tolist()

        return all_embeddings