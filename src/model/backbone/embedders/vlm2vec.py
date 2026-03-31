from transformers import AutoModel
from transformers.utils.versions import require_version
import torch
import torch.nn.functional as F
from typing import List, Dict, Any, Optional, Union
from PIL import Image

require_version(
    "transformers<4.52.0",
    "The remote code has some issues with transformers>=4.52.0, please downgrade: pip install transformers==4.51.3"
)


class GMEEmbedder:
    """
    GME (General Multimodal Embedding) 封装类
    接口与 Qwen3VLEmbedder 保持一致，支持 text/image/fused 三种模式
    """
    
    def __init__(
        self,
        model_name: str = "Alibaba-NLP/gme-Qwen2-VL-7B-Instruct",
        torch_dtype: str = "float16",
        device: str = "cuda",
        normalize: bool = True,
        **kwargs
    ):
        self.normalize = normalize
        self.device = device
        
        self.model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device,
            trust_remote_code=True
        )
        self.model.eval()
    
    def format_model_input(
        self,
        text: Optional[str] = None,
        image: Optional[Union[str, Image.Image]] = None,
        instruction: Optional[str] = None,
        is_query: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        统一输入格式，与 Qwen3VLEmbedder 兼容
        """
        return {
            "text": text,
            "image": image,
            "instruction": instruction,
            "is_query": is_query,
            **kwargs
        }
    
    @torch.no_grad()
    def encode(
        self,
        text: Optional[str] = None,
        image: Optional[Union[str, Image.Image]] = None,
        instruction: Optional[str] = None,
        is_query: bool = True,
        **kwargs
    ) -> torch.Tensor:
        if text and image:
            # Fused multimodal embedding
            emb = self.model.get_fused_embeddings(texts=[text], images=[image])
        elif text:
            # Text-only embedding，支持 instruction
            emb = self.model.get_text_embeddings(texts=[text], instruction=instruction)
        elif image:
            # Image-only embedding，支持 is_query 控制 instruction
            emb = self.model.get_image_embeddings(images=[image], is_query=is_query)
        else:
            raise ValueError("At least one of text or image must be provided")
        
        return emb
    
    def process(
        self,
        inputs: List[Dict[str, Any]],
        normalize: Optional[bool] = None
    ) -> torch.Tensor:
        """
        批量处理输入，接口与 Qwen3VLEmbedder.process 完全一致
        
        Args:
            inputs: List[Dict], 每个 Dict 可包含:
                - text: 文本内容
                - image: 图片路径/URL/PIL.Image
                - instruction: 文本编码时的指令（仅 text 模式有效）
                - is_query: 是否为查询模式（仅 image 模式有效，False 使用默认 corpus instruction）
            normalize: 是否 L2 归一化，默认使用初始化设置
        
        Returns:
            torch.Tensor: (batch_size, dim) 的 embedding 矩阵
        """
        if normalize is None:
            normalize = self.normalize
        
        embeddings_list = []
        
        for item in inputs:
            text = item.get('text')
            image = item.get('image')
            instruction = item.get('instruction')
            is_query = item.get('is_query', True)
            
            # 编码单个样本
            emb = self.encode(
                text=text,
                image=image,
                instruction=instruction,
                is_query=is_query
            )
            embeddings_list.append(emb)
        
        # 合并 (batch_size, dim)
        embeddings = torch.cat(embeddings_list, dim=0)
        
        if normalize:
            embeddings = F.normalize(embeddings, p=2, dim=-1)
        
        return embeddings
    
    def compute_similarity(
        self,
        emb1: torch.Tensor,
        emb2: torch.Tensor
    ) -> torch.Tensor:
        """计算两组 embedding 之间的相似度矩阵"""
        return emb1 @ emb2.T
