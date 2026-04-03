import torch
import logging
from typing import List, Dict, Any
from PIL import Image
from transformers import AutoModel
import torch.nn.functional as F

from .base import BaseModelWorker

logger = logging.getLogger(__name__)

class JinaAIEmbedder(BaseModelWorker):
    def deploy(self, **kwargs):
        self.model = AutoModel.from_pretrained(
            self.model_name_or_path, 
            trust_remote_code=True, 
            torch_dtype=torch.bfloat16, 
            device_map="cpu"  
        )
        self.model.eval() 
        self.device = self.model.device
        return self

    def get_embeddings(self, inputs: List[Dict[str, Any]], normalize: bool = True, **kwargs):
        if not hasattr(self, 'model') or self.model is None:
            raise RuntimeError("Model not deployed. Call .deploy() first.")
        embeddings = []
        
        for item in inputs:
            text = item.get("text", "").strip()
            raw_images = item.get("image", [])
            
            current_images = []
            for img_data in raw_images:
                if isinstance(img_data, str):
                    current_images.append(Image.open(img_data).convert('RGB'))
                else:
                    current_images.append(img_data.convert('RGB'))

            with torch.no_grad():
                if current_images:
                    emb_np = self.model.encode_image(
                        images=current_images,
                        task="retrieval" 
                    )
                    emb_tensor = torch.tensor(emb_np).to(self.device)
                    if emb_tensor.dim() > 1 and emb_tensor.shape[0] > 1:
                        emb_tensor = emb_tensor.mean(dim=0)
                    else:
                        emb_tensor = emb_tensor.squeeze(0)
                        
                else:
                    emb_np = self.model.encode_text(
                        texts=[text],
                        task="retrieval",
                        prompt_name="query" # 如果你编码的是被检索的文档/答案池，设为 "passage"
                    )
                    emb_tensor = torch.tensor(emb_np[0]).to(self.device)
                
                # 3. L2 归一化处理（余弦相似度必须）
                if normalize:
                    emb_tensor = F.normalize(emb_tensor, p=2, dim=0)
                    
                embeddings.append(emb_tensor.cpu().float().tolist())
                
        return embeddings