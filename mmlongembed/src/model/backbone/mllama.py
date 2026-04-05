import torch
import logging
from PIL import Image
from typing import List, Dict, Any
from transformers import MllamaForConditionalGeneration, AutoProcessor
from .base import BaseModelWorker

logger = logging.getLogger(__name__)

def last_pooling(last_hidden_state, attention_mask, normalize=True):
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_state.shape[0]
    reps = last_hidden_state[torch.arange(batch_size, device=last_hidden_state.device), sequence_lengths]
    if normalize:
        reps = torch.nn.functional.normalize(reps, p=2, dim=-1)
    return reps

class MllamaEmbedderWorker(BaseModelWorker): 
    def deploy(self, **kwargs):
        logger.info(f"Loading processor and model from {self.model_name_or_path}...")
        self.processor = AutoProcessor.from_pretrained(self.model_name_or_path)

        self.processor.tokenizer.padding_side = 'right'
        if self.processor.tokenizer.pad_token is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

        self.model = MllamaForConditionalGeneration.from_pretrained(
            self.model_name_or_path,
            trust_remote_code=True,     
            low_cpu_mem_usage=True, 
            attn_implementation="flash_attention_2",
            device_map="auto",
            torch_dtype=torch.bfloat16
        )
        self.model.eval()
        self.device = self.model.device
        return self

    def process(self, batch_prompts: List[str], batch_images: List[Image.Image]):
        processor_kwargs = {
            "padding": True,         
            "return_tensors": "pt"
        }
        if len(batch_images) > 0:
            processor_kwargs["images"] = batch_images

        inputs = self.processor(
            text=batch_prompts, 
            truncation=True,
            max_length=self.max_length,
            **processor_kwargs
        ).to(self.device)
        
        outputs = self.model(**inputs, return_dict=True, output_hidden_states=True)
        hidden_state = outputs.hidden_states[-1]
        
        embeddings_tensor = last_pooling(hidden_state, inputs['attention_mask'])
        
        return embeddings_tensor.cpu().tolist()

    def get_embeddings(self, inputs: List[Dict[str, Any]], batch_size: int = 8, normalize: bool = True, **kwargs):
        if self.model is None:
            raise RuntimeError("Model not deployed. Call .deploy() first.")

        all_embeddings = []
        batch_inputs = inputs
        
        batch_prompts = []
        flat_images = []
        
        for item in batch_inputs:
            instruction = item.get("instruction", "").strip()
            text = item.get("text", "").strip()
            
            raw_images = item.get("image", [])
            current_images = []
            if not isinstance(raw_images, list):
                raw_images = [raw_images]
                
            for img_data in raw_images:
                if img_data is None:
                    continue
                if isinstance(img_data, str):
                    current_images.append(Image.open(img_data).convert('RGB')) 
                else:
                    current_images.append(img_data)
            
            if len(current_images) > 0:
                img_tokens = "<|image|>" * len(current_images)
                prompt = f"{img_tokens}<|begin_of_text|>{instruction}\n{text}"
                flat_images.extend(current_images)
            else:
                prompt = f"<|begin_of_text|>{instruction}\n{text}"
            
            batch_prompts.append(prompt)
        
        with torch.no_grad():
            emb_list = self.process(batch_prompts, flat_images)
            all_embeddings.extend(emb_list)
            
        return all_embeddings