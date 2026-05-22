
import torch
import torch.nn.functional as F
import unicodedata
import numpy as np
import logging
import copy 
from PIL import Image
from dataclasses import dataclass
from typing import Optional, List, Union, Dict, Any
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLPreTrainedModel, Qwen3VLModel, Qwen3VLConfig
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
from transformers.modeling_outputs import ModelOutput
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs
from transformers.cache_utils import Cache
from transformers.utils.generic import check_model_inputs
from qwen_vl_utils.vision_process import process_vision_info

logger = logging.getLogger(__name__)
# Constants for configuration
MAX_LENGTH = 8192*4
IMAGE_BASE_FACTOR = 16
IMAGE_FACTOR = IMAGE_BASE_FACTOR * 2
MIN_PIXELS = 4 * IMAGE_FACTOR * IMAGE_FACTOR
MAX_PIXELS = 8500 * IMAGE_FACTOR * IMAGE_FACTOR 
FPS = 1
MAX_FRAMES = 64
FRAME_MAX_PIXELS = 768 * IMAGE_FACTOR * IMAGE_FACTOR
MAX_TOTAL_PIXELS = 10 * FRAME_MAX_PIXELS
PAD_TOKEN = "<|endoftext|>"

# Define output structure for embeddings
@dataclass
class Qwen3VLForEmbeddingOutput(ModelOutput):
    last_hidden_state: Optional[torch.FloatTensor] = None
    attention_mask: Optional[torch.Tensor] = None

# Define model class to compute embeddings
class Qwen3VLForEmbedding(Qwen3VLPreTrainedModel):
    _checkpoint_conversion_mapping = {}
    accepts_loss_kwargs = False
    config: Qwen3VLConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3VLModel(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def set_decoder(self, decoder):
        self.model.set_decoder(decoder)

    def get_decoder(self):
        return self.model.get_decoder()

    # Extract video features from model
    def get_video_features(self, pixel_values_videos: torch.FloatTensor,
                           video_grid_thw: Optional[torch.LongTensor] = None):
        return self.model.get_video_features(pixel_values_videos, video_grid_thw)

    # Extract image features from model
    def get_image_features(self, pixel_values: torch.FloatTensor,
                           image_grid_thw: Optional[torch.LongTensor] = None):
        return self.model.get_image_features(pixel_values, image_grid_thw)

    # Make modules accessible through properties
    @property
    def language_model(self):
        return self.model.language_model

    @property
    def visual(self):
        return self.model.visual

    # Forward pass through model with input parameters
    # @check_model_inputs
    def forward(self,
                input_ids: torch.LongTensor = None,
                attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.LongTensor] = None,
                past_key_values: Optional[Cache] = None,
                inputs_embeds: Optional[torch.FloatTensor] = None,
                pixel_values: Optional[torch.Tensor] = None,
                pixel_values_videos: Optional[torch.FloatTensor] = None,
                image_grid_thw: Optional[torch.LongTensor] = None,
                video_grid_thw: Optional[torch.LongTensor] = None,
                cache_position: Optional[torch.LongTensor] = None,
                logits_to_keep: Union[int, torch.Tensor] = 0,
                **kwargs: Unpack[TransformersKwargs],
    ) -> Union[tuple, Qwen3VLForEmbeddingOutput]:
        # Pass inputs through the model
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            **kwargs,
        )
        # Return the model output
        return Qwen3VLForEmbeddingOutput(
            last_hidden_state=outputs.last_hidden_state,
            attention_mask=attention_mask,
        )

def sample_frames(frames: List[Union[str, Image.Image]], num_segments: int, max_segments: int) -> List[str]:
    duration = len(frames)
    frame_id_array = np.linspace(0, duration - 1, num_segments, dtype=int)
    frame_id_list = frame_id_array.tolist()
    last_frame_id = frame_id_list[-1]

    # Create a list of sampled frames
    sampled_frames = []
    for frame_idx in frame_id_list:
        try:
            sampled_frames.append(frames[frame_idx])
        except:
            break
    # Ensure the sampled list meets the required segment count
    while len(sampled_frames) < num_segments:
        sampled_frames.append(frames[last_frame_id])
    return sampled_frames[:max_segments]

# Define embedder class for processing inputs and generating embeddings
class Qwen3VLEmbedder():
    def __init__(
        self, 
        model_name_or_path: str, 
        max_length: int = MAX_LENGTH,
        min_pixels: int = MIN_PIXELS,
        max_pixels: int = MAX_PIXELS,
        total_pixels: int = MAX_TOTAL_PIXELS,
        fps: float = FPS,
        num_frames: int = MAX_FRAMES,
        max_frames: int = MAX_FRAMES,
        gpu_id: str="1",
        default_instruction: str = "",
        **kwargs
    ):
        self.gpu_id = gpu_id
        self.max_length = max_length
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.total_pixels = total_pixels
        self.fps = fps
        self.num_frames = num_frames
        self.max_frames = max_frames
        self.default_instruction = default_instruction
        # Multi-GPU mode: let device_map handle placement, don't call .to()
        self.model = Qwen3VLForEmbedding.from_pretrained(
                model_name_or_path,
                trust_remote_code=True,     
                low_cpu_mem_usage=True, 
                attn_implementation="flash_attention_2",
                device_map=f"auto",
                torch_dtype=torch.bfloat16
            )
  
        # Get actual device from model (first parameter's device)
        self.device = next(self.model.parameters()).device
        print(self.device)
    
        self.processor = Qwen3VLProcessor.from_pretrained(
            model_name_or_path, 
            padding_side='right'
        )
        self.model.eval()
    @torch.no_grad()
    def forward(self, inputs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        outputs = self.model(**inputs)
        return {
            'last_hidden_state': outputs.last_hidden_state,
            'attention_mask': inputs.get('attention_mask')
        }

    # Truncate token sequence to a specified max length
    def _truncate_tokens(self, token_ids: List[int], max_length: int) -> List[int]:
        if len(token_ids) <= max_length:
            return token_ids

        special_token_ids = set(self.processor.tokenizer.all_special_ids)
        num_special = sum(1 for token_idx in token_ids if token_idx in special_token_ids)
        num_non_special_to_keep = max_length - num_special

        final_token_ids = []
        non_special_kept_count = 0
        # Ensure retention of special tokens while truncating the rest
        for token_idx in token_ids:
            if token_idx in special_token_ids:
                final_token_ids.append(token_idx)
            elif non_special_kept_count < num_non_special_to_keep:
                final_token_ids.append(token_idx)
                non_special_kept_count += 1
        return final_token_ids

    # 记得在文件开头导入

    def format_model_input(self, ele: Dict[str, Any]) -> List[Dict[str, Any]]:
        content = list(copy.deepcopy(ele['content_list']))

        for item in content:
            if item.get("type") == "image":
                item["min_pixels"] = self.min_pixels
                item["max_pixels"] = self.max_pixels

        messages = []
        instruction = ele.get('instruction')
        if instruction:
            messages.append({"role": "system", "content": instruction})
        messages.append({"role": "user", "content": content})
        return messages


    def _preprocess_inputs(self, conversations: List[List[Dict]]) -> Dict[str, torch.Tensor]:
        text = self.processor.apply_chat_template(
            conversations, add_generation_prompt=True, tokenize=False
        )

        try:
            # process_vision_info returns a flat list of images/videos for the entire batch
            images_flat, video_inputs_flat, video_kwargs = process_vision_info(
                conversations, image_patch_size=16,
                return_video_metadata=True, return_video_kwargs=True
            )
            
            # --- FIX: Group flat images and videos back into batch-specific sub-lists ---
            images = []
            videos = []
            video_metadata = []
            
            img_idx = 0
            vid_idx = 0
            
            for conv in conversations:
                # Count the number of images and videos in this specific conversation
                img_count = 0
                vid_count = 0
                for message in conv:
                    if isinstance(message.get("content"), list):
                        for item in message["content"]:
                            if item.get("type") == "image":
                                img_count += 1
                            elif item.get("type") == "video":
                                vid_count += 1
                
                # Append images for this batch item
                if images_flat and img_count > 0:
                    images.append(images_flat[img_idx : img_idx + img_count])
                    img_idx += img_count
                else:
                    images.append([])
                # Append videos for this batch item
                if video_inputs_flat and vid_count > 0:
                    batch_vids = video_inputs_flat[vid_idx : vid_idx + vid_count]
                    vids, v_meta = zip(*batch_vids)
                    videos.append(list(vids))
                    video_metadata.append(list(v_meta))
                    vid_idx += vid_count
                else:
                    videos.append([])
                    video_metadata.append([])

            # If the entire batch has no images/videos, set to None
            if all(not imgs for imgs in images):
                images = None
            if all(not vids for vids in videos):
                videos = None
                video_metadata = None

        except Exception as e:
            logger.error(f"Error in processing vision info: {e}")
            images = None
            videos = None
            video_metadata = None
            video_kwargs = {'do_sample_frames': False}
            text = self.processor.apply_chat_template(
                [{'role': 'user', 'content': [{'type': 'text', 'text': 'NULL'}]}], 
                add_generation_prompt=True, tokenize=False
            )

        inputs = self.processor(
            text=text,
            images=images,
            videos=videos,
            video_metadata=video_metadata,
            truncation=False,
            padding=True,
            do_resize=False,
            return_tensors='pt',
            **video_kwargs
        )

        # Head+tail truncation on CPU before moving to GPU.
        if 'input_ids' in inputs and inputs['input_ids'].shape[1] > self.max_length:
            half = self.max_length // 2
            inputs['input_ids'] = torch.cat([
                inputs['input_ids'][:, :half],
                inputs['input_ids'][:, -half:]
            ], dim=1)

            if 'attention_mask' in inputs:
                inputs['attention_mask'] = torch.cat([
                    inputs['attention_mask'][:, :half],
                    inputs['attention_mask'][:, -half:]
                ], dim=1)

            if 'position_ids' in inputs:
                inputs['position_ids'] = torch.arange(
                    inputs['input_ids'].shape[1],
                    dtype=inputs['position_ids'].dtype
                ).unsqueeze(0).expand(inputs['position_ids'].shape[0], -1)

            # If image tokens were cut, pixel_values/image_grid_thw no longer match.
            # Remove visual data and replace stray image tokens with pad token.
            if hasattr(self.model, 'config') and hasattr(self.model.config, 'image_token_id'):
                image_token_id = self.model.config.image_token_id
                remaining = (inputs['input_ids'] == image_token_id).sum().item()
                if remaining == 0:
                    inputs.pop('pixel_values', None)
                    inputs.pop('image_grid_thw', None)
                elif 'image_grid_thw' in inputs and remaining != inputs['image_grid_thw'].shape[0]:
                    # Partial image tokens — grid mismatch, remove all visual data
                    # and replace remaining image token ids with pad token
                    pad_id = self.processor.tokenizer.pad_token_id
                    if pad_id is not None:
                        mask = inputs['input_ids'] == image_token_id
                        inputs['input_ids'][mask] = pad_id
                        inputs['attention_mask'][mask] = 0
                    inputs.pop('pixel_values', None)
                    inputs.pop('image_grid_thw', None)

        return inputs

    # Pool the last hidden state by attention mask for embeddings
    @staticmethod
    def _pooling_last(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        flipped_tensor = attention_mask.flip(dims=[1])
        last_one_positions = flipped_tensor.argmax(dim=1)
        col = attention_mask.shape[1] - last_one_positions - 1
        row = torch.arange(hidden_state.shape[0], device=hidden_state.device)
        return hidden_state[row, col]

    # Process inputs to generate normalized embeddings
    def process(self, inputs: List[Dict[str, Any]], normalize: bool = True) -> torch.Tensor:
        conversations = [self.format_model_input(ele) for ele in inputs]
        processed_inputs = self._preprocess_inputs(conversations)
        processed_inputs = {k: v.to(self.model.device) for k, v in processed_inputs.items()}
        outputs = self.forward(processed_inputs)
        embeddings = self._pooling_last(outputs['last_hidden_state'], outputs['attention_mask'])
        
        if normalize:
            embeddings = F.normalize(embeddings, p=2, dim=-1)

        return embeddings

