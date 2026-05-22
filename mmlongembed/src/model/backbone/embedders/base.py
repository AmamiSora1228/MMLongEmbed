
# import torch
# import torch.nn.functional as F
# import unicodedata
# import numpy as np
# import logging

# from PIL import Image
# from dataclasses import dataclass
# from typing import Optional, List, Union, Dict, Any
# from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLPreTrainedModel, Qwen3VLModel, Qwen3VLConfig
# from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
# from transformers.modeling_outputs import ModelOutput
# from transformers.processing_utils import Unpack
# from transformers.utils import TransformersKwargs
# from transformers.cache_utils import Cache
# from transformers.utils.generic import check_model_inputs
# from qwen_vl_utils.vision_process import process_vision_info

# logger = logging.getLogger(__name__)

# # Constants for configuration
# MAX_LENGTH = 8192
# IMAGE_BASE_FACTOR = 16
# IMAGE_FACTOR = IMAGE_BASE_FACTOR * 2
# MIN_PIXELS = 4 * IMAGE_FACTOR * IMAGE_FACTOR
# MAX_PIXELS = 1800 * IMAGE_FACTOR * IMAGE_FACTOR
# FPS = 1
# MAX_FRAMES = 64
# FRAME_MAX_PIXELS = 768 * IMAGE_FACTOR * IMAGE_FACTOR
# MAX_TOTAL_PIXELS = 10 * FRAME_MAX_PIXELS
# PAD_TOKEN = "<|endoftext|>"

# # Define output structure for embeddings
# @dataclass
# class Qwen3VLForEmbeddingOutput(ModelOutput):
#     last_hidden_state: Optional[torch.FloatTensor] = None
#     attention_mask: Optional[torch.Tensor] = None

# # Define model class to compute embeddings
# class Qwen3VLForEmbedding(Qwen3VLPreTrainedModel):
#     _checkpoint_conversion_mapping = {}
#     accepts_loss_kwargs = False
#     config: Qwen3VLConfig

#     def __init__(self, config):
#         super().__init__(config)
#         self.model = Qwen3VLModel(config)
#         self.post_init()

#     def get_input_embeddings(self):
#         return self.model.get_input_embeddings()

#     def set_input_embeddings(self, value):
#         self.model.set_input_embeddings(value)

#     def set_decoder(self, decoder):
#         self.model.set_decoder(decoder)

#     def get_decoder(self):
#         return self.model.get_decoder()

#     # Extract video features from model
#     def get_video_features(self, pixel_values_videos: torch.FloatTensor,
#                            video_grid_thw: Optional[torch.LongTensor] = None):
#         return self.model.get_video_features(pixel_values_videos, video_grid_thw)

#     # Extract image features from model
#     def get_image_features(self, pixel_values: torch.FloatTensor,
#                            image_grid_thw: Optional[torch.LongTensor] = None):
#         return self.model.get_image_features(pixel_values, image_grid_thw)

#     # Make modules accessible through properties
#     @property
#     def language_model(self):
#         return self.model.language_model

#     @property
#     def visual(self):
#         return self.model.visual

#     # Forward pass through model with input parameters
#     # @check_model_inputs
#     def forward(self,
#                 input_ids: torch.LongTensor = None,
#                 attention_mask: Optional[torch.Tensor] = None,
#                 position_ids: Optional[torch.LongTensor] = None,
#                 past_key_values: Optional[Cache] = None,
#                 inputs_embeds: Optional[torch.FloatTensor] = None,
#                 pixel_values: Optional[torch.Tensor] = None,
#                 pixel_values_videos: Optional[torch.FloatTensor] = None,
#                 image_grid_thw: Optional[torch.LongTensor] = None,
#                 video_grid_thw: Optional[torch.LongTensor] = None,
#                 cache_position: Optional[torch.LongTensor] = None,
#                 logits_to_keep: Union[int, torch.Tensor] = 0,
#                 **kwargs: Unpack[TransformersKwargs],
#     ) -> Union[tuple, Qwen3VLForEmbeddingOutput]:
#         # Pass inputs through the model
#         outputs = self.model(
#             input_ids=input_ids,
#             pixel_values=pixel_values,
#             pixel_values_videos=pixel_values_videos,
#             image_grid_thw=image_grid_thw,
#             video_grid_thw=video_grid_thw,
#             position_ids=position_ids,
#             attention_mask=attention_mask,
#             past_key_values=past_key_values,
#             inputs_embeds=inputs_embeds,
#             cache_position=cache_position,
#             **kwargs,
#         )
#         # Return the model output
#         return Qwen3VLForEmbeddingOutput(
#             last_hidden_state=outputs.last_hidden_state,
#             attention_mask=attention_mask,
#         )

# def sample_frames(frames: List[Union[str, Image.Image]], num_segments: int, max_segments: int) -> List[str]:
#     duration = len(frames)
#     frame_id_array = np.linspace(0, duration - 1, num_segments, dtype=int)
#     frame_id_list = frame_id_array.tolist()
#     last_frame_id = frame_id_list[-1]

#     # Create a list of sampled frames
#     sampled_frames = []
#     for frame_idx in frame_id_list:
#         try:
#             sampled_frames.append(frames[frame_idx])
#         except:
#             break
#     # Ensure the sampled list meets the required segment count
#     while len(sampled_frames) < num_segments:
#         sampled_frames.append(frames[last_frame_id])
#     return sampled_frames[:max_segments]

# # Define embedder class for processing inputs and generating embeddings
# class Qwen3VLEmbedder():
#     def __init__(
#         self, 
#         model_name_or_path: str, 
#         max_length: int = MAX_LENGTH,
#         min_pixels: int = MIN_PIXELS,
#         max_pixels: int = MAX_PIXELS,
#         total_pixels: int = MAX_TOTAL_PIXELS,
#         fps: float = FPS,
#         num_frames: int = MAX_FRAMES,
#         max_frames: int = MAX_FRAMES,
#         default_instruction: str = "",
#         **kwargs
#     ):
#         self.max_length = max_length
#         self.min_pixels = min_pixels
#         self.max_pixels = max_pixels
#         self.total_pixels = total_pixels
#         self.fps = fps
#         self.num_frames = num_frames
#         self.max_frames = max_frames
#         self.default_instruction = default_instruction
#         # Multi-GPU mode: let device_map handle placement, don't call .to()
#         self.model = Qwen3VLForEmbedding.from_pretrained(
#                 model_name_or_path,
#                 trust_remote_code=True,     
#                 low_cpu_mem_usage=True, 
#                 device_map="auto"
#             )
#         # Get actual device from model (first parameter's device)
#         self.device = next(self.model.parameters()).device
    
#         self.processor = Qwen3VLProcessor.from_pretrained(
#             model_name_or_path, 
#             padding_side='right'
#         )
#         self.model.eval()
#     @torch.no_grad()
#     def forward(self, inputs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
#         outputs = self.model(**inputs)
#         return {
#             'last_hidden_state': outputs.last_hidden_state,
#             'attention_mask': inputs.get('attention_mask')
#         }



#     # Process inputs to generate normalized embeddings
#     def process(self, inputs: List[Dict[str, Any]], normalize: bool = True) -> tuple:
#         pass
    

