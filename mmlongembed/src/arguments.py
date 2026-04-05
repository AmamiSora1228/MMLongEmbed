from dataclasses import dataclass, field
from transformers import TrainingArguments
from typing import List

@dataclass
class DataArguments:
    dataset_config: str = field(default=None, metadata={"help": "Path to the YAML file containing dataset configurations."})
    data_basedir: str = field(default=None, metadata={"help": "Base directory prepended to all dataset paths."})
    output_dir: str = field(default=None, metadata={"help": "Directory where embedding JSONL results will be stored."})

@dataclass
class ModelArguments:
    model_name_or_path: str = field(metadata={"help": "The exact model path or HF hub ID used by vLLM."})
    gpu_ids: str = field(default="0,1,2,3,4,5,6,7", metadata={"help": "Comma-separated list of CUDA device IDs."})
    dispatch_batch_size: int = field(default=128, metadata={"help": "Total number of samples dispatched to each GPU worker in one go. Higher reduces communication overhead."})
    infer_batch_size: int = field(default=1, metadata={"help": "Actual batch size used for model.forward(). Must be small for long context (e.g., 32k) to avoid OOM."})
    dtype: str = field(default="bfloat16", metadata={"help": "Data type for model weights and activations."})
    model_backbone: str = field(default="qwen3_vl", metadata={"help": "Architecture type (e.g., qwen2_vl, llava)."})
    tensor_parallel_size: int = field(default=1, metadata={"help": "Number of GPUs per model instance (tensor parallel size). Total workers = num_gpus // tensor_parallel_size."})
    max_length: int = field(default=32768, metadata={"help": "Maximum sequence length (text + vision tokens)."})
    default_instruction: str = field(default="Represent the user's input.", metadata={"help": "System prompt for embedding task."})
    min_pixels: int = field(default=28*28*4, metadata={"help": "Minimum image resolution (smaller images upscaled)."})
    max_pixels: int = field(default=12800*28*28, metadata={"help": "Maximum image resolution (larger images downscaled)."})
    fps: float = field(default=1.0, metadata={"help": "Video sampling rate (frames per second)."})
    num_frames: int = field(default=64, metadata={"help": "Number of frames to sample from each video."})
    max_frames: int = field(default=64, metadata={"help": "Hard limit on maximum frames per video."})
    total_pixels: int = field(default=10*28*28*768, metadata={"help": "Total pixel budget for video frames (VRAM protection)."})