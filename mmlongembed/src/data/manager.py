import json
import os
import re
import yaml
from pathlib import Path
from typing import Dict, Any
from typing import Optional, Dict, Any
from mmlongembed.src.data.tasks.base_eval_dataset import generate_cand_dataset
from mmlongembed.src.utils.decorators import timer

# Resolve project root (4 levels up from this file)
PROJECT_ROOT = Path(__file__).resolve().parents[4]

def _prepend_to_content_list(content_list, root: Path):
    """
    Traverse the standardized content list; if an item is an image with a relative path,
    prepend the root directory.
    Supports both a single dict and a list of dicts.
    """
    if not content_list:
        return

    if isinstance(content_list, dict):
        content_list = [content_list]

    for item in content_list:
        if item.get("type") == "image" and item.get("image"):
            img_path = str(item["image"])
            # Defensive programming: skip path concatenation if the path is absolute,
            # a network URL, or starts with file://
            if not img_path.startswith(('http', 'oss', 'file://', '/')):
                item["image"] = str(root / img_path)

def load_dataset(is_video,**kwargs):
    # 1. Setup paths
    image_root = Path(kwargs["data_basedir"]) / kwargs.get("image_dir", "") 
    anno_file = Path(kwargs["data_basedir"]) / kwargs["anno_dir"] / kwargs["dataset_name"]  / f'{kwargs["subset_name"]}.jsonl'

    # 2. Load JSONL data
    with open(anno_file, 'r', encoding='utf-8') as f:
        dataset = [json.loads(line) for line in f if line.strip()]

    # 3. 🚨 Core modification: adapt to the new industrial-grade interleaved image-text format
    for item in dataset:
        # Process images in the query
        if "query" in item:
            _prepend_to_content_list(item["query"], image_root)
            
        # Process images in candidates (note: candidates is a list of lists)
        if "candidates" in item:
            for cand_content in item["candidates"]:
                _prepend_to_content_list(cand_content, image_root)

    # 4. Handle subsampling
    limit = kwargs.get("num_sample_per_subset")
    if limit and str(limit).isdigit():
        limit = int(limit)
        if limit < len(dataset):
            dataset = dataset[:limit]
            print(f">>> Subsampled dataset to {len(dataset)} samples")

    return dataset, None
VideTask = ["time","action_understanding"]
class DataManager:
    """Orchestrates evaluation tasks and handles I/O paths."""
    
    def __init__(
        self,
        dataset_config: str,
        data_basedir: str,
        output_dir: str,
        max_frames: int,
        **kwargs,
    ):
        self.dataset_config = dataset_config
        self.data_basedir = data_basedir
        self.output_dir = output_dir
        self.dataset_configs: Dict[str, Any] = {}
        self.max_frames = max_frames
    
        self.load_config()

    def load_config(self):
        """Load YAML and resolve absolute paths."""
        print(self.dataset_config)
        with open(self.dataset_config, 'r') as f:
            self.dataset_configs = yaml.safe_load(f)
        self.task_name = self.dataset_config.split("/")[-2]
            

    def prepare_data(self):
        """Yield (query_dataset, candidate_dataset, task) for each task."""
        for name, cfg in self.dataset_configs.items():
            if "scope" in cfg:scope = cfg["scope"]
            else:scope="global"
            cfg["subset_name"]=name
            cfg["data_basedir"]=self.data_basedir
            is_video=False if cfg["subset_name"] not in VideTask else True
            qry_dataset, corpus = load_dataset(is_video,**cfg)
            cand_dataset = generate_cand_dataset(qry_dataset, corpus,is_video , max_frames=self.max_frames)
            yield qry_dataset, cand_dataset, self.task_name,cfg["dataset_name"],name,scope   