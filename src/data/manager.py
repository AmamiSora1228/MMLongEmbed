import json
import os
import yaml
from typing import Dict, Any
from longvlm2vec.src.data.tasks.base_eval_dataset import AutoEvalPairDataset, generate_cand_dataset
from longvlm2vec.src.utils.decorators import timer
from typing import Optional, Dict, Any
class DataManager:
    """Orchestrates evaluation tasks and handles I/O paths."""
    
    def __init__(
        self,
        dataset_config: str,
        data_basedir: str,
        output_dir: str,
        **kwargs,
    ):
        self.dataset_config = dataset_config
        self.data_basedir = data_basedir
        self.output_dir = output_dir
        self.dataset_configs: Dict[str, Any] = {}
        
        self.load_config()

    def load_config(self):
        """Load YAML and resolve absolute paths."""
        with open(self.dataset_config, 'r') as f:
            self.dataset_configs = yaml.safe_load(f)
            
        for _, cfg in self.dataset_configs.items():
            for key in ["image_root", "video_root", "frame_root", "clip_root", "data_path"]:
                if key in cfg and cfg[key]:
                    cfg[key] = os.path.join(self.data_basedir, cfg[key])
    @timer
    def add_id(self, dataset):
        for idx, item in enumerate(dataset):
            item["dataset_infos"]["id"] = idx 
        return dataset
    @timer
    def prepare_data(self):
        """Yield (query_dataset, candidate_dataset, dataset_name) for each task."""
        for name, cfg in self.dataset_configs.items():
            qry_dataset, corpus = AutoEvalPairDataset.instantiate(data_args=self, **cfg)
            cand_dataset = generate_cand_dataset(qry_dataset, corpus)
            yield qry_dataset, cand_dataset, name