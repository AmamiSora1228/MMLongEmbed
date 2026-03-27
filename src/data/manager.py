import json
import os
import yaml
import copy
from longvlm2vec.src.data.tasks.base_eval_dataset import AutoEvalPairDataset, generate_cand_dataset

class DataManager:
    """
    Orchestrates tasks and handles persistent storage (Input/Output/Scores).
    """
    def __init__(self, data_args):
        self.data_args = data_args
        self.dataset_configs = {}
        self.load_config()

    def load_config(self):
        """Loads and resolves absolute paths for all datasets in the config."""
        with open(self.data_args.dataset_config, 'r') as yaml_file:
            self.dataset_configs = yaml.safe_load(yaml_file)
        for dataset_name, task_config in self.dataset_configs.items():
            for key in ["image_root", "video_root", "frame_root", "clip_root", "data_path"]:
                if key in task_config and task_config[key]:
                    task_config[key] = os.path.join(self.data_args.data_basedir, task_config[key])

    def prepare_data(self):
        """
        A generator that yields (query_dataset, candidate_dataset) for each task.
        Used by: next(data_mgr.prepare_data())
        """
        for dataset_name, task_config in self.dataset_configs.items():
            full_eval_qry_dataset, corpus = AutoEvalPairDataset.instantiate(data_args=self.data_args, **task_config)
            full_eval_cand_dataset = generate_cand_dataset(full_eval_qry_dataset, corpus)
            eval_qry_dataset, eval_cand_dataset = full_eval_qry_dataset, full_eval_cand_dataset
            yield eval_qry_dataset, eval_cand_dataset, dataset_name
    