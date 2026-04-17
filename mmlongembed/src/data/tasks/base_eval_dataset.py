from abc import ABCMeta, abstractmethod
from functools import wraps
from datasets import Dataset

class AutoEvalPairDataset(metaclass=ABCMeta):
    # Base class for auto datasets.
    registry = {}

    def __init_subclass__(cls):
        if cls.__name__ not in AutoEvalPairDataset.registry:
            AutoEvalPairDataset.registry[cls.__name__] = cls
        else:
            raise RuntimeError(f'Subclass "{cls.__name__}" has already defined.')

    def __init__(self, *args, **kwargs):
        raise EnvironmentError(
            f"{self.__class__.__name__} is designed to be instantiated "
            f"using the `{self.__class__.__name__}.from_pretrained(...)` or "
            f"`{self.__class__.__name__}.from_config(config)` methods."
        )

    @classmethod
    def instantiate(cls, dataset_parser, *args, **kwargs):
        try:
            return cls.registry[dataset_parser](*args, **kwargs)
        except Exception as e:
            raise e

    @classmethod
    def register(cls, dataset_name):
        def inner_wrapper(wrapped_class):
            if dataset_name in cls.registry:
                print(f"[Alert] AutoPairDataset: a class with the same name ({dataset_name}) has been registered")
            else:
                cls.registry[dataset_name] = wrapped_class
            return wrapped_class
        return inner_wrapper

    @abstractmethod
    def main(self):
        pass


def add_metainfo_hook(f):
    """
    A post-processing wrapper function that adds meta information 
    (e.g., global_dataset_name) into batches.
    Adapted for the new data structure.
    """
    @wraps(f)
    def wrapper(*args, **kwargs):
        # go through data pipeline customized to each dataset
        batch_data = f(*args, **kwargs)
        
        # Calculate batch size based on the new keys: 'query' or 'candidates'
        # Fallback to len() if it's a list, or check keys if it's a dict
        if isinstance(batch_data, dict):
            batch_size = len(batch_data.get('query', batch_data.get('candidates', [])))
        else:
            batch_size = len(batch_data)
            
        global_dataset_name = kwargs.get("global_dataset_name", "None")
        
        # If batch_data is a dict (like HuggingFace batch), append as column
        if isinstance(batch_data, dict):
            batch_data['global_dataset_name'] = [global_dataset_name] * batch_size
        # If it's a list of dicts, append to each dict
        elif isinstance(batch_data, list):
            for item in batch_data:
                # Ensure metadata exists
                if "metadata" not in item:
                    item["metadata"] = {}
                item["metadata"]["global_dataset_name"] = global_dataset_name
                
        return batch_data

    return wrapper



def generate_cand_dataset(dataset, corpus=None):
    """
    Used for generating candidate datasets.
    Flattens the nested 'candidates' list, merges with corpus, and deduplicates
    based on 'candidate_ids'.
    Adapted for the new interleaved image/text format.
    """
    cand_rows = []
    all_cand_names = set()
    for row in dataset:
        candidates = row.get("candidates", [])
        meta = row.get("metadata", {})
        cand_ids = meta.get("candidate_ids", [])
        for i, cand_content in enumerate(candidates):
            cand_name = cand_ids[i]
            if cand_name not in all_cand_names:
                cand_rows.append({    
                    "id":cand_name,
                    "query": cand_content, 
                    "instruction":"",
                    "metadata": {
                        "candidate_id": cand_name
                    }
                })
                all_cand_names.add(cand_name)

    # Process external corpus if provided
    if corpus is not None:
        for row in corpus:
            candidates = row.get("candidates", [])
            meta = row.get("metadata", {})
            cand_ids = meta.get("candidate_ids", [])
            for i, cand_content in enumerate(candidates):
                cand_name = cand_ids[i]
                if cand_name not in all_cand_names:
                    cand_rows.append({    
                        "id":cand_name,
                        "query": cand_content, 
                        "instruction":"",
                        "metadata": {
                            "candidate_id": cand_name
                        }
                    })
                    all_cand_names.add(cand_name)
    cand_dataset = Dataset.from_list(cand_rows)
    return cand_dataset