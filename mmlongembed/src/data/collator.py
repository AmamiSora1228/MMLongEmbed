from dataclasses import dataclass
from PIL import Image
import io
from typing import List, Dict, Any, Optional

@dataclass
class MultimodalEvalDataCollator:
    data_args: Any
    encode_side: str

    def _load_image(self, image_list):
        return image_list

    def _get_input(self, example, text_key, image_key, inst_key):
        text = example[text_key]
        image_list = example[image_key]
        instruction = example.get(inst_key) if inst_key else None
        input_dict = {}
        if text:
            input_dict["text"] = text
        if instruction:
            input_dict["instruction"] = instruction
        images = self._load_image(image_list)
        if images[0]: 
            input_dict["image"] = self._load_image(image_list)
        return input_dict
        
    def __call__(self, examples: List[Dict]):
        text_key = "query_text" if self.encode_side == 'qry' else "cand_text"
        image_key = "query_image" if self.encode_side == 'qry' else "cand_image"
        inst_key = "qry_inst" if self.encode_side == 'qry' else None
        
        all_flattened_inputs = []
        all_flattened_infos = []
        
        for example in examples:
            current_input = self._get_input(example, text_key, image_key, inst_key)
            all_flattened_inputs.append(current_input)
            all_flattened_infos.append(example["dataset_infos"])
        
        return all_flattened_inputs, all_flattened_infos