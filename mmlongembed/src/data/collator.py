from dataclasses import dataclass
from typing import List, Dict, Any

@dataclass
class MultimodalEvalDataCollator:
    data_args: Any
    encode_side: str

    def __call__(self, examples: List[Dict]):
        all_flattened_inputs = []
        all_flattened_infos = []
        for example in examples:
            meta = example.get("metadata", {}).copy()
            meta["id"] = example.get("id", meta.get("id"))
            input_dict = {
                "content_list": example.get("query", []),
                "instruction": example.get("instruction", "")
            }
            all_flattened_inputs.append(input_dict)
            all_flattened_infos.append(meta)
        return all_flattened_inputs, all_flattened_infos