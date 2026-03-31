这个代码里的inputs是一个list,list里面是很多dist,dist的格式是什么，
 

```python
import base64
import io
from dataclasses import dataclass
from PIL import Image
from typing import List, Dict, Any

def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

@dataclass
class MultimodalEvalDataCollator:
    data_args: Any
    encode_side: str

    def _get_image_base64(self, raw_image_data: Dict, index: int) -> str:
        path = raw_image_data.get('paths', [None])[index]
        img_bytes = raw_image_data.get('bytes', [None])[index]
        
        if path:
            return encode_image(path)
        elif img_bytes:
            return base64.b64encode(img_bytes).decode("utf-8")
        
        raise ValueError(f"No valid image source found at index {index}")

    def _get_batch_inputs(self, batch: List[Dict], text_key: str, image_key: str) -> List[List[Dict]]:

        all_messages_list = []
        for example in batch:
            if not example: continue
            
            ex_texts = example[text_key]
            ex_images = example[image_key]
            
            has_image = isinstance(ex_images, dict) or (
                isinstance(ex_images, list) and len(ex_images) > 0 and isinstance(ex_images[0], dict)
            )
            
            for text, raw_image_data in zip(ex_texts, ex_images if has_image else [None] * len(ex_texts)):
                user_content = []
                
                if raw_image_data and 'paths' in raw_image_data:
                    for i in range(len(raw_image_data['paths'])):
                        base64_str = self._get_image_base64(raw_image_data, i)
                        user_content.append({
                            "type": "image_url", 
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_str}"}
                        })
                
                user_content.append({"type": "text", "text": text})
                messages = [
                    {
                        "role": "user",
                        "content": user_content,
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": ""}],
                    },
                ]
                all_messages_list.append(messages)
        
        return all_messages_list

    def __call__(self, examples: List[Dict]):
        text_key = "query_text" if self.encode_side == 'qry' else "cand_text"
        image_key = "query_image" if self.encode_side == 'qry' else "cand_image"
        all_flattened_inputs = []
        all_flattened_infos = []
        for example in examples:
            if not example: continue
            current_example_inputs = self._get_batch_inputs([example], text_key, image_key)
            num_sub_inputs = len(current_example_inputs)
            all_flattened_inputs.extend(current_example_inputs)
            all_flattened_infos.extend([example["dataset_infos"]] * num_sub_inputs)
        return all_flattened_inputs, all_flattened_infos
```

请吧这个数据，改成可以当inputs的数据，注意：example的数据格式是

```python
    return {
        "qry_inst":qry_inst, "query_text": query_texts, "query_image": query_images,
        "cand_text": cand_texts, "cand_image": cand_images,"dataset_infos": dataset_infos
    }
```