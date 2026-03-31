from dataclasses import dataclass
from PIL import Image
from typing import List, Dict, Any, Optional

@dataclass
class MultimodalEvalDataCollator:
    data_args: Any
    encode_side: str

    def _load_image(self, raw_image_data: Dict, index: int) -> Optional[Image.Image]:
        path = raw_image_data.get('paths', [None])[index]
        img_bytes = raw_image_data.get('bytes', [None])[index]
        
        if path:
            return path
        elif img_bytes:
            import io
            return Image.open(io.BytesIO(img_bytes))
        
        return None


    def _get_batch_inputs(self, batch: List[Dict], text_key: str, image_key: str, inst_key: str = None) -> List[Dict[str, Any]]:
        all_inputs = []
        try:
            for example in batch:
                if not example:
                    continue
                ex_texts = example[text_key]
                ex_images = example[image_key]
                instruction = example.get(inst_key) if inst_key else None
                
                # 修复：确保 ex_texts 是列表
                if isinstance(ex_texts, str):
                    ex_texts = [ex_texts]
                
                # 确保 ex_images 是列表
                if ex_images is None:
                    ex_images = []
                elif not isinstance(ex_images, list):
                    ex_images = [ex_images]

                has_image = isinstance(ex_images, dict) or (
                    isinstance(ex_images, list) and len(ex_images) > 0 and isinstance(ex_images[0], dict)
                )
                
                image_list = ex_images if has_image else [None] * len(ex_texts)
                
                # 确保长度匹配
                if len(image_list) != len(ex_texts):
                    image_list = [None] * len(ex_texts)
                
                for text, raw_image_data in zip(ex_texts, image_list):
                    input_dict = {}
                    
                    if raw_image_data and isinstance(raw_image_data, dict) and 'paths' in raw_image_data:
                        images = []
                        paths = raw_image_data.get('paths', [])
                        if not isinstance(paths, list):
                            paths = [paths]
                        for i in range(len(paths)):
                            img = self._load_image(raw_image_data, i)
                            if img is not None:
                                images.append(img)
                        
                        if len(images) == 1:
                            input_dict["image"] = images[0]
                        elif len(images) > 1:
                            input_dict["image"] = images
                    
                    if text:
                        input_dict["text"] = text

                    if instruction:
                        input_dict["instruction"] = instruction
                    
                    all_inputs.append(input_dict)
        except Exception as e:
            print(f"error in _get_batch_inputs: {e}")
            import traceback
            traceback.print_exc()

        
        return all_inputs

    def __call__(self, examples: List[Dict]):
        text_key = "query_text" if self.encode_side == 'qry' else "cand_text"
        image_key = "query_image" if self.encode_side == 'qry' else "cand_image"
        inst_key = "qry_inst" if self.encode_side == 'qry' else None
        
        all_flattened_inputs = []
        all_flattened_infos = []
        
        for example in examples:
            if not example:
                continue
            
            current_inputs = self._get_batch_inputs(
                [example], text_key, image_key, inst_key
            )
            num_sub_inputs = len(current_inputs)
            
            all_flattened_inputs.extend(current_inputs)
            all_flattened_infos.extend([example["dataset_infos"]] * num_sub_inputs)
        
        return all_flattened_inputs, all_flattened_infos