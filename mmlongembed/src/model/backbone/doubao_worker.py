import os
import copy
import time
import base64
import requests
import logging
import torch
import torch.nn.functional as F
from PIL import Image
from io import BytesIO
from typing import List, Dict, Any
from .base import BaseModelWorker

logger = logging.getLogger(__name__)

class DoubaoAPIWorker(BaseModelWorker):
    def deploy(self, **kwargs):
        """
        For API-based models, no actual GPU loading is needed.
        This method initializes API-related configuration.
        """
        # Prefer reading from environment variable or kwargs to avoid hardcoding
        self.api_key = kwargs.get("api_key") or os.environ.get("ARK_API_KEY", "ark-8db9de42-d760-4762-af02-d8b33a5564e0-f58e1")
        if not self.api_key:
            logger.warning("ARK_API_KEY is not set. Please ensure it is provided before calling get_embeddings.")

        # Use model_name_or_path as the API model version name
        self.api_model_name = getattr(self, "model_name_or_path", "doubao-embedding-vision-250615")
        self.api_endpoint = "https://ark.cn-beijing.volces.com/api/v3/embeddings/multimodal"

        self.session = requests.Session()

        # Set a flag indicating the API is initialized
        self.model = "api_initialized"
        self.device = "api"

        return self

    def _image_to_base64_url(self, image_data: Any) -> str:
        """
        Internal helper: convert local path or PIL image to standard JPEG Base64 URL format.
        Automatically handles abnormally sized images (e.g., 1x1 placeholders).
        """
        # 1. Parse source
        if isinstance(image_data, str):
            if image_data.startswith(("http://", "https://", "data:image")):
                return image_data
            
            if not os.path.exists(image_data):
                raise FileNotFoundError(f"Image file not found: {image_data}")
            img = Image.open(image_data)
            
        elif isinstance(image_data, Image.Image):
            img = image_data
            
        else:
            raise ValueError(f"Unsupported image format: {type(image_data)}")

        # 2. Standardize format, clean up and fix dimensions
        try:
            # Size check: Volcengine API requires minimum 14 pixels
            width, height = img.size
            min_dim = 14
            if width < min_dim or height < min_dim:
                new_width = max(min_dim, width)
                new_height = max(min_dim, height)
                # Use NEAREST interpolation — fastest and lossless for upscaling 1x1 solid color
                img = img.resize((new_width, new_height), Image.Resampling.NEAREST)
                # logger.info(f"Auto-resized tiny image from {width}x{height} to {new_width}x{new_height} to satisfy API limits.")

            buffered = BytesIO()
            if img.mode != "RGB":
                img = img.convert("RGB")
            
            img.save(buffered, format="JPEG")
            encoded = base64.b64encode(buffered.getvalue()).decode('utf-8')
            return f"data:image/jpeg;base64,{encoded}"
        except Exception as e:
            logger.error(f"Error encoding image to JPEG base64: {e}")
            raise RuntimeError(f"Image conversion failed: {e}")

    def format_api_input(self, ele: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Internal helper: convert raw inputs format to Volcengine API input format.
        Automatically filters empty text nodes to prevent MissingParameter 400 errors.
        """
        content = list(copy.deepcopy(ele.get('content_list', [])))
        api_input = []
        
        for item in content:
            item_type = item.get("type")
            if item_type == "text":
                text_val = item.get("text")
                # Core fix: only append text if it exists and is not empty after stripping
                if text_val is not None and str(text_val).strip() != "":
                    api_input.append({
                        "type": "text", 
                        "text": str(text_val)
                    })
            elif item_type == "image":
                # Support both key names for backward compatibility
                img_data = item.get("image") or item.get("image_url") 
                if img_data:
                    img_url = self._image_to_base64_url(img_data)
                    api_input.append({
                        "type": "image_url",
                        "image_url": {
                            "url": img_url
                        }
                    })
        
        # Append instruction as text (also with non-empty check)
        instruction = ele.get('instruction')
        if instruction is not None and str(instruction).strip() != "":
            api_input.append({
                "type": "text", 
                "text": str(instruction)
            })
            
        return api_input

    def get_embeddings(self, inputs: List[Dict[str, Any]], normalize: bool = True, **kwargs):
        """
        Call the Volcengine multimodal Embedding API via HTTP.
        Handles input format conversion, Base64 encoding, and final vector normalization.
        """
        if self.model is None:
            raise RuntimeError("API config not deployed. Call .deploy() first.")
            
        if not self.api_key:
            raise ValueError("ARK_API_KEY is missing. Cannot make API request.")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        all_embeddings = []

        for ele in inputs:
            api_input = self.format_api_input(ele)
            
            payload = {
                "model": self.api_model_name,
                "input": api_input
            }
            payload.update(kwargs)

            # Up to 6 retries
            max_retries = 6
            for attempt in range(max_retries):
                try:
                    # Change 1: use self.session.post instead of requests.post
                    response = self.session.post(self.api_endpoint, headers=headers, json=payload, timeout=120)
                    
                    # Change 2: intercept 429 (rate limit) and 500+ (server errors), trigger retry
                    if response.status_code == 429 or response.status_code >= 500:
                        sleep_time = 2 ** (attempt + 1)
                        logger.warning(f"API fluctuation (HTTP {response.status_code}). Waiting {sleep_time}s before retry (attempt {attempt+1}/{max_retries})...")
                        time.sleep(sleep_time)
                        continue 
                        
                    # For 400-level client errors, raise immediately since retrying won't help
                    if not response.ok:
                        error_msg = f"HTTP {response.status_code} - API Error Info: {response.text}"
                        logger.error(error_msg)
                        raise RuntimeError(error_msg)

                    response_data = response.json()
                    
                    if "data" in response_data:
                        data_obj = response_data["data"]
                        if isinstance(data_obj, list) and len(data_obj) > 0:
                            all_embeddings.append(data_obj[0]["embedding"])
                        elif isinstance(data_obj, dict) and "embedding" in data_obj:
                            all_embeddings.append(data_obj["embedding"])
                        else:
                            raise RuntimeError(f"Failed to parse Embedding, unknown data structure: {response_data}")
                    else:
                        raise RuntimeError(f"Abnormal API response structure: {response_data}")
                    
                    # Successfully fetched data, exit retry loop
                    break 

                # 3. Also catch RequestException and RuntimeError to prevent Worker from crashing
                except (requests.exceptions.RequestException, RuntimeError) as e:
                    logger.error(f"Request exception (attempt {attempt+1}): {e}")
                    if attempt == max_retries - 1:
                        logger.critical("Max retries reached, giving up on current batch.")
                        # Return empty vector or re-raise for upstream handling
                        raise e
                    # Exponential backoff for network errors as well
                    time.sleep(2 ** (attempt + 1))

        # 2. Normalize with L2 via torch if enabled, then convert back to list
        if normalize and all_embeddings:
            embeddings_tensor = torch.tensor(all_embeddings, dtype=torch.float32)
            embeddings_tensor = F.normalize(embeddings_tensor, p=2, dim=-1)
            all_embeddings = embeddings_tensor.cpu().tolist()

        return all_embeddings