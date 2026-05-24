import torch
import torch.nn.functional as F
import logging
from typing import Optional, List, Dict, Any
from transformers import AutoModel
from transformers.utils.versions import require_version

import cv2
import numpy as np
from PIL import Image

require_version(
    "transformers<4.52.0",
    "The remote code has some issues with transformers>=4.52.0, please downgrade: pip install transformers==4.51.3"
)

logger = logging.getLogger(__name__)


class GmeEmbedder():
    def __init__(
        self,
        model_name_or_path: str = "Alibaba-NLP/gme-Qwen2-VL-7B-Instruct",
        gpu_id: str = "0",
        default_instruction: str = "",
        video_num_frames: int = 8,
        **kwargs
    ):
        self.max_length = kwargs.pop('max_length', 32768)
        self.gpu_id = str(gpu_id)
        self.default_instruction = default_instruction
        self.video_num_frames = video_num_frames

        if torch.cuda.is_available():
            target_device = f"cuda:{self.gpu_id}" if self.gpu_id.isdigit() else "cuda"
        else:
            target_device = "cpu"

        torch_dtype = kwargs.pop("torch_dtype", torch.float16)
        trust_remote_code = kwargs.pop("trust_remote_code", True)

        device_map = kwargs.pop("device_map", None)
        if device_map is None:
            device_map = target_device

        self.model = AutoModel.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
            device_map="auto",
            **kwargs
        )

        self.device = next(self.model.parameters()).device
        self.model.max_length = self.max_length
        self.model.eval()

        print(
            f"Model successfully loaded. "
            f"Expected device_map: {device_map}, "
            f"Actual first param device: {self.device}"
        )

    def extract_video_frames(self, video_path, num_frames=8):
        """
        Uniform frame sampling.
        Returns a list of PIL.Image.
        """
        cap = cv2.VideoCapture(video_path)

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= 0:
            cap.release()
            raise ValueError(f"Cannot read video: {video_path}")

        frame_indices = np.linspace(
            0,
            total_frames - 1,
            num_frames,
            dtype=int
        )

        frames = []

        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            success, frame = cap.read()

            if not success:
                continue

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = Image.fromarray(frame)

            frames.append(frame)

        cap.release()

        if len(frames) == 0:
            raise ValueError(f"No frames extracted from {video_path}")

        return frames

    def process(
        self,
        inputs: List[Dict[str, Any]],
        normalize: bool = True,
        **kwargs
    ) -> Any:

        results = [None] * len(inputs)

        with torch.no_grad():

            for idx, ele in enumerate(inputs):

                content_list = ele.get('content_list', [])
                instruction = ele.get(
                    'instruction',
                    self.default_instruction
                )

                texts = []
                images = []
                videos = []

                for item in content_list:

                    item_type = item.get("type")

                    if item_type == "text":
                        texts.append(item.get("text", ""))

                    elif item_type == "image":
                        images.append(
                            item.get("image", item.get("image_url"))
                        )

                    elif item_type == "video":
                        videos.append(
                            item.get("video", item.get("video_url"))
                        )

                joined_text = "\n".join(texts).strip()

                if instruction:
                    final_text = f"{instruction}\n{joined_text}"
                else:
                    final_text = joined_text

                # =========================
                # VIDEO
                # =========================
                if len(videos) > 0:

                    video_path = videos[0]

                    frames = self.extract_video_frames(
                        video_path,
                        num_frames=self.video_num_frames
                    )

                    # text + video
                    if final_text:

                        frame_embs = self.model.get_fused_embeddings(
                            texts=[final_text] * len(frames),
                            images=frames,
                            batch_size=1,
                            num_workers=0
                        )

                    # video only
                    else:

                        frame_embs = self.model.get_image_embeddings(
                            images=frames,
                            is_query=bool(instruction),
                            batch_size=1,
                            num_workers=0
                        )

                    if not torch.is_tensor(frame_embs):
                        frame_embs = torch.as_tensor(frame_embs)

                    video_emb = F.normalize(frame_embs, dim=-1).mean(dim=0)
                    video_emb = F.normalize(video_emb, dim=-1)

                    results[idx] = video_emb

                # =========================
                # IMAGE + TEXT
                # =========================
                elif len(images) > 0 and final_text:

                    emb = self.model.get_fused_embeddings(
                        texts=[final_text],
                        images=[images[0]],
                        batch_size=1,
                        num_workers=0
                    )[0]

                    results[idx] = emb

                # =========================
                # IMAGE ONLY
                # =========================
                elif len(images) > 0:

                    emb = self.model.get_image_embeddings(
                        images=[images[0]],
                        is_query=bool(instruction),
                        batch_size=1,
                        num_workers=0
                    )[0]

                    results[idx] = emb

                # =========================
                # TEXT ONLY
                # =========================
                else:

                    emb = self.model.get_text_embeddings(
                        texts=[final_text]
                    )[0]

                    results[idx] = emb

        prepared = []

        for r in results:

            if not torch.is_tensor(r):
                r = torch.as_tensor(r)

            prepared.append(r.to(self.device))

        embeddings = torch.stack(prepared, dim=0)

        if normalize:
            embeddings = F.normalize(
                embeddings,
                p=2,
                dim=-1
            )

        return embeddings