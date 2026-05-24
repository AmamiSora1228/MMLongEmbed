import torch
import torch.nn.functional as F
import logging

from typing import List, Dict, Any

from transformers import AutoModel

import cv2
import numpy as np
from PIL import Image


logger = logging.getLogger(__name__)


class MMEmbedder():

    def __init__(
        self,
        model_name_or_path: str = None,
        gpu_id: str = "0",
        default_instruction: str = "",
        video_num_frames: int = 8,
        **kwargs
    ):

        self.gpu_id = str(gpu_id)
        self.default_instruction = default_instruction
        self.video_num_frames = video_num_frames

        if torch.cuda.is_available():

            target_device = (
                f"cuda:{self.gpu_id}"
                if self.gpu_id.isdigit()
                else "cuda"
            )

        else:

            target_device = "cpu"

        torch_dtype = kwargs.pop(
            "torch_dtype",
            torch.bfloat16
        )

        trust_remote_code = kwargs.pop(
            "trust_remote_code",
            True
        )

        device_map = kwargs.pop(
            "device_map",
            None
        )

        if device_map is None:
            device_map = target_device

        self.model = AutoModel.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
            device_map=device_map,
            **kwargs
        )

        self.device = next(
            self.model.parameters()
        ).device
        
        self.model.eval()

        print(
            f"Model successfully loaded. "
            f"Expected device_map: {device_map}, "
            f"Actual first param device: {self.device}"
        )

        try:

            import inspect

            print(
                "MM-Embed encode signature:",
                inspect.signature(self.model.encode)
            )

        except Exception:
            pass

    def load_image(self, image_input):
        """
        Supported input types:
        - PIL.Image
        - image path (str)
        - numpy array
        """

        if image_input is None:
            return None

        if isinstance(image_input, Image.Image):

            return image_input.convert("RGB")

        if isinstance(image_input, np.ndarray):

            return Image.fromarray(
                image_input
            ).convert("RGB")

        if isinstance(image_input, str):

            return Image.open(
                image_input
            ).convert("RGB")

        raise ValueError(
            f"Unsupported image input type: {type(image_input)}"
        )

    def extract_video_frames(
        self,
        video_path,
        num_frames=8
    ):
        """
        Uniform frame sampling.
        Returns a list of PIL.Image.
        """

        cap = cv2.VideoCapture(video_path)

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:

            cap.release()

            raise ValueError(
                f"Cannot read video: {video_path}"
            )

        frame_indices = np.linspace(
            0,
            total_frames - 1,
            num_frames,
            dtype=int
        )

        frames = []

        for idx in frame_indices:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                idx
            )

            success, frame = cap.read()

            if not success:
                continue

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frame = Image.fromarray(frame)

            frames.append(frame)

        cap.release()

        if len(frames) == 0:

            raise ValueError(
                f"No frames extracted from {video_path}"
            )

        return frames

    def build_instruction_text(
        self,
        instruction,
        text
    ):
        """
        MM-Embed official recommendation:
        query requires an instruction prefix.
        """

        if instruction:

            return f"{instruction}\n{text}".strip()

        return text.strip()

    def process(
        self,
        inputs: List[Dict[str, Any]],
        normalize: bool = True,
        max_length: int = 4096,
        **kwargs
    ):

        results = [None] * len(inputs)

        with torch.no_grad():

            for idx, ele in enumerate(inputs):

                try:

                    content_list = ele.get(
                        "content_list",
                        []
                    )

                    instruction = ele.get(
                        "instruction",
                        self.default_instruction
                    )

                    texts = []
                    images = []
                    videos = []

                    for item in content_list:

                        item_type = item.get("type")

                        # =========================
                        # TEXT
                        # =========================

                        if item_type == "text":

                            texts.append(
                                item.get("text", "")
                            )

                        # =========================
                        # IMAGE
                        # =========================

                        elif item_type == "image":

                            image_data = item.get(
                                "image",
                                item.get("image_url")
                            )

                            if image_data is not None:

                                images.append(
                                    image_data
                                )

                        # =========================
                        # VIDEO
                        # =========================

                        elif item_type == "video":

                            video_data = item.get(
                                "video",
                                item.get("video_url")
                            )

                            if video_data is not None:

                                videos.append(
                                    video_data
                                )

                    joined_text = "\n".join(
                        texts
                    ).strip()

                    final_text = self.build_instruction_text(
                        instruction,
                        joined_text
                    )

                    if final_text == "":
                        final_text = " "

                    # ==========================================
                    # VIDEO
                    # ==========================================

                    if len(videos) > 0:

                        video_path = videos[0]

                        frames = self.extract_video_frames(
                            video_path,
                            num_frames=self.video_num_frames
                        )

                        frame_inputs = []

                        for frame in frames:

                            sample = {
                                "image": frame
                            }

                            if final_text:
                                sample["text"] = final_text

                            frame_inputs.append(
                                sample
                            )

                        outputs = self.model.encode(
                            frame_inputs,
                            is_query=bool(instruction),
                            instruction=instruction if instruction else None,
                            max_length=max_length
                        )

                        frame_embs = outputs["hidden_states"]

                        if not torch.is_tensor(frame_embs):

                            frame_embs = torch.as_tensor(
                                frame_embs
                            )

                        frame_embs = frame_embs.to(
                            self.device
                        )

                        video_emb = F.normalize(
                            frame_embs,
                            dim=-1
                        ).mean(dim=0)

                        video_emb = F.normalize(
                            video_emb,
                            dim=-1
                        )

                        results[idx] = video_emb

                    # ==========================================
                    # IMAGE + TEXT
                    # ==========================================

                    elif len(images) > 0:

                        image = self.load_image(
                            images[0]
                        )

                        sample = {
                            "image": image
                        }

                        if final_text:
                            sample["text"] = final_text

                        outputs = self.model.encode(
                            [sample],
                            is_query=bool(instruction),
                            instruction=instruction if instruction else None,
                            max_length=max_length
                        )

                        emb = outputs["hidden_states"][0]

                        if not torch.is_tensor(emb):

                            emb = torch.as_tensor(
                                emb
                            )

                        emb = emb.to(self.device)

                        results[idx] = emb

                    # ==========================================
                    # TEXT ONLY
                    # ==========================================

                    else:

                        sample = {
                            "text": final_text
                        }

                        outputs = self.model.encode(
                            [sample],
                            is_query=bool(instruction),
                            instruction=instruction if instruction else None,
                            max_length=max_length
                        )

                        emb = outputs["hidden_states"][0]

                        if not torch.is_tensor(emb):

                            emb = torch.as_tensor(
                                emb
                            )

                        emb = emb.to(self.device)

                        results[idx] = emb

                except Exception as e:

                    logger.exception(
                        f"Failed processing sample idx={idx}: {e}"
                    )

                    raise e

        embeddings = torch.stack(
            results,
            dim=0
        )

        if normalize:

            embeddings = F.normalize(
                embeddings,
                p=2,
                dim=-1
            )

        return embeddings