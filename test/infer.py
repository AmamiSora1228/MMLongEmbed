#!/usr/bin/env python3

import base64
import io
import os
import numpy as np
from typing import Literal
from openai import OpenAI
from openai._types import NOT_GIVEN, NotGiven
from openai.types.create_embedding_response import CreateEmbeddingResponse
from PIL import Image


def create_chat_embeddings(
    client: OpenAI,
    messages: list,
    model: str,
    encoding_format: Literal["base64", "float"] = "float",
    continue_final_message: bool = False,
    add_special_tokens: bool = False,
) -> CreateEmbeddingResponse:
    return client.post(
        "/embeddings",
        cast_to=CreateEmbeddingResponse,
        body={
            "messages": messages,
            "model": model,
            "encoding_format": encoding_format,
            "continue_final_message": continue_final_message,
            "add_special_tokens": add_special_tokens,
        },
    )


def encode_image(image_path: str) -> str:
    """Convert image to base64"""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def main():
    # Initialize client
    client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")
    model = client.models.list().data[0].id
    print(f"✅ Connected to model: {model}\n")

    default_instruction = "Represent the user's input."
    
    response = create_chat_embeddings(
        client,
        messages=[
            {
                "role": "system",
                "content": [{"type": "text", "text": default_instruction}],
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": "A woman playing with her dog on a beach at sunset."}],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": ""}],
            },
        ],
        model=model,
        continue_final_message=True,  # Key parameter
        add_special_tokens=True,
    )
    
    embedding = response.data[0].embedding
    print(f"Dimension: {len(embedding)}")
    print(f"First 10 values: {embedding[:10]}\n")

    # ========== 2. Pure Image Embedding ==========
    print("🖼️  Test 2: Pure Image")
    
    image_path = "/nvme1/sora/lab/embedding/longvlm2vec/data/vlm2vec_eval/image-tasks/ObjectNet/image_s0000052.jpg"  # Replace with your image path
    
    if not os.path.exists(image_path):
        print(f"⚠️  Image {image_path} not found, skipping\n")
    else:
        image_url = f"data:image/jpeg;base64,{encode_image(image_path)}"
        
        response = create_chat_embeddings(
            client,
            messages=[
                {
                    "role": "system",
                    "content": [{"type": "text", "text": default_instruction}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": ""},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": ""}],
                },
            ],
            model=model,
            continue_final_message=True,
            add_special_tokens=True,
        )
        
        embedding = response.data[0].embedding
        print(f"Dimension: {len(embedding)}")
        print(f"First 10 values: {embedding[:10]}\n")

    # ========== 3. Image-Text Mixed Embedding ==========
    print("🖼️ + 📄 Test 3: Image-Text Mixed")
    
    if os.path.exists(image_path):
        image_url = f"data:image/jpeg;base64,{encode_image(image_path)}"
        
        response = create_chat_embeddings(
            client,
            messages=[
                {
                    "role": "system",
                    "content": [{"type": "text", "text": default_instruction}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": "A woman shares a joyful moment with her golden retriever."},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": ""}],
                },
            ],
            model=model,
            continue_final_message=True,
            add_special_tokens=True,
        )
        
        embedding = response.data[0].embedding
        print(f"Dimension: {len(embedding)}")
        print(f"First 10 values: {embedding[:10]}\n")

    # ========== 4. Similarity Calculation ==========
    print("🔍 Test 4: Image-Text Similarity Calculation")
    
    # Get embeddings for two texts
    texts = [
        "A woman playing with her dog on a beach.",
        "A man playing football in the park.",
    ]
    
    embeddings = []
    for text in texts:
        response = create_chat_embeddings(
            client,
            messages=[
                {"role": "system", "content": [{"type": "text", "text": default_instruction}]},
                {"role": "user", "content": [{"type": "text", "text": text}]},
                {"role": "assistant", "content": [{"type": "text", "text": ""}]},
            ],
            model=model,
            continue_final_message=True,
            add_special_tokens=True,
        )
        embeddings.append(response.data[0].embedding)
    
    # Calculate cosine similarity
    def cosine_similarity(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    
    sim = cosine_similarity(embeddings[0], embeddings[1])
    print(f"Text 1 vs Text 2 similarity: {sim:.4f}")
    print("\n✅ All tests completed!")


if __name__ == "__main__":
    main()