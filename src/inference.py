from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from .config import DEFAULT_CLASS_JSON, DEFAULT_TRAIN_MANIFEST, IMAGE_SIZE, MEAN, STD, TOP_K


def build_transform() -> A.Compose:
    return A.Compose(
        [
            A.Resize(IMAGE_SIZE, IMAGE_SIZE),
            A.Normalize(mean=MEAN, std=STD),
            ToTensorV2(),
        ]
    )


def load_class_names(class_json_path: Path = DEFAULT_CLASS_JSON, train_manifest_path: Path = DEFAULT_TRAIN_MANIFEST) -> list[str]:
    if class_json_path.exists():
        return json.loads(class_json_path.read_text(encoding="utf-8"))
    if train_manifest_path.exists():
        train_df = pd.read_csv(train_manifest_path)
        return sorted(train_df["canonical_class"].unique().tolist())
    raise FileNotFoundError(
        "Could not find class names. Place class_names.json or train_manifest.csv inside the artifacts folder."
    )


def preprocess_uploaded_image(uploaded_file, transform: A.Compose, device: torch.device) -> tuple[np.ndarray, torch.Tensor]:
    pil_image = Image.open(uploaded_file).convert("RGB")
    rgb = np.array(pil_image)
    tensor = transform(image=rgb)["image"].unsqueeze(0).to(device)
    return rgb, tensor


def predict(model: torch.nn.Module, input_tensor: torch.Tensor, class_names: list[str], top_k: int = TOP_K) -> dict[str, Any]:
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

    top_indices = np.argsort(probs)[::-1][:top_k]
    pred_idx = int(top_indices[0])

    return {
        "predicted_index": pred_idx,
        "predicted_class": class_names[pred_idx],
        "confidence_percent": float(probs[pred_idx] * 100.0),
        "top_predictions": [
            {
                "rank": i + 1,
                "class_name": class_names[idx],
                "confidence_percent": float(probs[idx] * 100.0),
            }
            for i, idx in enumerate(top_indices)
        ],
        "probabilities": probs,
    }


def denormalize_for_cam(rgb_image: np.ndarray) -> np.ndarray:
    resized = cv2.resize(rgb_image, (IMAGE_SIZE, IMAGE_SIZE))
    return resized.astype(np.float32) / 255.0
