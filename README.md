# Leaf Disease Diagnostic App

This project turns your trained plant leaf disease model into a real user-facing web app using Streamlit.

## Features

- Upload a leaf image from desktop or mobile
- Run prediction using your trained hybrid model
- Show:
  - predicted disease
  - confidence score
  - top-5 predictions
  - Grad-CAM visualization
  - disease information card
  - simple chat-style assistant for leaf questions

## App structure

- `app.py` — main Streamlit app
- `src/modeling.py` — hybrid model architecture
- `src/inference.py` — preprocessing and prediction
- `src/knowledge_base.py` — disease info and assistant logic
- `artifacts/` — place model and metadata here

## What you must download from Kaggle first

Place these files inside `leaf_disease_app/artifacts/`:

1. `best_model.pt`
   - Use your final hybrid checkpoint:
   - `efficientnet_b2_plus_swin_tiny_hybrid`

2. `train_manifest.csv`
   - From your Kaggle `prepare_outputs`
   - This is used to rebuild the class order if `class_names.json` is not present

Optional but recommended:

3. `class_names.json`
   - Export the exact class-name list in training order
   - If not available, the app will derive names from `train_manifest.csv`

## How to export `class_names.json` in Kaggle

Use this in Kaggle:

```python
import json
import pandas as pd
from pathlib import Path

manifest = Path('/kaggle/input/datasets/ankitasubhashpatil/pipeline/paper_pipeline/prepare_outputs/train_manifest.csv')
train_df = pd.read_csv(manifest)
class_names = sorted(train_df["canonical_class"].unique().tolist())

with open('/kaggle/working/class_names.json', 'w') as f:
    json.dump(class_names, f, indent=2)
```

Download that file and place it in `artifacts/`.

## Local run

From the `leaf_disease_app` folder:

```powershell
pip install -r requirements.txt
streamlit run app.py
```

## Suggested demo flow

1. User uploads a leaf image
2. App predicts the disease class
3. App shows confidence and top-5 predictions
4. App overlays Grad-CAM on the leaf image
5. App shows disease information and practical guidance
6. User asks questions in the assistant panel

## Deployment options

- Streamlit Community Cloud
- Hugging Face Spaces
- Render / Railway / VPS

## Important note

This app is a research prototype. Your own experiments showed strong in-domain performance but weaker cross-dataset performance on PlantDoc, so the app should be presented as a decision-support and educational tool rather than a fully field-ready medical-grade system.
