from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.config import DEFAULT_CHECKPOINT, DEFAULT_DISEASE_INFO, IMAGE_SIZE
from src.inference import build_transform, denormalize_for_cam, load_class_names, predict, preprocess_uploaded_image
from src.knowledge_base import answer_user_question, get_disease_record, load_disease_info
from src.modeling import load_hybrid_checkpoint


st.set_page_config(page_title="Leaf Disease Diagnostic Assistant", page_icon="🌿", layout="wide")


@st.cache_resource
def load_model_and_classes():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = load_class_names()
    model, checkpoint = load_hybrid_checkpoint(DEFAULT_CHECKPOINT, len(class_names), device)
    return model, checkpoint, class_names, device


def build_cam(model):
    try:
        from pytorch_grad_cam import GradCAM
        target_layers = [model.eff.conv_head]
        return GradCAM(model=model, target_layers=target_layers)
    except Exception:
        return None


def render_disease_card(record: dict, prediction: str, confidence: float):
    st.subheader("Disease Information")
    st.markdown(f"**Predicted Disease:** {record['display_name']}")
    st.markdown(f"**Crop:** {record['crop']}")
    st.markdown(f"**Confidence:** {confidence:.2f}%")
    st.markdown(f"**Risk Level:** {record['risk_level']}")
    st.markdown(f"**Symptoms:** {record['symptoms']}")
    st.markdown(f"**Possible Cause:** {record['causes']}")
    st.markdown(f"**Prevention:** {record['prevention']}")
    st.markdown(f"**Treatment Guidance:** {record['treatment']}")
    st.markdown(f"**When to Seek Help:** {record['when_to_seek_help']}")


def main():
    st.title("🌿 Leaf Disease Diagnostic Assistant")
    st.caption(
        "Upload a leaf image to get disease prediction, confidence score, Grad-CAM visualization, and crop guidance."
    )

    missing = []
    if not DEFAULT_CHECKPOINT.exists():
        missing.append(str(DEFAULT_CHECKPOINT))

    if missing:
        st.error(
            "Required artifact files are missing. Please place your Kaggle-trained model files in the app artifacts folder."
        )
        st.code("\n".join(missing))
        st.stop()

    disease_info = load_disease_info(DEFAULT_DISEASE_INFO)
    model, checkpoint, class_names, device = load_model_and_classes()
    transform = build_transform()

    with st.sidebar:
        st.header("Model Details")
        st.write(f"Checkpoint: `{DEFAULT_CHECKPOINT.name}`")
        st.write(f"Classes: **{len(class_names)}**")
        st.write(f"Device: **{device}**")
        if "best_val_macro_f1" in checkpoint:
            st.write(f"Best Val Macro F1: **{checkpoint['best_val_macro_f1']:.4f}**")
        st.info(
            "This is a research prototype. Use outputs as decision support and validate important cases with domain experts."
        )

    uploaded_file = st.file_uploader(
        "Upload a leaf image",
        type=["jpg", "jpeg", "png"],
        help="Use a clear close-up leaf image for best results.",
    )

    if uploaded_file is None:
        st.markdown(
            """
            ### What this app does
            - Predicts the most likely leaf disease
            - Shows confidence and top-5 predictions
            - Visualizes Grad-CAM attention
            - Explains symptoms, causes, prevention, and treatment
            - Lets the user ask disease-related questions
            """
        )
        return

    rgb_image, input_tensor = preprocess_uploaded_image(uploaded_file, transform, device)
    results = predict(model, input_tensor, class_names)
    prediction = results["predicted_class"]
    confidence = results["confidence_percent"]

    record = get_disease_record(disease_info, prediction)

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Uploaded Leaf Image")
        st.image(rgb_image, use_container_width=True)
        st.success(f"Prediction: **{prediction}**")
        st.write(f"Confidence: **{confidence:.2f}%**")

        top_df = pd.DataFrame(results["top_predictions"])
        st.subheader("Top-5 Predictions")
        st.dataframe(top_df, use_container_width=True, hide_index=True)

    with right:
        render_disease_card(record, prediction, confidence)

    st.subheader("Grad-CAM Explanation")
    try:
        from pytorch_grad_cam.utils.image import show_cam_on_image

        cam = build_cam(model)
        if cam is None:
            st.warning("Grad-CAM dependency is not available in the current environment.")
        else:
            rgb_float = denormalize_for_cam(rgb_image)
            grayscale_cam = cam(input_tensor=input_tensor)[0]
            overlay = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(rgb_image, caption="Original Image", use_container_width=True)
            with c2:
                st.image(grayscale_cam, caption=f"Grad-CAM Heatmap ({IMAGE_SIZE}x{IMAGE_SIZE})", use_container_width=True, clamp=True)
            with c3:
                st.image(overlay, caption=f"Overlay: {prediction}", use_container_width=True)
    except Exception as exc:
        st.warning(f"Grad-CAM could not be rendered: {exc}")

    st.subheader("Ask the Leaf Assistant")
    st.write("Ask about symptoms, causes, prevention, treatment, or severity for the predicted disease.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    question = st.chat_input("Ask something about this leaf disease...")
    if question:
        answer = answer_user_question(question, record, prediction, confidence)
        st.session_state.chat_history.append(("user", question))
        st.session_state.chat_history.append(("assistant", answer))

    for role, content in st.session_state.chat_history:
        with st.chat_message(role):
            st.write(content)

    st.subheader("Export Summary")
    summary = {
        "predicted_class": prediction,
        "confidence_percent": round(confidence, 4),
        "top5": results["top_predictions"],
        "disease_info": record,
    }
    st.download_button(
        "Download Prediction Summary (JSON)",
        data=pd.Series(summary).to_json(indent=2),
        file_name="leaf_prediction_summary.json",
        mime="application/json",
    )


if __name__ == "__main__":
    main()
