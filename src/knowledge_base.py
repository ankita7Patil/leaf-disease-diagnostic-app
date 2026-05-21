from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_INFO = {
    "crop": "Unknown crop",
    "display_name": "Unknown disease",
    "symptoms": "Visible symptoms are not available in the current knowledge base entry.",
    "causes": "Cause information is not available in the current knowledge base entry.",
    "prevention": "Use clean farming practices, inspect nearby plants, and consult a local expert when needed.",
    "treatment": "Follow region-specific agronomy guidance before applying any chemical treatment.",
    "risk_level": "Unknown",
    "when_to_seek_help": "Seek expert help if symptoms spread quickly or affect many plants.",
}


def load_disease_info(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def get_disease_record(info: dict[str, Any], class_name: str) -> dict[str, Any]:
    record = info.get(class_name, {}).copy()
    merged = DEFAULT_INFO.copy()
    merged.update(record)
    if not merged.get("display_name") or merged["display_name"] == "Unknown disease":
        merged["display_name"] = class_name.replace("_", " ").title()
    return merged


def answer_user_question(question: str, disease_record: dict[str, Any], prediction: str, confidence: float) -> str:
    q = question.lower().strip()

    if any(word in q for word in ["what disease", "which disease", "name"]):
        return (
            f"The predicted disease is '{disease_record['display_name']}' "
            f"with confidence {confidence:.2f}%."
        )
    if any(word in q for word in ["symptom", "sign", "look"]):
        return f"Main symptoms: {disease_record['symptoms']}"
    if any(word in q for word in ["cause", "why", "reason", "spread"]):
        return f"Likely cause: {disease_record['causes']}"
    if any(word in q for word in ["prevent", "avoid", "protection"]):
        return f"Prevention advice: {disease_record['prevention']}"
    if any(word in q for word in ["treat", "medicine", "spray", "solution"]):
        return f"Treatment guidance: {disease_record['treatment']}"
    if any(word in q for word in ["urgent", "risk", "danger"]):
        return (
            f"Risk level: {disease_record['risk_level']}. "
            f"When to seek help: {disease_record['when_to_seek_help']}"
        )

    return (
        f"For '{disease_record['display_name']}', symptoms are: {disease_record['symptoms']} "
        f"Prevention: {disease_record['prevention']} Treatment: {disease_record['treatment']}"
    )
