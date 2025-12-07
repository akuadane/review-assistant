import numpy as np
import joblib
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# TF-IDF Logistic Regression model
model_tdidf_lg_orientation = joblib.load('../../models/tfidf_lr_orientation3.joblib')

# XLM-RoBERTa model for orientation prediction
XLM_ROBERTA_MODEL_PATH = '../frontend/xlm_roberta_base_orientation3/checkpoint-120'
xlm_roberta_tokenizer = AutoTokenizer.from_pretrained(XLM_ROBERTA_MODEL_PATH)
xlm_roberta_model = AutoModelForSequenceClassification.from_pretrained(XLM_ROBERTA_MODEL_PATH)
xlm_roberta_model.eval()  # Set to evaluation mode

# Class labels mapping (index -> orientation label)
CLASS_LABELS = [-1, 0, 1]


def predict_orientation(text: str, confidence: int) -> tuple[int, np.ndarray]:
    """
    Predict orientation using TF-IDF Logistic Regression model.
    
    Args:
        text: The review text
        confidence: Confidence score (1-5)
    
    Returns:
        Tuple of (predicted_label, probabilities)
    """
    TEXT_COL = "text_full"
    NUM_COLS = ["confidence"]
    data = pd.DataFrame([{TEXT_COL: text, NUM_COLS[0]: confidence}], columns=[TEXT_COL] + NUM_COLS)
    probabilities = model_tdidf_lg_orientation.predict_proba(data)
    label = np.argmax(probabilities)
    return CLASS_LABELS[label], probabilities[0]


def predict_orientation_xlm_roberta(text: str, confidence: int = None) -> tuple[int, np.ndarray]:
    """
    Predict orientation using XLM-RoBERTa transformer model.
    
    Args:
        text: The review text
        confidence: Confidence score (optional, not used by this model but kept for API consistency)
    
    Returns:
        Tuple of (predicted_label, probabilities)
        - predicted_label: One of -1 (Negative), 0 (Neutral), 1 (Positive)
        - probabilities: Array of probabilities for each class [P(-1), P(0), P(1)]
    """
    # Tokenize input text
    inputs = xlm_roberta_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True
    )
    
    # Run inference without gradient computation
    with torch.no_grad():
        outputs = xlm_roberta_model(**inputs)
        logits = outputs.logits
    
    # Convert logits to probabilities using softmax
    probabilities = torch.softmax(logits, dim=-1).squeeze().numpy()
    
    # Get predicted class index and map to label
    predicted_idx = np.argmax(probabilities)
    predicted_label = CLASS_LABELS[predicted_idx]
    
    return predicted_label, probabilities
