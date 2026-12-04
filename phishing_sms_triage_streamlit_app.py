#!/usr/bin/env python3
"""
demo — Phishing / spam triage (Streamlit Community Cloud)

Simple UI over the base (unfinetuned) DistilBERT predict path.
Safety: human review required; confidence is NOT proof of phishing.
"""

import streamlit as st
import torch
import torch.nn.functional as F
import transformers

st.write("Transformers:", transformers.__version__)
st.write("PyTorch:", torch.__version__)

try:
    from transformers.models.distilbert.modeling_distilbert import (
        DistilBertForSequenceClassification,
    )
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
except Exception as error:
    st.exception(error)
    st.stop()

MODEL_NAME = "RachelYANG/phishing_finetuned_toy2"


DEMO_TEXTS = [
    "URGENT! You have won a $1000 prize. Call 09061701461 now to claim.",
    "Ok lar... Joking wif u oni...",
    "FreeMsg: Reply YES to subscribe to our weekly ringtone service. Std rates apply.",
]


@st.cache_resource
def load_model():
    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.to(device)
    model.eval()
    return tokenizer, model


def predict(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = F.softmax(logits, dim=-1)[0]
    pred_id = int(torch.argmax(probs).item())
    label = "Phishing" if pred_id == 1 else "Legit"
    confidence = float(probs[pred_id].item())
    return label, confidence


def main():
    st.set_page_config(page_title="demo — Phishing / spam triage", layout="centered")
    st.title("demo — Phishing / spam triage")
    st.caption("Fine-tuned DistilBERT. CPU. Human review required.")

    examples = ["(type your own)"] + DEMO_TEXTS
    pick = st.selectbox("Example message", examples)
    default = "" if pick.startswith("(type") else pick
    text = st.text_area("Message", value=default, height=120)

    if st.button("Classify", type="primary"):
        if not text.strip():
            st.warning("Enter a message first.")
            return
        with st.spinner("Loading model / classifying…"):
            tokenizer, model = load_model()
            label, conf = predict(text.strip(), tokenizer, model)
        st.subheader("Result")
        st.write(f"**Label:** {label}")
        st.write(f"**Confidence:** {conf:.4f}")
        st.info(
            "Fine-tuned on a small sms_spam dataset subset. "
            "For classroom demonstration only; human review required."
        )


if __name__ == "__main__":
    main()
