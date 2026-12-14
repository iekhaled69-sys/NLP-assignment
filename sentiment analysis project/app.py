import os
import json
import pickle

import numpy as np
import streamlit as st
import torch
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="💬",
    layout="centered",
)

BASE_PATH = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource
def load_everything():
    with open(os.path.join(BASE_PATH, "label_encoder.pkl"), "rb") as f:
        label_encoder = pickle.load(f)

    with open(os.path.join(BASE_PATH, "tokenizer.pkl"), "rb") as f:
        lstm_tokenizer = pickle.load(f)

    with open(os.path.join(BASE_PATH, "model_config.json"), "r") as f:
        config = json.load(f)

    lstm_model = load_model(os.path.join(BASE_PATH, "bilstm_model.keras"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bert_dir = os.path.join(BASE_PATH, "distilbert_sentiment_model")
    bert_tokenizer = AutoTokenizer.from_pretrained(bert_dir)
    bert_model = (
        AutoModelForSequenceClassification.from_pretrained(bert_dir)
        .to(device)
        .eval()
    )

    return (label_encoder, lstm_tokenizer, config,
            lstm_model, device, bert_tokenizer, bert_model)


(label_encoder, lstm_tokenizer, config,
 lstm_model, device, bert_tokenizer, bert_model) = load_everything()

st.title("💬 Sentiment Analysis App")
st.write("Analyze the sentiment of your text using Deep Learning.")

model_choice = st.selectbox("Choose Model", ["BiLSTM", "DistilBERT"])

user_text = st.text_area(
    "Enter your tweet:",
    placeholder="Write your tweet here...",
)

if st.button("Predict Sentiment"):
    if not user_text.strip():
        st.warning("Please enter some text.")
    else:
        if model_choice == "BiLSTM":
            sequence = lstm_tokenizer.texts_to_sequences([user_text])
            padded = pad_sequences(
                sequence,
                maxlen=config["max_len"],
                padding="post",
                truncating="post",
            )
            probabilities = lstm_model.predict(padded, verbose=0)[0]
        else:
            inputs = bert_tokenizer(
                user_text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=128,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = bert_model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=1)[0].cpu().numpy()

        predicted_index = int(np.argmax(probabilities))
        predicted_label = label_encoder.inverse_transform([predicted_index])[0]
        confidence = float(probabilities[predicted_index])

        st.success(f"Predicted Sentiment: {predicted_label}")
        st.metric("Confidence", f"{confidence * 100:.2f}%")

        st.subheader("Class Probabilities")
        for index, label in enumerate(label_encoder.classes_):
            st.write(f"{label}: {probabilities[index] * 100:.2f}%")
            st.progress(float(probabilities[index]))