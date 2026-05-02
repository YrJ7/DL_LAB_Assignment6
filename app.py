from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import pickle

app = FastAPI(title="LSTM Next Word Prediction API", description="API for predicting next words using LSTM model")

# Load model and tokenizer
try:
    model = load_model('lstm_model.h5')
    with open('tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
    with open('max_seq_len.pkl', 'rb') as f:
        max_sequence_len = pickle.load(f)
    print("Model and tokenizer loaded successfully.")
except FileNotFoundError:
    raise HTTPException(status_code=500, detail="Model files not found. Please run train.py first.")

class PredictionRequest(BaseModel):
    seed_text: str
    n_words: int = 1

@app.post("/predict")
async def predict_next_word(request: PredictionRequest):
    """
    Predict the next word(s) given a seed text.
    """
    seed_text = request.seed_text
    n_words = request.n_words

    if n_words < 1 or n_words > 10:
        raise HTTPException(status_code=400, detail="n_words must be between 1 and 10")

    try:
        for _ in range(n_words):
            token_list = tokenizer.texts_to_sequences([seed_text])[0]
            token_list = pad_sequences([token_list], maxlen=max_sequence_len - 1, padding='pre')
            predicted_probs = model.predict(token_list, verbose=0)
            predicted_word_index = np.argmax(predicted_probs)

            output_word = ""
            for word, index in tokenizer.word_index.items():
                if index == predicted_word_index:
                    output_word = word
                    break
            seed_text += " " + output_word

        return {"predicted_text": seed_text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/")
async def root():
    return {"message": "LSTM Next Word Prediction API", "status": "running"}

@app.get("/health")
async def health():
    return {"status": "healthy"}