# LSTM Next Word Prediction Deployment

This project deploys an LSTM-based next word prediction model using FastAPI.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Train the model:
   ```bash
   python train.py
   ```

3. Run the API:
   ```bash
   uvicorn app:app --reload
   ```

## API Usage

The API will be available at `http://localhost:8000`

### Endpoints

- `GET /`: Welcome message
- `GET /health`: Health check
- `POST /predict`: Predict next word(s)

### Prediction Request

Send a POST request to `/predict` with JSON body:

```json
{
  "seed_text": "the quick brown",
  "n_words": 3
}
```

Response:
```json
{
  "predicted_text": "the quick brown fox jumps over"
}
```

## Files

- `train.py`: Script to train and save the LSTM model
- `app.py`: FastAPI application
- `requirements.txt`: Python dependencies
- `lstm_model.h5`: Saved model (generated after training)
- `tokenizer.pkl`: Saved tokenizer (generated after training)
- `max_seq_len.pkl`: Saved max sequence length (generated after training)