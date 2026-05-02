import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import pickle

# Define a sample text corpus
data = """The quick brown fox jumps over the lazy dog. The dog barks loudly. The fox runs away fast. The quick brown fox is very clever."""

print("Original Data:")
print(data)

# 1. Tokenization
tokenizer = Tokenizer()
tokenizer.fit_on_texts([data])
word_index = tokenizer.word_index
total_words = len(word_index) + 1

print(f"Total unique words: {total_words}")
print(f"Word Index (first 10): {list(word_index.items())[:10]}")

# Convert text data to sequences of integers
input_sequences = []
for line in data.split('\n'):
    token_list = tokenizer.texts_to_sequences([line])[0]
    for i in range(1, len(token_list)):
        n_gram_sequence = token_list[:i+1]
        input_sequences.append(n_gram_sequence)

print(f"Total input sequences: {len(input_sequences)}")
print(f"Example input sequence: {input_sequences[0]}") # e.g., [1, 2]

# Pad sequences to ensure uniform length
max_sequence_len = max([len(x) for x in input_sequences])
padded_sequences = pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre')

print(f"Maximum sequence length: {max_sequence_len}")
print(f"Padded sequences shape: {padded_sequences.shape}")
print(f"Example padded sequence: {padded_sequences[0]}")

# Split into features (X) and labels (y)
X, y = padded_sequences[:, :-1], padded_sequences[:, -1]

# Convert y to one-hot encoding for categorical crossentropy loss
y = tf.keras.utils.to_categorical(y, num_classes=total_words)

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

# Define the LSTM model
model = Sequential()
model.add(Embedding(total_words, 100, input_length=max_sequence_len - 1))
model.add(LSTM(150))
model.add(Dense(total_words, activation='softmax'))

# Compile the model
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Display model summary
model.summary()

# Train the model
history = model.fit(X, y, epochs=50, verbose=1)

print("\nModel training complete.")

# Save the model
model.save('lstm_model.h5')

# Save tokenizer
with open('tokenizer.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)

# Save max_sequence_len
with open('max_seq_len.pkl', 'wb') as f:
    pickle.dump(max_sequence_len, f)

print("Model and tokenizer saved.")