import numpy as np
import matplotlib.pyplot as plt
import torch
from transformers import pipeline

# STEP 1: SINGLE HEAD SELF ATTENTION

print("\n===== STEP 1: SINGLE HEAD ATTENTION =====")

# Input: 4 tokens, each with 4 features

X = np.array([
    [1.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 1.0],
    [1.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 1.0]
])

# Query, Key and Value matrices

Q = X.copy()
K = X.copy()
V = X.copy()

# Calculate attention scores

d = Q.shape[1]

scores = np.dot(Q, K.T) / np.sqrt(d)

# Row-wise Softmax

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

attention_weights = softmax(scores)

# Calculate attention output

output = np.dot(attention_weights, V)

print("\nAttention Scores:")
print(scores)

print("\nAttention Weights (4x4):")
print(attention_weights)

print("\nAttention Output:")
print(output)

print("\nRow Sums:")
print(attention_weights.sum(axis=1))

# Verify each row sums to 1

assert np.allclose(attention_weights.sum(axis=1), 1.0)

print("Verification: PASS")

#MULTI HEAD ATTENTION

print("\n===== STEP 2: MULTI HEAD ATTENTION =====")

# Two attention heads

np.random.seed(42)

head_outputs = []

for i in range(2):

    # Each head uses 2 dimensions

    Wq = np.random.rand(4, 2)
    Wk = np.random.rand(4, 2)
    Wv = np.random.rand(4, 2)

    Q_head = np.dot(X, Wq)
    K_head = np.dot(X, Wk)
    V_head = np.dot(X, Wv)

    head_scores = np.dot(Q_head, K_head.T) / np.sqrt(2)

    head_weights = softmax(head_scores)

    head_output = np.dot(head_weights, V_head)

    head_outputs.append(head_output)

    print("\nHead", i + 1, "Output:")
    print(head_output)

# Concatenate two heads

concatenated = np.concatenate(head_outputs, axis=1)

print("\nConcatenated Output:")
print(concatenated)

# Output projection

Wo = np.random.rand(4, 4)

final_output = np.dot(concatenated, Wo)

print("\nFinal Output Projection:")
print(final_output)


# SINUSOIDAL POSITIONAL ENCODING

print("\n===== STEP 3: POSITIONAL ENCODING =====")

position = np.arange(10)[:, np.newaxis]

dimension = np.arange(8)[np.newaxis, :]

angle_rates = 1 / np.power(
    10000,
    (2 * (dimension // 2)) / 8
)

angle_rads = position * angle_rates

pos_encoding = np.zeros((10, 8))

pos_encoding[:, 0::2] = np.sin(angle_rads[:, 0::2])

pos_encoding[:, 1::2] = np.cos(angle_rads[:, 1::2])

print("\nPositional Encoding (10 x 8):")
print(pos_encoding)

# Plot positional encoding

plt.figure(figsize=(10, 5))

plt.imshow(pos_encoding, cmap="viridis", aspect="auto")

plt.colorbar()

plt.xlabel("Embedding Dimensions")

plt.ylabel("Position")

plt.title("Sinusoidal Positional Encoding")

plt.show()

#HUGGING FACE BERT FILL-MASK

print("\n===== STEP 4: BERT FILL MASK =====")

fill_mask = pipeline(
    "fill-mask",
    model="bert-base-uncased"
)

bert_result = fill_mask(
    "Artificial intelligence is a [MASK] technology."
)

print("\nBERT Prediction:")

for result in bert_result[:3]:

    print(result["sequence"])
    print("Score:", result["score"])

#GPT-2 TEXT GENERATION

print("\n===== STEP 5: GPT-2 TEXT GENERATION =====")

generator = pipeline(
    "text-generation",
    model="gpt2"
)

gpt_result = generator(
    "Machine learning is",
    max_new_tokens=30,
    num_return_sequences=1,
    do_sample=False,
    pad_token_id=50256
)

print("\nGPT-2 Generated Text:")

print(gpt_result[0]["generated_text"])

#ENCODER VS DECODER EXPLANATION

print("\n===== STEP 6: ENCODER VS DECODER =====")

explanation = [
    "1. Encoder-only models understand input text.",
    "2. BERT is an example of an encoder-only model.",
    "3. Decoder-only models generate new text.",
    "4. GPT-2 is an example of a decoder-only model.",
    "5. Transformers use attention to process relationships between tokens.",
    "6. Transformers allow more parallel processing than traditional RNNs."
]

for line in explanation:
    print(line)

print("TASK 3 COMPLETED SUCCESSFULLY!")
