
import numpy as np

# Define the input matrices
Q = np.array([
    [1, 0, 1, 0],
    [0, 1, 0, 1]
])

K = np.array([
    [1, 0, 1, 0],
    [0, 1, 0, 1]
])

V = np.array([
    [1, 2, 3, 4],
    [5, 6, 7, 8]
])

# Softmax function
def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

# Scaled dot-product attention function
def scaled_dot_product_attention(Q, K, V):
    d_k = K.shape[-1]

    # Calculate dot product
    scores = np.matmul(Q, K.T)

    # Scale the scores
    scaled_scores = scores / np.sqrt(d_k)

    # Apply softmax
    attention_weights = softmax(scaled_scores)

    # Calculate final output
    output = np.matmul(attention_weights, V)

    return attention_weights, output

# Run the function
weights, output = scaled_dot_product_attention(Q, K, V)

# Display results
print("Attention Weights:")
print(np.round(weights, 4))

print("\nFinal Output:")
print(np.round(output, 3))
