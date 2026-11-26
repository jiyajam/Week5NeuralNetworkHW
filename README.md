# Tiny-2.1 Custom Training & Scaling

## 1. Dataset & Model Card
**Dataset:** Custom Q&A dataset about `Machine Learning`.
- 89 clean ASCII Q&A pairs in `training/my_data.py`.
- 8 paraphrases held out for testing.

**Model Configuration:**
- Dimensions: `D=64`, Layers: `L=4`, Heads: `H=4`, MLP Hidden: `HID=128`
- Parameters: `146,048`
- File sizes: PC checkpoint (`my_pc_model.pt`) is ~584 KB (float32). Exported binary (`my_pc_tiny.bin`) is ~146 KB (8-bit).

**Strengths & Limitations:**
- **Strength:** Perfectly memorizes training data (Loss drops to ~0.000001).
- **Limitation:** Fails to generalize. Exact questions get correct answers, but paraphrased or out-of-distribution questions generate gibberish.

## 2. How to Run

**On PC (PyTorch CPU):**
```bash
cd Tiny-2.1/training
python3 train_hw.py 5 my_pc_model.pt
```

**On Colab (Keras T4 GPU):**

In Google Colab, I uploaded `training/my_data.py` to the runtime, opened `Week5NeuralNetworkHW_Colab.ipynb`, selected the T4 GPU runtime, and ran all cells.

## 3. Results & Analysis

### PC vs Colab Comparison

| Metric | PC (PyTorch CPU) | Colab (Keras T4 GPU) |
|---|---:|---:|
| Speed | ~34 steps/sec | 69.1 steps/sec |
| Steps in 3 min | 10,317 | 13,299 |

### Analysis

The Colab GPU was approximately 2x faster than the laptop CPU. Both models achieved a final loss close to 0.0000. However, they produced identical gibberish when tested with paraphrased questions.

This suggests that the models memorized the training examples rather than learning to understand different ways of asking the same question.

The GPU was also bottlenecked by Python data generation in `make_batch`, rather than by GPU computation itself.

## 4. Architecture Experiments

See `training/part4_all_results.csv` for the complete raw results.

### Best Tradeoff: L=4, D=64

The L=4, D=64 architecture (146K parameters) provided the best balance between speed and accuracy, reaching the lowest loss.

Increasing the number of layers to L=6 added approximately 65K parameters but resulted in a higher loss. This happened because training steps became slower, resulting in fewer updates within the three-minute training period.

### Width

Increasing the width to D=128 resulted in 685K parameters, making the model more than four times larger. However, training became slower without improving the loss.

### Attention Heads

Changing the number of attention heads from H=1 to H=8 kept the parameter count exactly the same at 366K. However, training became slightly slower because of tensor reshaping overhead.

### Batch Size

Using a batch size of 256 processed more total tokens per second than a batch size of 32:

- Batch size 32: 187K tokens/sec
- Batch size 256: 313K tokens/sec

This shows that the GPU was utilized more efficiently with larger batches. However, the step rate decreased because Python required more time to generate larger batches.

## 5. Bonus: Component Ablation

See `training/ablation_results.csv` for the complete results.

### No Positional Embeddings

Removing positional embeddings produced the worst loss (4.46e-05). Without positional information, the model struggled to understand the order of tokens.

### No RMSNorm

Surprisingly, removing RMSNorm resulted in faster convergence, with a loss of 7.11e-06. One possible explanation is that normalization was limiting early gradients in this small model.

### GELU vs ReLU

There was no noticeable difference between GELU and ReLU at this model scale.

## 6. AI Assistant Reflection

I used ChatGPT to help translate the PyTorch Block and RMSNorm implementations into Keras and to debug TensorFlow's `@tf.function` retracing behavior.

ChatGPT was particularly helpful in suggesting the `input_signature=[(None, None), ...]` pattern, which prevented TensorFlow from recompiling the graph for every batch and improved training efficiency.

However, I also had to identify and correct an error in the AI-generated code. The suggested initialization:

```python
model.build(input_shape=(None, None))
```

resulted in zero parameters being created.

I fixed this by passing a real dummy tensor through the model:

```python
_ = model(tf.zeros((1, 8), tf.int32))
```

This forced Keras to build the model weights correctly.

### Overall Conclusion

The experiments showed that GPU training was faster than CPU training, but hardware performance alone did not guarantee better learning.

Model architecture, batch size, data generation, and training time all affected performance.

The most important finding was that achieving a very low training loss did not necessarily mean the model understood the questions. Its failure to answer paraphrased questions showed that memorization and generalization are different aspects of machine learning.
