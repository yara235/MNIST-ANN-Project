# MNIST Handwritten Digit Classification using ANN (PyTorch)

## 📌 Project Description
This project implements a Multilayer Perceptron (MLP) neural network using PyTorch to classify handwritten digits from the MNIST dataset.

---

# 📊 Dataset
Dataset: MNIST

- 60,000 training images
- 10,000 testing images
- Image size: 28x28 grayscale

---

# 🧠 Model Architecture

The model contains:

- Input Layer (784 neurons)
- Hidden Layer 1 (256 neurons + ReLU)
- Hidden Layer 2 (128 neurons + ReLU)
- Output Layer (10 neurons)

Enhancement techniques:
- Dropout
- Batch Normalization

---

# ⚙️ Training Details

- Loss Function: CrossEntropyLoss
- Optimizer: Adam
- Epochs: 10
- Batch Size: 64

---

# 🧪 Experiments

| Experiment | Learning Rate | Accuracy |
|---|---|---|
| Experiment 1 | 0.001 | 98.13% |
| Experiment 2 | 0.0005 | 98.25% |

---

# 📈 Visualizations

- Training Loss Curve
- Testing Loss Curve
- Accuracy Curve

---

# ▶️ How to Run

Install dependencies:

```bash
pip install torch torchvision matplotlib