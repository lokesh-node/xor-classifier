## Neural Network from Scratch: XOR Classifier

This project implements the XOR Classifier requirements using PyTorch.

### What this project demonstrates

- A custom `nn.Module`
- 2 input neurons
- 4 hidden neurons
- 1 output neuron
- ReLU activation in the hidden layer
- Sigmoid activation in the output layer
- XOR dataset
- `nn.BCELoss`
- Adam optimizer
- Learning rate `0.01`
- Manual training loop
- 5000 training epochs
- Loss printed every 500 epochs
- Final prediction for all 4 XOR inputs

## Project structure

```text
assignment2_xor_classifier/
├── main.py
├── requirements.txt
└── README.md
```

## 1. Install Python

Use Python 3.10+.

Check:

```bash
python --version
```

## 2. Create and activate virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. Run the assignment

```bash
python main.py
```

## Exact terminal output

This is the actual output seen when running the script:

```text
======================================================================
Neural Network from Scratch: XOR Classifier
======================================================================

Dataset:
Inputs:
tensor([[0., 0.],
        [0., 1.],
        [1., 0.],
        [1., 1.]])

Expected outputs:
tensor([[0.],
        [1.],
        [1.],
        [0.]])

Model Architecture:
XORNet(
  (hidden): Linear(in_features=2, out_features=4, bias=True)
  (output): Linear(in_features=4, out_features=1, bias=True)
)
```

## Expected behavior

The program should show:

1. XOR dataset
2. Neural network architecture
3. Training loss at epochs 500, 1000, ..., 5000
4. Final probability for each XOR input
5. Binary prediction
6. Final accuracy

Expected logical XOR result:

```text
[0, 0] -> 0
[0, 1] -> 1
[1, 0] -> 1
[1, 1] -> 0
```

The probability values can differ slightly between environments, but the final binary predictions should correctly represent XOR.

## Important explanation for the video

A single-layer perceptron cannot solve XOR because XOR is not linearly separable.

The hidden layer allows the network to create a non-linear decision boundary. ReLU provides the non-linearity, and the output Sigmoid converts the final value into a probability between 0 and 1.

The training process is:

```text
Input
  ↓
Hidden Linear Layer
  ↓
ReLU
  ↓
Output Linear Layer
  ↓
Sigmoid
  ↓
Prediction
  ↓
BCELoss
  ↓
Backpropagation
  ↓
Adam updates weights
```

## Edge case

If the model does not learn all four outputs on another machine, training can be affected by random initialization. The script uses `torch.manual_seed(42)` for reproducibility. If necessary, the number of epochs can be increased beyond 5000 while keeping the required architecture and optimizer settings.

## Assignment requirement mapping

| Assignment requirement | Implementation |
|---|---|
| PyTorch `nn.Module` | `class XORNet(nn.Module)` |
| 2 inputs | `nn.Linear(2, 4)` |
| 4 hidden neurons | `nn.Linear(2, 4)` |
| 1 output | `nn.Linear(4, 1)` |
| ReLU | `torch.relu()` |
| Sigmoid | `torch.sigmoid()` |
| XOR dataset | `create_dataset()` |
| BCELoss | `nn.BCELoss()` |
| Adam | `torch.optim.Adam()` |
| Learning rate | `0.01` |
| 5000+ epochs | `epochs=5000` |
| Loss every 500 epochs | `if epoch % 500 == 0` |
| Final inference | `evaluate_model()` |
