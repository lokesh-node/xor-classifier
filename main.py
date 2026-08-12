"""
Neural Network from Scratch: XOR Classifier

Requirements from the assignment:
- PyTorch nn.Module
- Architecture: 2 inputs -> 4 hidden neurons -> 1 output
- ReLU hidden activation + Sigmoid output
- XOR dataset
- BCELoss
- Adam optimizer, learning rate 0.01
- 5000+ epochs
- Log loss every 500 epochs
- Predict all four XOR inputs after training
"""

import torch
import torch.nn as nn


# Make the result reproducible.
torch.manual_seed(42)


class XORNet(nn.Module):
    """A simple 2-layer neural network for the XOR problem."""

    def __init__(self):
        super().__init__()

        self.hidden = nn.Linear(2, 4)
        self.output = nn.Linear(4, 1)

    def forward(self, x):
        x = self.hidden(x)
        x = torch.relu(x)
        x = self.output(x)
        x = torch.sigmoid(x)
        return x


def create_dataset():
    """Create the four XOR inputs and their expected outputs."""

    X = torch.tensor(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ],
        dtype=torch.float32,
    )

    y = torch.tensor(
        [
            [0.0],
            [1.0],
            [1.0],
            [0.0],
        ],
        dtype=torch.float32,
    )

    return X, y


def train_model(model, X, y, epochs=5000, learning_rate=0.01):
    """Train the network using manual forward/loss/backward/update steps."""

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    print("\nTraining started...")
    print("-" * 50)

    for epoch in range(1, epochs + 1):
        # 1. Forward pass
        predictions = model(X)

        # 2. Calculate loss
        loss = criterion(predictions, y)

        # 3. Clear old gradients
        optimizer.zero_grad()

        # 4. Backpropagation
        loss.backward()

        # 5. Update weights
        optimizer.step()

        if epoch % 500 == 0:
            print(f"Epoch {epoch:4d} | Loss: {loss.item():.6f}")

    print("-" * 50)
    print("Training completed.")


def evaluate_model(model, X, y):
    """Run inference and display predictions against expected XOR outputs."""

    print("\nFinal XOR Predictions")
    print("=" * 70)
    print(f"{'Input':<12}{'Expected':<12}{'Probability':<15}{'Predicted'}")
    print("-" * 70)

    model.eval()

    with torch.no_grad():
        probabilities = model(X)

    correct = 0

    for i in range(len(X)):
        probability = probabilities[i].item()
        predicted = 1 if probability >= 0.5 else 0
        expected = int(y[i].item())

        if predicted == expected:
            correct += 1

        input_value = f"[{int(X[i][0])}, {int(X[i][1])}]"
        print(
            f"{input_value:<12}"
            f"{expected:<12}"
            f"{probability:<15.6f}"
            f"{predicted}"
        )

    accuracy = (correct / len(X)) * 100

    print("=" * 70)
    print(f"Accuracy: {accuracy:.1f}%")
    print(f"Correct predictions: {correct}/{len(X)}")

    if correct == len(X):
        print("\nSUCCESS: The network correctly learned XOR.")
    else:
        print("\nWARNING: The network did not learn all XOR outputs.")


def main():
    print("=" * 70)
    print("Neural Network from Scratch: XOR Classifier")
    print("=" * 70)

    X, y = create_dataset()

    print("\nDataset:")
    print("Inputs:")
    print(X)
    print("\nExpected outputs:")
    print(y)

    model = XORNet()

    print("\nModel Architecture:")
    print(model)

    train_model(
        model=model,
        X=X,
        y=y,
        epochs=5000,
        learning_rate=0.01,
    )

    evaluate_model(model, X, y)


if __name__ == "__main__":
    main()
