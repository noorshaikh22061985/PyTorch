#Algorithm
import torch
import torch.nn as nn
import torch.optim as optim

# Sample input data (XOR logic example)
X = torch.tensor([[0, 0],
                  [0, 1],
                  [1, 0],
                  [1, 1]], dtype=torch.float32)

# Expected output
y = torch.tensor([[0],
                  [1],
                  [1],
                  [0]], dtype=torch.float32)

# Create Neural Network Model
class NeuralNet(nn.Module):
    def __init__(self):
        super(NeuralNet, self).__init__()
        self.hidden = nn.Linear(2, 4)
        self.output = nn.Linear(4, 1)

    def forward(self, x):
        x = torch.relu(self.hidden(x))
        x = torch.sigmoid(self.output(x))
        return x

# Create model
model = NeuralNet()

# Loss function and optimizer
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Training the model
epochs = 5000

for epoch in range(epochs):
    # Forward pass
    predictions = model(X)

    # Calculate loss
    loss = criterion(predictions, y)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 500 == 0:
        print(f"Epoch [{epoch}/{epochs}], Loss: {loss.item():.4f}")

# Test the model
with torch.no_grad():
    test = model(X)
    print("\nPredictions:")
    print(test.round())