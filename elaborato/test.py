import torch

from data.cifar10_loader import get_dataloaders
from models.cnn import SimpleCNN
from utils.metrics import accuracy


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, test_loader = get_dataloaders()
    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load("model.pth"))

    acc = accuracy(model, test_loader, device)
    print(f"Accuracy clean: {acc:.2f}%")


if __name__ == "__main__":
    main()
