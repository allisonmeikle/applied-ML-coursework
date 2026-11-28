
import torch 
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self, f1, f2, kernel_size, stride, padding):
        super().__init__()
        self.f1 = f1
        self.f2 = f2
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.conv1 = nn.Conv2d(1, f1, kernel_size=kernel_size, stride=stride, padding=padding)
        self.conv2 = nn.Conv2d(f1, f2, kernel_size=kernel_size, stride=stride, padding=padding)
        self.pool = nn.MaxPool2d(2, 2)
        self.flatten_dim = self._get_flatten_dim()
        self.fc1 = nn.Linear(self.flatten_dim, 256)
        self.fc2 = nn.Linear(256, 10)

    def _get_flatten_dim(self):
        with torch.no_grad():
            x = torch.zeros(1, 1, 28, 28)  # Fake grayscale image
            x = self.pool(F.relu(self.conv1(x)))
            x = self.pool(F.relu(self.conv2(x)))
            return x.numel()  # total number of features after flattening

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)