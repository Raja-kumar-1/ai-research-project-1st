import torch
from torch import nn


class CNNClassifier(nn.Module):
    """A convolutional baseline that preserves coarse temporal positions."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(20),
        )
        self.classifier = nn.Linear(64 * 20, 2)

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        features = self.features(sequences.unsqueeze(1)).flatten(start_dim=1)
        return self.classifier(features)


class LSTMClassifier(nn.Module):
    """An LSTM baseline that models the order of sequence features."""

    def __init__(self, hidden_size: int = 64) -> None:
        super().__init__()
        self.lstm = nn.LSTM(1, hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, 2)

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(sequences.unsqueeze(-1))
        return self.classifier(hidden[-1])


class CNNLSTMClassifier(nn.Module):
    """A hybrid model that extracts local features before sequence modeling."""

    def __init__(self, hidden_size: int = 64) -> None:
        super().__init__()
        self.convolution = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(32, hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, 2)

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        features = self.convolution(sequences.unsqueeze(1)).transpose(1, 2)
        _, (hidden, _) = self.lstm(features)
        return self.classifier(hidden[-1])
