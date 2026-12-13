import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from data import generate_dataset
from models import CNNClassifier, CNNLSTMClassifier, LSTMClassifier


def train_model(
    model: nn.Module,
    train_sequences: torch.Tensor,
    train_labels: torch.Tensor,
    test_sequences: torch.Tensor,
    test_labels: torch.Tensor,
    epochs: int,
    seed: int,
) -> float:
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    batch_size = 64
    sample_count = len(train_labels)

    model.train()
    for _ in range(epochs):
        order = torch.randperm(sample_count)
        for batch_start in range(0, sample_count, batch_size):
            batch_indices = order[batch_start : batch_start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(
                model(train_sequences[batch_indices]), train_labels[batch_indices]
            )
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        predictions = model(test_sequences).argmax(dim=1)
        accuracy = (predictions == test_labels).float().mean().item()
    return accuracy


def run_experiment(
    train_samples: int,
    test_samples: int,
    sequence_length: int,
    epochs: int,
    seed: int,
) -> dict[str, object]:
    train_sequences, train_labels = generate_dataset(
        train_samples, sequence_length=sequence_length, seed=seed
    )
    test_sequences, test_labels = generate_dataset(
        test_samples, sequence_length=sequence_length, seed=seed + 1
    )
    models = {
        "cnn": CNNClassifier,
        "lstm": LSTMClassifier,
        "cnn_lstm": CNNLSTMClassifier,
    }
    test_accuracy: dict[str, float] = {}
    training_seconds: dict[str, float] = {}

    results: dict[str, object] = {
        "experiment": "noisy motif-order sequence classification",
        "seed": seed,
        "sequence_length": sequence_length,
        "train_samples": train_samples,
        "test_samples": test_samples,
        "epochs": epochs,
        "test_accuracy": test_accuracy,
        "training_seconds": training_seconds,
    }
    for name, model_type in models.items():
        torch.manual_seed(seed)
        model = model_type()
        started = time.perf_counter()
        accuracy = train_model(
            model,
            train_sequences,
            train_labels,
            test_sequences,
            test_labels,
            epochs,
            seed,
        )
        test_accuracy[name] = round(accuracy, 4)
        training_seconds[name] = round(time.perf_counter() - started, 3)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare CNN, LSTM, and hybrid CNN-LSTM sequence classifiers."
    )
    parser.add_argument("--train-samples", type=int, default=2000)
    parser.add_argument("--test-samples", type=int, default=500)
    parser.add_argument("--sequence-length", type=int, default=80)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    if args.train_samples < 2 or args.test_samples < 2:
        parser.error("--train-samples and --test-samples must be at least 2")
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.sequence_length < 22:
        parser.error("--sequence-length must be at least 22")
    return args


def main() -> None:
    args = parse_args()
    results = run_experiment(
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        sequence_length=args.sequence_length,
        epochs=args.epochs,
        seed=args.seed,
    )
    output = json.dumps(results, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
