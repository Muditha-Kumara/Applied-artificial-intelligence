"""Reproducible MLP and CNN comparison on scikit-learn's digits dataset."""

import csv
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
SEED = 42
EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 0.001
CLASSES = list(range(10))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, images):
        return self.layers(images)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 2 * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    cpu_generator = torch.Generator(device="cpu").manual_seed(seed)
    torch.random.set_rng_state(cpu_generator.get_state())
    torch.use_deterministic_algorithms(True, warn_only=True)


def make_loaders():
    digits = load_digits()
    images = digits.images.astype(np.float32) / 16.0
    labels = digits.target.astype(np.int64)
    x_train, x_rest, y_train, y_rest = train_test_split(
        images,
        labels,
        test_size=0.30,
        random_state=SEED,
        stratify=labels,
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_rest,
        y_rest,
        test_size=0.50,
        random_state=SEED,
        stratify=y_rest,
    )

    def tensor_dataset(x, y):
        return TensorDataset(
            torch.tensor(x[:, np.newaxis, :, :], dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )

    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        tensor_dataset(x_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    val_loader = DataLoader(
        tensor_dataset(x_val, y_val),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        tensor_dataset(x_test, y_test),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    return digits, (x_train, y_train, x_val, y_val, x_test, y_test), (
        train_loader,
        val_loader,
        test_loader,
    )


def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = loss_fn(logits, labels)
            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_items += labels.size(0)
    return total_loss / total_items, total_correct / total_items


def run_model(name, model_class, learning_rate, loaders, device):
    set_seed(SEED)
    train_loader, val_loader, test_loader = loaders
    train_loader.generator.manual_seed(SEED)
    model = model_class().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=0.0
    )
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_items = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_items += labels.size(0)

        train_loss = total_loss / total_items
        train_accuracy = total_correct / total_items
        val_loss, val_accuracy = evaluate(model, val_loader, loss_fn, device)
        history.append(
            {
                "model": name,
                "learning_rate": learning_rate,
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
        )
        print(
            f"{name} epoch {epoch:02d}/{EPOCHS}: "
            f"train_loss={train_loss:.4f}, train_accuracy={train_accuracy:.4f}, "
            f"val_loss={val_loss:.4f}, val_accuracy={val_accuracy:.4f}"
        )

    model.eval()
    all_labels = []
    all_predictions = []
    all_probabilities = []
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device))
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()
            all_labels.extend(labels.numpy().tolist())
            all_predictions.extend(logits.argmax(dim=1).cpu().numpy().tolist())
            all_probabilities.extend(probabilities.tolist())

    metrics = {
        "model": name,
        "learning_rate": learning_rate,
        "test_accuracy": accuracy_score(all_labels, all_predictions),
        "test_macro_f1": f1_score(
            all_labels, all_predictions, labels=CLASSES, average="macro"
        ),
        "test_loss": evaluate(model, test_loader, loss_fn, device)[0],
        "train_accuracy": history[-1]["train_accuracy"],
        "val_accuracy": history[-1]["val_accuracy"],
    }
    sample_images, sample_labels = next(iter(test_loader))
    with torch.no_grad():
        sample_logits = model(sample_images[:1].to(device))
        sample_probabilities = torch.softmax(sample_logits, dim=1)
    print(
        f"{name} sample forward pass: input={tuple(sample_images[:1].shape)}, "
        f"logits={tuple(sample_logits.shape)}, "
        f"probabilities={tuple(sample_probabilities.shape)}, "
        f"true={sample_labels[0].item()}, "
        f"predicted={sample_probabilities.argmax(dim=1).item()}, "
        f"confidence={sample_probabilities.max().item():.4f}"
    )
    return history, metrics, all_labels, all_predictions, all_probabilities


def save_epoch_log(histories):
    path = ROOT / "experiment_epoch_log.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model",
                "learning_rate",
                "epoch",
                "train_loss",
                "train_accuracy",
                "val_loss",
                "val_accuracy",
            ],
        )
        writer.writeheader()
        for history in histories:
            writer.writerows(history)
    return path


def save_summary(metrics_list):
    path = ROOT / "experiment_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(metrics_list[0]))
        writer.writeheader()
        writer.writerows(metrics_list)
    return path


def save_curves(histories):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for history in histories:
        name = history[0]["model"]
        epochs = [row["epoch"] for row in history]
        axes[0].plot(epochs, [row["train_loss"] for row in history], label=f"{name} train")
        axes[0].plot(epochs, [row["val_loss"] for row in history], linestyle="--", label=f"{name} validation")
        axes[1].plot(epochs, [row["train_accuracy"] for row in history], label=f"{name} train")
        axes[1].plot(
            epochs,
            [row["val_accuracy"] for row in history],
            linestyle="--",
            label=f"{name} validation",
        )
    axes[0].set(title="Training and validation loss", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[1].set(title="Training and validation accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[0].legend()
    axes[1].legend()
    figure.tight_layout()
    path = ROOT / "training_curves.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def save_cnn_confusion_matrix(labels, predictions):
    matrix = confusion_matrix(labels, predictions, labels=CLASSES)
    np.savetxt(ROOT / "cnn_confusion_matrix.csv", matrix, fmt="%d", delimiter=",")
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(
        title="Selected CNN test confusion matrix",
        xlabel="Predicted digit",
        ylabel="True digit",
        xticks=CLASSES,
        yticks=CLASSES,
    )
    figure.colorbar(image, ax=axis, label="Number of images")
    for row in range(len(CLASSES)):
        for column in range(len(CLASSES)):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    figure.tight_layout()
    path = ROOT / "cnn_confusion_matrix.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def save_sample_predictions(labels, predictions, probabilities):
    path = ROOT / "cnn_sample_predictions.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["test_sample_index", "true_digit", "predicted_digit", "confidence"])
        for index, (label, prediction, probability) in enumerate(
            zip(labels[:12], predictions[:12], probabilities[:12])
        ):
            writer.writerow(
                [index, label, prediction, f"{max(probability):.6f}"]
            )
    return path


def main():
    set_seed(SEED)
    digits, splits, loaders = make_loaders()
    x_train, y_train, _, y_val, _, y_test = splits
    device = torch.device("cpu")
    print(f"Dataset: sklearn digits; images={digits.images.shape}, classes=10")
    print(
        f"Split sizes: train={len(y_train)}, validation={len(y_val)}, "
        f"test={len(y_test)}"
    )
    print(f"Input shape for CNN: {x_train[:, np.newaxis, :, :].shape[1:]}")
    print(f"Device: {device}; sklearn={sklearn.__version__}; torch={torch.__version__}")

    histories = []
    summaries = []
    cnn_candidates = []
    experiments = [
        ("MLP", MLP, LEARNING_RATE),
        ("CNN lr=0.001", CNN, LEARNING_RATE),
        ("CNN lr=0.003", CNN, 0.003),
    ]
    for name, model_class, learning_rate in experiments:
        result = run_model(name, model_class, learning_rate, loaders, device)
        history, metrics, labels, predictions, probabilities = result
        histories.append(history)
        summaries.append(metrics)
        print(f"\n{name} held-out test results:")
        print(classification_report(labels, predictions, labels=CLASSES, zero_division=0))
        print(
            f"accuracy={metrics['test_accuracy']:.4f}; "
            f"macro_f1={metrics['test_macro_f1']:.4f}; "
            f"test_loss={metrics['test_loss']:.4f}\n"
        )
        if model_class is CNN:
            cnn_candidates.append(
                (metrics["val_accuracy"], labels, predictions, probabilities)
            )

    cnn_result = max(cnn_candidates, key=lambda candidate: candidate[0])[1:]
    epoch_log = save_epoch_log(histories)
    summary_file = save_summary(summaries)
    curves_file = save_curves(histories)
    confusion_file = save_cnn_confusion_matrix(cnn_result[0], cnn_result[1])
    predictions_file = save_sample_predictions(*cnn_result)
    print("Saved run artefacts:")
    for path in (epoch_log, summary_file, curves_file, confusion_file, predictions_file):
        print(path.name)
    print(f"Train/validation/test counts checked: {len(y_train)}/{len(y_val)}/{len(y_test)}")
    print(f"Separate held-out test set count: {len(y_test)}")


if __name__ == "__main__":
    main()
