"""Train / load a Rashomon set of near-equally-performant models.

A Rashomon set is a collection of models that share (approximately) the
same architecture and training data but differ in some source of
under-specification (here: random seed, which controls weight
initialisation and minibatch shuffling order) and therefore land at
different points in weight space while reaching statistically
indistinguishable test performance. This module trains/loads one model
per requested seed and identifies the subset within ``epsilon`` test
accuracy of the best model -- the epsilon-Rashomon set used for model
multiplicity analysis.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.preprocessing.py_dataset import PYTDataset
from src.models.pytorch_classifier import PYTModel
from src.models.trainer import Trainer
from src.utils.seed import set_seed


@dataclass
class ModelEntry:
    """One trained model in a Rashomon set."""

    seed: int
    model: PYTModel
    path: Path
    test_accuracy: float | None
    test_loss: float | None
    in_rashomon_set: bool = field(default=False)


def _manifest_path(rashomon_dir: Path) -> Path:
    return rashomon_dir / "manifest.json"


def _load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with open(path) as f:
        return json.load(f)


def _save_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)


def _evaluate(
    model: PYTModel, test_dataset: PYTDataset, batch_size: int,
) -> tuple[float, float]:
    """Compute test accuracy/loss for a model that was loaded from disk
    without a cached manifest entry."""
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    criterion = nn.BCELoss()
    model.eval()
    correct, total, loss_sum = 0.0, 0, 0.0
    with torch.no_grad():
        for features, labels in loader:
            labels = labels.float().view(-1, 1)
            outputs = model(features)
            loss_sum += criterion(outputs, labels).item()
            preds = (outputs > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.shape[0]
    return correct / total, loss_sum / len(loader)


def train_or_load_model_set(
    train_dataset: PYTDataset,
    test_dataset: PYTDataset,
    model_cfg: dict,
    training_cfg: dict,
    model_dir: Path,
    seeds: list[int],
    batch_size: int = 64,
    force_retrain: bool = False,
) -> list[ModelEntry]:
    """Train (or load from disk) one model per seed and evaluate test accuracy.

    Models are persisted under ``model_dir/rashomon/model_seed{seed}.pt``,
    alongside a ``manifest.json`` caching each seed's test accuracy/loss so
    that repeated runs don't need to re-evaluate on load.

    Args:
        train_dataset, test_dataset: prepared PYTDataset splits.
        model_cfg: merged config dict (must contain ``model.layers`` etc).
        training_cfg: dict with ``epochs``, ``learning_rate``, ``optimizer``.
        model_dir: dataset-scoped model directory, e.g. ``results/models/adult``.
        seeds: list of random seeds, one model trained per seed.
        batch_size: dataloader batch size.
        force_retrain: if True, retrain even if a checkpoint already exists.

    Returns:
        List of ``ModelEntry``, one per requested seed, in the given order.
    """
    rashomon_dir = model_dir / "rashomon"
    rashomon_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = _manifest_path(rashomon_dir)
    manifest = _load_manifest(manifest_path)

    in_features = train_dataset.train_features_tensor.shape[1] - 1
    entries: list[ModelEntry] = []

    for seed in seeds:
        filename = f"model_seed{seed}.pt"
        model_path = rashomon_dir / filename

        if model_path.is_file() and not force_retrain:
            model = PYTModel.load(model_path, model_cfg)
            cached = manifest.get(str(seed), {})
            test_acc = cached.get("test_accuracy")
            test_loss = cached.get("test_loss")
            if test_acc is None:
                test_acc, test_loss = _evaluate(model, test_dataset, batch_size)
        else:
            set_seed(seed)
            model = PYTModel(in_features=in_features, cfg=model_cfg)
            trainer = Trainer(model)

            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

            trainer.train(
                epochs=training_cfg.get("epochs", 50),
                learning_rate=training_cfg.get("learning_rate", 1e-3),
                optimizer=training_cfg.get("optimizer", "adam"),
                train_dataloader=train_loader,
                test_dataloader=test_loader,
            )
            trainer.save_model(rashomon_dir, filename=filename)

            test_acc = trainer.history["test_acc"][-1] if trainer.history["test_acc"] else None
            test_loss = trainer.history["test_loss"][-1] if trainer.history["test_loss"] else None

        manifest[str(seed)] = {"test_accuracy": test_acc, "test_loss": test_loss}
        entries.append(ModelEntry(
            seed=seed, model=model, path=model_path,
            test_accuracy=test_acc, test_loss=test_loss,
        ))

    _save_manifest(manifest_path, manifest)
    return entries


def select_rashomon_set(
    entries: list[ModelEntry], epsilon: float = 0.02,
) -> list[ModelEntry]:
    """Flag and return the epsilon-Rashomon subset (models within ``epsilon``
    test accuracy of the best model).

    Mutates each entry's ``in_rashomon_set`` flag in place.
    """
    valid = [e for e in entries if e.test_accuracy is not None]
    if not valid:
        return []
    best_acc = max(e.test_accuracy for e in valid)
    for e in entries:
        e.in_rashomon_set = (
            e.test_accuracy is not None and (best_acc - e.test_accuracy) <= epsilon
        )
    return [e for e in entries if e.in_rashomon_set]
