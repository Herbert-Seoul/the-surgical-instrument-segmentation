"""Training engine: seeding, worker initialization, and training loop."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from surgical_segmentation.training.trainer import (
    DEFAULT_DATA_SEED,
    INSTRUMENT_CLASS_WEIGHT,
    NUM_CLASSES,
)

if TYPE_CHECKING:
    from surgical_segmentation.utils.config import Config


def seed_everything(seed: int = DEFAULT_DATA_SEED) -> None:
    """
    Set random seeds for reproducibility across all random number generators.

    Ensures deterministic behavior across Python's random module, NumPy,
    and PyTorch (CPU and CUDA). Critical for scientific reproducibility
    in medical AI research where results must be verifiable.

    Args:
        seed: Integer seed value for all random number generators.
              Default is 42 (DEFAULT_DATA_SEED).

    Note:
        Sets torch.backends.cudnn.deterministic = True which may impact
        performance but ensures reproducible results across runs.

    Example:
        >>> seed_everything(42)
        >>> # All subsequent random operations will be deterministic
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _worker_init_fn(worker_id: int) -> None:
    """Seed numpy and random per DataLoader worker for reproducible augmentations."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


def train_model(
    model: Any,
    train_loader: Any,
    num_epochs: int = 15,
    learning_rate: float = 0.001,
    weight_decay: float = 0.0,
    num_classes: int = NUM_CLASSES,
    config: Optional[Config] = None,
) -> tuple[Any, list[float]]:
    """
    Train the segmentation model using weighted cross-entropy loss.

    Implements a standard deep learning training loop with class-weighted
    loss to handle the severe class imbalance typical in surgical instrument
    segmentation (instruments occupy ~2% of pixels).

    Args:
        model: PyTorch segmentation model (e.g., InstrumentSegmentationModel).
               Must accept (B, 3, H, W) input and produce (B, C, H, W) output.
        train_loader: DataLoader yielding (frames, masks) batches where:
                      - frames: Tensor of shape (B, 3, H, W)
                      - masks: Tensor of shape (B, H, W) with class indices
        num_epochs: Number of complete passes through the training data.
                    Default: 15 epochs. Overridden by config if provided.
        learning_rate: Initial learning rate for Adam optimizer.
                       Default: 0.001. Overridden by config if provided.
        weight_decay: L2 regularization factor applied by the optimizer.
                  Default: 0.0. Overridden by config if provided.
        num_classes: Number of output classes for loss computation.
                     Default: 2 (background + instrument).
        config: Optional Config object to override training parameters.
                If provided, extracts epochs, learning_rate, and class_weights
                from config.training.

    Returns:
        Tuple[nn.Module, List[float]]: Trained model and list of average
        loss values per epoch for learning curve visualization.

    Training Details:
        - Optimizer: Adam with default betas (0.9, 0.999)
        - Loss: CrossEntropyLoss with class weights [1.0, 3.0] to
                compensate for background-dominant class distribution
        - Device: Automatically uses CUDA if available (or from config.hardware)

    Example:
        >>> model = InstrumentSegmentationModel(num_classes=2)
        >>> train_loader = DataLoader(dataset, batch_size=4)
        >>> trained_model, losses = train_model(model, train_loader, num_epochs=10)
        >>> plt.plot(losses)  # Visualize learning curve

        >>> # Using configuration file
        >>> config = load_config("config/default.yaml")
        >>> trained_model, losses = train_model(model, train_loader, config=config)

    Note:
        This is a simplified training loop for demonstration purposes.
        Production training should include validation monitoring, early
        stopping, learning rate scheduling, and checkpoint saving.
    """
    if config is not None:
        num_epochs = config.training.epochs
        learning_rate = config.training.learning_rate
        weight_decay = config.training.weight_decay
        num_classes = config.model.num_classes
        device = torch.device(config.hardware.get_device())
        instrument_weight = config.training.class_weights.instrument
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        instrument_weight = INSTRUMENT_CLASS_WEIGHT

    model = model.to(device)

    class_weights = torch.ones(num_classes, dtype=torch.float32, device=device)
    class_weights[1:] = instrument_weight
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    print(f"\n{'='*70}")
    print(f"Training on device: {device}")
    if config is not None:
        print(
            f"Configuration: epochs={num_epochs}, lr={learning_rate}, "
            f"instrument_weight={instrument_weight}"
        )
    print(f"{'='*70}\n")

    losses: list[float] = []

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0

        with tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}") as pbar:
            for frames, masks in pbar:
                frames = frames.to(device)
                masks = masks.to(device)

                outputs = model(frames)
                loss = criterion(outputs, masks)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = epoch_loss / len(train_loader)
        losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{num_epochs} - Average Loss: {avg_loss:.4f}")

    return model, losses
