"""Custom data augmentation transforms for surgical instrument segmentation."""

from typing import Any

import torch


class AdditiveGaussianNoise:
    """
    Data augmentation transform that adds Gaussian noise to image tensors.

    Simulates sensor noise and imaging artifacts common in laparoscopic
    video capture. Applied after tensor conversion but before normalization
    to maintain realistic noise characteristics.

    Args:
        std: Standard deviation of Gaussian noise. Default 0.02 provides
             subtle noise without degrading image quality significantly.
             Typical range: [0.01, 0.05].

    Attributes:
        std (float): Noise standard deviation.

    Example:
        >>> from torchvision import transforms
        >>> transform = transforms.Compose([
        ...     transforms.ToTensor(),
        ...     AdditiveGaussianNoise(std=0.02),
        ...     transforms.Normalize(mean, std)
        ... ])

    Note:
        Output is clamped to [0, 1] to maintain valid tensor value range.
        If std <= 0, the transform returns the input unchanged.
    """

    def __init__(self, std: float = 0.02):
        self.std = std

    def __call__(self, tensor: Any) -> Any:
        if self.std <= 0:
            return tensor
        noise = torch.randn_like(tensor) * self.std
        return torch.clamp(tensor + noise, 0.0, 1.0)
