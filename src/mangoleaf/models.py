"""Reconstrucción de los clasificadores de las issues #3 y #4."""

import torch
from torch import nn
from torchvision.models import mobilenet_v2, resnet18

from mangoleaf.config import CLASSES


def load_checkpoint_model(run, checkpoint):
    """Cargar un state_dict local en CPU con el clasificador de ocho clases."""
    if run == "resnet18":
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    else:
        model = mobilenet_v2(
            weights=None, num_classes=len(CLASSES), dropout=float(run.removeprefix("dropout_"))
        )
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model
