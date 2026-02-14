import os
import torch


def save_checkpoint(
    model,
    optimizer,
    step: int,
    path: str = "models/latest_model.pth"
):
    """
    Save model and optimizer state.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    checkpoint = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }

    torch.save(checkpoint, path)


def load_checkpoint(
    model,
    optimizer=None,
    path: str = "models/latest_model.pth",
    device: str = "cpu"
):
    """
    Load model (and optimizer if provided).
    Returns step to resume from.
    """
    if not os.path.exists(path):
        return 0

    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint.get("step", 0)
