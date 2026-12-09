import torch

from .models import build_policy


def load_checkpoint(checkpoint, device):
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    if "model" in saved:
        state = saved["model"]
        config = saved.get("config", {})
    else:
        state = saved
        config = {}
    model_config = config.get("model", {"hidden_dim": 96})
    model = build_policy(model_config, dropout_override=0.0).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, config
