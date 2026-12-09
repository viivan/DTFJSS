from __future__ import annotations

from typing import Any, Mapping

from .policy import DFAGPolicyValueNet


def build_policy(
    config: Mapping[str, Any],
    *,
    dropout_override: float | None = None,
) -> DFAGPolicyValueNet:
    dropout = (
        float(dropout_override)
        if dropout_override is not None
        else float(config.get("dropout", 0.0))
    )
    return DFAGPolicyValueNet(
        op_feature_dim=int(config.get("op_feature_dim", 3)),
        machine_feature_dim=int(config.get("machine_feature_dim", 2)),
        action_feature_dim=int(config.get("action_feature_dim", 2)),
        hidden_dim=int(config.get("hidden_dim", 64)),
        dropout=dropout,
    )


__all__ = ["DFAGPolicyValueNet", "build_policy"]
