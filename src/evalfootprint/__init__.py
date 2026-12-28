"""EvalFootprint: predict Trainer prediction memory and reduce it safely."""

__version__ = "0.1.0"

SCOPE = "prediction_storage_only"
SCOPE_NOTE = (
    "This plan estimates retained prediction storage only. It does not guarantee "
    "total GPU or CPU memory safety; model weights, activations, gradients, "
    "optimizer state and temporary allocations are outside scope."
)
