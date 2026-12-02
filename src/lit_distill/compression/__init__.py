"""Model compression subpackage: LoRA, Knowledge Distillation, and ONNX INT8."""

from .lightweight import apply_lora, compute_distillation_loss, export_onnx_int8

__all__ = [
    "apply_lora",
    "compute_distillation_loss",
    "export_onnx_int8",
]
