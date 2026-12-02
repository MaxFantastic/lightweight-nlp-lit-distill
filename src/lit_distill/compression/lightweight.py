"""Model lightweighting utilities: LoRA, Knowledge Distillation, and ONNX INT8 quantization."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence


def apply_lora(
    model,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
    target_modules: Sequence[str] | None = None,
):
    """Wrap a HuggingFace classification model with PEFT LoRA adapters."""
    from peft import LoraConfig, TaskType, get_peft_model  # type: ignore

    config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=list(target_modules or ["query_proj", "value_proj"]),
    )
    return get_peft_model(model, config)


def compute_distillation_loss(
    student_logits,
    teacher_logits,
    labels,
    temperature: float = 2.0,
    alpha_kd: float = 0.5,
):
    """Combine KL-divergence soft-target distillation loss with hard-label cross-entropy."""
    import torch.nn.functional as F  # type: ignore

    hard_loss = F.cross_entropy(student_logits, labels)
    soft_student = F.log_softmax(student_logits / temperature, dim=-1)
    soft_teacher = F.softmax(teacher_logits / temperature, dim=-1)
    kd_loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (temperature**2)
    return (1.0 - alpha_kd) * hard_loss + alpha_kd * kd_loss


def export_onnx_int8(model_dir: str | Path, output_dir: str | Path) -> Path:
    """Export a saved HuggingFace sequence classifier to ONNX and apply dynamic INT8 quantization."""
    from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore
    from optimum.onnxruntime import ORTModelForSequenceClassification  # type: ignore

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ort_model = ORTModelForSequenceClassification.from_pretrained(str(model_dir), export=True)
    ort_model.save_pretrained(str(out_path))

    fp32_onnx = out_path / "model.onnx"
    int8_onnx = out_path / "model_int8.onnx"
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        weight_type=QuantType.QInt8,
    )
    return int8_onnx
