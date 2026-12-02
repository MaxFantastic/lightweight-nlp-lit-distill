"""Run extractive distillation experiments (unsupervised baseline or neural refiner)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lit_distill.compression import apply_lora, export_onnx_int8
from lit_distill.evaluation import benchmark_latency_ms, count_parameters, macro_f1
from lit_distill.extraction import LexicalCentroidExtractor, NeuralExtractiveRefiner
from lit_distill.utils import SentenceRecord, load_yaml_config, read_jsonl, seed_everything, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run extractive distillation experiments.")
    parser.add_argument("--config", type=Path, default=Path("configs/extraction.yaml"))
    parser.add_argument("--sentences", type=Path, default=Path("data/processed/test_sentences.jsonl"))
    parser.add_argument("--query", type=str, default="efficient retrieval and extractive summarization")
    parser.add_argument(
        "--mode",
        choices=["baseline", "neural", "lora", "export_onnx"],
        default="baseline",
    )
    parser.add_argument("--model-dir", type=Path, default=None, help="Checkpoint dir for export_onnx")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/extraction"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    cfg = load_yaml_config(args.config)
    mmr_cfg = cfg.get("mmr", {})

    if args.mode == "export_onnx":
        if args.model_dir is None:
            raise ValueError("--model-dir is required for export_onnx mode")
        out_file = export_onnx_int8(args.model_dir, args.output_dir / "onnx_int8")
        print(f"Exported INT8 ONNX model to {out_file}")
        return

    raw_sentences = read_jsonl(args.sentences)
    grouped: dict[str, list[SentenceRecord]] = defaultdict(list)
    for row in raw_sentences:
        rec = SentenceRecord(**row)
        grouped[rec.paper_id].append(rec)

    if args.mode == "baseline":
        extractor = LexicalCentroidExtractor()
    else:
        model_cfg = cfg.get("models", {})
        extractor = NeuralExtractiveRefiner(
            model_name_or_path=model_cfg.get("active_student", "microsoft/deberta-v3-small"),
            num_labels=model_cfg.get("num_labels", 6),
            max_length=model_cfg.get("max_length", 256),
        )
        extractor.load()
        if args.mode == "lora":
            lora_cfg = cfg.get("lora", {})
            extractor._model = apply_lora(
                extractor._model,
                r=lora_cfg.get("r", 8),
                lora_alpha=lora_cfg.get("lora_alpha", 16),
                lora_dropout=lora_cfg.get("lora_dropout", 0.1),
                target_modules=lora_cfg.get("target_modules"),
            )
        print("Parameter count:", count_parameters(extractor._model))

    results = []
    gold_labels: list[str] = []
    pred_labels: list[str] = []

    for pid, sents in grouped.items():
        res = extractor.extract(
            sents,
            query=args.query,
            compression_ratio=mmr_cfg.get("compression_ratio", 0.15),
            lambda_mult=mmr_cfg.get("lambda_mult", 0.7),
            min_sentences=mmr_cfg.get("min_sentences", 3),
            max_sentences=mmr_cfg.get("max_sentences", 12),
        )
        results.append(res)
        sent_by_id = {s.sentence_id: s for s in sents}
        for sel in res.selected_sentences:
            orig = sent_by_id.get(sel.sentence_id)
            if orig and orig.label and sel.label:
                gold_labels.append(orig.label)
                pred_labels.append(sel.label)

    sample_sents = next(iter(grouped.values()), [])
    latency_ms = (
        benchmark_latency_ms(
            lambda: extractor.extract(sample_sents, query=args.query),
            warmup=1,
            runs=3,
        )
        if sample_sents
        else 0.0
    )

    avg_ratio = (
        sum(r.compression_ratio for r in results) / len(results) if results else 0.0
    )
    summary = {
        "mode": args.mode,
        "num_papers": len(results),
        "avg_compression_ratio": round(avg_ratio, 4),
        "macro_f1": round(macro_f1(gold_labels, pred_labels), 4) if gold_labels else None,
        "latency_ms_per_paper": latency_ms,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / f"{args.mode}_extractions.jsonl", results)
    (args.output_dir / f"{args.mode}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
