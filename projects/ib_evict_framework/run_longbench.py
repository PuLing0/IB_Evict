"""Minimal LongBench runner for FullKV, CapKV, and IB-Evict."""

from __future__ import annotations

import argparse
import datetime as _datetime
import gc
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval import scorer
from ib_evict.attention import apply_patch


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "LongBench"
CONFIG_DIR = DATA_DIR / "config"

DATASETS = [
    "narrativeqa",
    "qasper",
    "multifieldqa_en",
    "hotpotqa",
    "2wikimqa",
    "musique",
    "gov_report",
    "qmsum",
    "multi_news",
    "trec",
    "triviaqa",
    "samsum",
    "passage_count",
    "passage_retrieval_en",
    "lcc",
    "repobench-p",
]

NO_CHAT_DATASETS = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["fullkv", "capkv", "ibevict"], required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--datasets", default=",".join(DATASETS), help="comma-separated dataset names")
    parser.add_argument("--max_capacity", type=int, default=512)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--recent_window", type=int, default=32)
    parser.add_argument("--diversity_anchor_count", type=int, default=512)
    parser.add_argument(
        "--structural_mode",
        choices=["key_norm", "value_cosine", "query_top1", "hybrid"],
        default="query_top1",
    )
    parser.add_argument(
        "--selection_mode",
        choices=["topk", "value_nms", "leverage_rerank", "capkv_fusion", "capkv_boundary"],
        default="topk",
    )
    parser.add_argument("--rerank_anchor_count", type=int, default=128)
    parser.add_argument("--rerank_penalty", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default=str(ROOT / "results"))
    parser.add_argument("--max_num_examples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "auto"], default="float16")
    parser.add_argument("--device_map", default="auto")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, float]:
    args = parse_args(argv)
    set_seed(args.seed)

    selected_datasets = parse_dataset_list(args.datasets)
    prompts = load_json(CONFIG_DIR / "model2prompt.json")
    dataset2maxlen = load_json(CONFIG_DIR / "dataset2maxlen.json")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        use_fast=False,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "auto": "auto"}
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype_map[args.dtype],
        device_map=args.device_map,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model.eval()
    apply_patch(
        model,
        args.method,
        max_capacity_prompt=args.max_capacity,
        tau=args.tau,
        gamma=args.gamma,
        alpha=args.alpha,
        recent_window=args.recent_window,
        diversity_anchor_count=args.diversity_anchor_count,
        structural_mode=args.structural_mode,
        selection_mode=args.selection_mode,
        rerank_anchor_count=args.rerank_anchor_count,
        rerank_penalty=args.rerank_penalty,
    )

    run_dir = make_run_dir(args)
    write_run_meta(run_dir, args)

    scores: dict[str, float] = {}
    for dataset in selected_datasets:
        max_new_tokens = args.max_new_tokens or int(dataset2maxlen[dataset])
        examples = load_examples(dataset, args.max_num_examples)
        records = run_dataset(model, tokenizer, dataset, examples, prompts[dataset], max_new_tokens)
        score = score_records(dataset, records)
        scores[dataset] = score
        write_dataset_outputs(run_dir, dataset, args.method, records, score)
        print(f"{dataset}: {score:.2f}")

    (run_dir / "scores.json").write_text(json.dumps(scores, ensure_ascii=False, indent=2) + "\n")
    return scores


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def parse_dataset_list(datasets: str) -> list[str]:
    selected = [name.strip() for name in datasets.split(",") if name.strip()]
    invalid = [name for name in selected if name not in DATASETS]
    if invalid:
        raise ValueError(f"Unknown LongBench dataset(s): {invalid}. Valid datasets: {DATASETS}")
    return selected


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_examples(dataset: str, max_num_examples: int | None = None) -> list[dict[str, Any]]:
    path = DATA_DIR / f"{dataset}.jsonl"
    examples = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_num_examples is not None:
        examples = examples[:max_num_examples]
    return examples


def make_prompt(tokenizer: Any, dataset: str, example: dict[str, Any], template: str) -> str:
    prompt = template.format(**example)
    if dataset in NO_CHAT_DATASETS:
        return prompt
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def run_dataset(
    model: Any,
    tokenizer: Any,
    dataset: str,
    examples: list[dict[str, Any]],
    template: str,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    device = next(model.parameters()).device
    for example in tqdm(examples, desc=dataset):
        prompt = make_prompt(tokenizer, dataset, example, template)
        tokenized = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        tokenized = truncate_inputs(tokenized, tokenizer, model)
        tokenized = {key: value.to(device) for key, value in tokenized.items()}
        input_len = tokenized["input_ids"].shape[-1]

        with torch.no_grad():
            output_ids = model.generate(
                **tokenized,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                eos_token_id=build_eos_token_ids(tokenizer),
                pad_token_id=tokenizer.pad_token_id,
            )
        prediction = strip_thinking(tokenizer.decode(output_ids[0, input_len:], skip_special_tokens=True))
        del output_ids
        records.append(
            {
                "prompt": prompt,
                "input": example.get("input"),
                "context": example.get("context"),
                "answers": example["answers"],
                "pred": prediction,
                "length": example.get("length"),
                "dataset": example.get("dataset", dataset),
                "language": example.get("language"),
                "all_classes": example.get("all_classes"),
                "_id": example.get("_id"),
            }
        )
        del tokenized
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return records


def truncate_inputs(tokenized: dict[str, torch.Tensor], tokenizer: Any, model: Any) -> dict[str, torch.Tensor]:
    max_length = getattr(tokenizer, "model_max_length", None)
    config_max = getattr(model.config, "max_position_embeddings", None)
    if max_length is None or max_length > 1_000_000:
        max_length = config_max
    if config_max is not None:
        max_length = min(int(max_length), int(config_max))
    if max_length is None or tokenized["input_ids"].shape[-1] <= max_length:
        return tokenized

    keep_left = max_length // 2
    keep_right = max_length - keep_left
    input_ids = torch.cat(
        [tokenized["input_ids"][:, :keep_left], tokenized["input_ids"][:, -keep_right:]],
        dim=-1,
    )
    attention_mask = torch.ones_like(input_ids)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def build_eos_token_ids(tokenizer: Any) -> list[int] | int | None:
    eos_ids: list[int] = []
    if tokenizer.eos_token_id is not None:
        eos_ids.append(int(tokenizer.eos_token_id))
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>") if hasattr(tokenizer, "convert_tokens_to_ids") else None
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in eos_ids:
        eos_ids.append(im_end_id)
    if not eos_ids:
        return None
    return eos_ids if len(eos_ids) > 1 else eos_ids[0]


def strip_thinking(prediction: str) -> str:
    if "</think>" in prediction:
        return prediction.split("</think>", 1)[1].lstrip()
    return prediction


def score_records(dataset: str, records: list[dict[str, Any]]) -> float:
    predictions = [record["pred"] for record in records]
    answers = [record["answers"] for record in records]
    all_classes = next((record["all_classes"] for record in records if record.get("all_classes") is not None), None)
    return scorer(dataset, predictions, answers, all_classes)


def make_run_dir(args: argparse.Namespace) -> Path:
    model_name = Path(args.model_path.rstrip("/")).name or "model"
    capacity = "full" if args.max_capacity < 0 else str(args.max_capacity)
    run_dir = Path(args.output_dir) / f"{model_name}_{args.method}_cap{capacity}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_run_meta(run_dir: Path, args: argparse.Namespace) -> None:
    meta = {
        "args": vars(args),
        "timestamp": _datetime.datetime.now().isoformat(),
        "torch_version": torch.__version__,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")


def write_dataset_outputs(
    run_dir: Path,
    dataset: str,
    method: str,
    records: list[dict[str, Any]],
    score: float,
) -> None:
    jsonl_path = run_dir / f"{dataset}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "dataset": dataset,
        "method": method,
        "score": score,
        "num_examples": len(records),
        "predictions_file": jsonl_path.name,
    }
    (run_dir / f"{dataset}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
