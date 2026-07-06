import argparse
import json

import torch

from run_longbench import (
    NO_CHAT_DATASETS,
    build_eos_token_ids,
    make_prompt,
    parse_args,
    parse_dataset_list,
    score_records,
    strip_thinking,
    truncate_inputs,
    write_dataset_outputs,
)


class FakeTokenizer:
    eos_token_id = 2
    pad_token_id = 0
    model_max_length = 6

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=None):
        assert tokenize is False
        assert add_generation_prompt is True
        assert enable_thinking is False
        suffix = "<assistant>" if add_generation_prompt else ""
        return f"<user>{messages[0]['content']}{suffix}"

    def convert_tokens_to_ids(self, token):
        if token == "<|im_end|>":
            return 99
        return -1


class FakeModel:
    config = argparse.Namespace(max_position_embeddings=8)


def test_parse_dataset_list_rejects_unknown_dataset():
    try:
        parse_dataset_list("qasper,missing")
    except ValueError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("parse_dataset_list should reject unknown datasets")


def test_parse_args_uses_qwen3_stable_method_defaults():
    args = parse_args(["--method", "capkv", "--model_path", "/tmp/model", "--datasets", "qasper"])

    assert args.tau == 1.0
    assert args.alpha == 0.7
    assert args.diversity_anchor_count == 512
    assert args.structural_mode == "query_top1"
    assert args.selection_mode == "topk"
    assert args.rerank_anchor_count == 128
    assert args.rerank_penalty == 0.2


def test_make_prompt_uses_chat_template_except_no_chat_datasets():
    tokenizer = FakeTokenizer()
    example = {"context": "ctx", "input": "question"}
    template = "{context}::{input}"

    chat_prompt = make_prompt(tokenizer, "qasper", example, template)
    raw_prompt = make_prompt(tokenizer, next(iter(NO_CHAT_DATASETS)), example, template)

    assert chat_prompt == "<user>ctx::question<assistant>"
    assert raw_prompt == "ctx::question"


def test_truncate_inputs_keeps_prefix_and_suffix_tokens():
    tokenized = {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]),
        "attention_mask": torch.ones(1, 10, dtype=torch.long),
    }

    truncated = truncate_inputs(tokenized, FakeTokenizer(), FakeModel())

    assert torch.equal(truncated["input_ids"], torch.tensor([[1, 2, 3, 8, 9, 10]]))
    assert torch.equal(truncated["attention_mask"], torch.ones(1, 6, dtype=torch.long))


def test_build_eos_token_ids_includes_im_end_when_available():
    assert build_eos_token_ids(FakeTokenizer()) == [2, 99]


def test_strip_thinking_keeps_answer_after_reasoning_block():
    assert strip_thinking("<think>\nreasoning\n</think>\n\nfinal answer") == "final answer"


def test_score_records_uses_copied_longbench_scorer():
    records = [{"pred": "wrong answer", "answers": ["answer"], "all_classes": None}]

    assert score_records("qasper", records) == 66.67


def test_write_dataset_outputs_creates_jsonl_and_summary(tmp_path):
    records = [{"pred": "answer", "answers": ["answer"], "all_classes": None}]

    write_dataset_outputs(tmp_path, "qasper", "fullkv", records, 100.0)

    summary = json.loads((tmp_path / "qasper.json").read_text())
    jsonl_record = json.loads((tmp_path / "qasper.jsonl").read_text().strip())
    assert summary["score"] == 100.0
    assert summary["predictions_file"] == "qasper.jsonl"
    assert jsonl_record["pred"] == "answer"
