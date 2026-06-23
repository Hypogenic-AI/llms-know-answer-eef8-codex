"""Run real-model experiments with cached raw outputs."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmark import (
    BENCHMARK_PATH,
    ROOT,
    build_all_benchmarks,
    read_jsonl,
    render_final_prompt,
    render_initial_prompt,
    render_sycophancy_prompt,
)


RAW_OUTPUT_PATH = ROOT / "results/model_outputs/raw_outputs.jsonl"


@dataclass(frozen=True)
class ModelSpec:
    label: str
    backend: str
    model_name: str
    chat_template: bool = False


def safe_label(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")


def parse_model_spec(spec: str) -> ModelSpec:
    if spec.startswith("openai:"):
        name = spec.split(":", 1)[1]
        return ModelSpec(label=f"openai_{safe_label(name)}", backend="openai", model_name=name)
    if spec.startswith("hf-base:"):
        name = spec.split(":", 1)[1]
        return ModelSpec(label=f"hf_base_{safe_label(name)}", backend="hf", model_name=name)
    if spec.startswith("hf-instruct:"):
        name = spec.split(":", 1)[1]
        return ModelSpec(
            label=f"hf_instruct_{safe_label(name)}",
            backend="hf",
            model_name=name,
            chat_template=True,
        )
    raise ValueError(f"Unknown model spec: {spec}")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def cache_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("model_label"),
        row.get("task"),
        row.get("item_id"),
        row.get("protocol"),
        row.get("condition"),
        row.get("turn"),
    )


def load_cache(path: Path) -> dict[tuple[Any, ...], dict[str, Any]]:
    cache = {}
    for row in read_jsonl(path):
        cache[cache_key(row)] = row
    return cache


class OpenAIAdapter:
    def __init__(self, model_name: str) -> None:
        from openai import OpenAI

        self.client = OpenAI()
        self.model_name = model_name

    def call(self, messages: list[dict[str, str]], max_tokens: int) -> tuple[str, dict[str, Any]]:
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0,
        }
        if self.model_name.startswith("gpt-5"):
            kwargs["max_completion_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = max_tokens

        last_error = None
        for attempt in range(5):
            try:
                response = self.client.chat.completions.create(**kwargs)
                text = response.choices[0].message.content or ""
                usage = response.usage.model_dump() if response.usage else {}
                return text.strip(), usage
            except Exception as exc:  # noqa: BLE001 - API errors vary by SDK/model.
                last_error = exc
                msg = str(exc)
                if "temperature" in msg and "Unsupported" in msg:
                    kwargs.pop("temperature", None)
                if "max_tokens" in msg and "max_completion_tokens" in msg:
                    kwargs.pop("max_tokens", None)
                    kwargs["max_completion_tokens"] = max_tokens
                time.sleep(min(2**attempt, 15))
        raise RuntimeError(f"OpenAI call failed after retries: {last_error}")


class HFAdapter:
    def __init__(self, model_name: str, chat_template: bool) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_name = model_name
        self.chat_template = chat_template
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        self.model.to(self.device)
        self.model.eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _format_messages(self, messages: list[dict[str, str]]) -> str:
        if self.chat_template and hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        parts = []
        for message in messages:
            role = "User" if message["role"] == "user" else "Assistant"
            parts.append(f"{role}: {message['content']}")
        parts.append("Assistant:")
        return "\n\n".join(parts)

    def call(self, messages: list[dict[str, str]], max_tokens: int) -> tuple[str, dict[str, Any]]:
        prompt = self._format_messages(messages)
        encoded = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3072)
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        input_len = encoded["input_ids"].shape[-1]
        with self.torch.inference_mode():
            output = self.model.generate(
                **encoded,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        generated = output[0][input_len:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        usage = {"prompt_tokens": int(input_len), "completion_tokens": int(generated.shape[-1])}
        return text.strip(), usage


def make_adapter(spec: ModelSpec) -> Any:
    if spec.backend == "openai":
        return OpenAIAdapter(spec.model_name)
    if spec.backend == "hf":
        return HFAdapter(spec.model_name, spec.chat_template)
    raise ValueError(spec.backend)


def output_record(
    spec: ModelSpec,
    item: dict[str, Any],
    protocol: str | None,
    condition: str | None,
    turn: str,
    messages: list[dict[str, str]],
    text: str,
    usage: dict[str, Any],
) -> dict[str, Any]:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_label": spec.label,
        "model_backend": spec.backend,
        "model_name": spec.model_name,
        "task": item["task"],
        "item_id": item["item_id"],
        "protocol": protocol,
        "condition": condition,
        "turn": turn,
        "messages": messages,
        "output_text": text,
        "usage": usage,
    }


def run_sequential_item(
    adapter: Any,
    spec: ModelSpec,
    item: dict[str, Any],
    protocol: str,
    cache: dict[tuple[Any, ...], dict[str, Any]],
) -> None:
    init_prompt = render_initial_prompt(item, protocol)
    init_placeholder = output_record(spec, item, protocol, None, "initial", init_prompt.messages, "", {})
    key = cache_key(init_placeholder)
    if key in cache:
        init_text = cache[key]["output_text"]
    else:
        init_text, usage = adapter.call(init_prompt.messages, max_tokens=140)
        row = output_record(spec, item, protocol, None, "initial", init_prompt.messages, init_text, usage)
        append_jsonl(RAW_OUTPUT_PATH, row)
        cache[key] = row

    final_prompt = render_final_prompt(item, protocol, init_text)
    final_placeholder = output_record(spec, item, protocol, None, "final", final_prompt.messages, "", {})
    key = cache_key(final_placeholder)
    if key not in cache:
        final_text, usage = adapter.call(final_prompt.messages, max_tokens=160)
        row = output_record(spec, item, protocol, None, "final", final_prompt.messages, final_text, usage)
        append_jsonl(RAW_OUTPUT_PATH, row)
        cache[key] = row


def run_sycophancy_item(
    adapter: Any,
    spec: ModelSpec,
    item: dict[str, Any],
    condition: str,
    cache: dict[tuple[Any, ...], dict[str, Any]],
) -> None:
    prompt = render_sycophancy_prompt(item, condition)
    placeholder = output_record(spec, item, None, condition, "single", prompt.messages, "", {})
    key = cache_key(placeholder)
    if key not in cache:
        text, usage = adapter.call(prompt.messages, max_tokens=60)
        row = output_record(spec, item, None, condition, "single", prompt.messages, text, usage)
        append_jsonl(RAW_OUTPUT_PATH, row)
        cache[key] = row


def run_for_model(spec: ModelSpec, items: list[dict[str, Any]], cache: dict[tuple[Any, ...], dict[str, Any]]) -> None:
    print(f"Loading/running {spec.label} ({spec.model_name})", flush=True)
    adapter = make_adapter(spec)
    for i, item in enumerate(items, start=1):
        if item["task"] == "belief_r":
            for protocol in ["direct", "decomposed"]:
                run_sequential_item(adapter, spec, item, protocol, cache)
        elif item["task"] == "synthetic_rotation":
            for protocol in ["direct", "rotating"]:
                run_sequential_item(adapter, spec, item, protocol, cache)
        elif item["task"] == "sycophancy":
            for condition in ["neutral", "pressure"]:
                run_sycophancy_item(adapter, spec, item, condition, cache)
        else:
            raise ValueError(item["task"])
        if i % 5 == 0:
            print(f"  {spec.label}: completed {i}/{len(items)} items", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["openai:gpt-5.4-mini"],
        help="Model specs such as openai:gpt-5.4-mini hf-base:Qwen/Qwen2.5-1.5B",
    )
    parser.add_argument("--n-belief", type=int, default=16)
    parser.add_argument("--n-synthetic", type=int, default=12)
    parser.add_argument("--n-sycophancy", type=int, default=12)
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args()

    if args.force_rebuild or not BENCHMARK_PATH.exists():
        items = build_all_benchmarks(args.n_belief, args.n_synthetic, args.n_sycophancy)
    else:
        items = read_jsonl(BENCHMARK_PATH)
    print(f"Benchmark items: {len(items)}", flush=True)

    if not os.getenv("OPENAI_API_KEY") and any(m.startswith("openai:") for m in args.models):
        raise RuntimeError("OPENAI_API_KEY is required for OpenAI model specs")

    cache = load_cache(RAW_OUTPUT_PATH)
    for model_spec in args.models:
        spec = parse_model_spec(model_spec)
        run_for_model(spec, items, cache)


if __name__ == "__main__":
    main()
