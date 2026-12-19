#!/usr/bin/env python3
"""LLM judge: rates a sample of pairs with the criteria and levels of the "judge" section.

The judge receives the passage, the question and the answer, marks each criterion with one of the
levels and justifies the marks that are not the first level. It should come from a different
organization than the generator. The marks are not printed, so human annotators stay blind to them.

Input: a JSON list (or {"items": [...]}) of {"id", "passage", "question", "answer"}.
Output: {"config", "ratings": [{"id", <criteria>..., "justification", ...}]}; a failed item gets "error".
Progress: <output>.progress.jsonl; running again continues where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from common import Config, chat, fill, load_json, local_url, log, read_progress, require_model, write_json

MAX_OUTPUT_TOKENS = 8192


def judge_item(item: dict, args: argparse.Namespace, system: str, template: str, settings: dict,
               schema: dict) -> dict[str, Any]:
    prompt = fill(template, passage=item["passage"], question=item["question"], answer=item["answer"])
    payload = {
        "model": args.model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "stream": False,
        "format": schema,
        "think": args.think,
        "keep_alive": "10m",
        "options": {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k, "min_p": args.min_p,
                    "seed": args.seed, "num_ctx": args.num_ctx, "num_predict": MAX_OUTPUT_TOKENS},
    }
    result: dict[str, Any] = {"id": item["id"]}
    try:
        response = chat(args.ollama_url, payload, args.timeout)
    except Exception as error:  # recorded, retried on the next run
        result["error"] = f"call: {error}"
        return result
    content = response.get("message", {}).get("content", "")
    try:
        parsed = json.loads(content) if isinstance(content, str) and content.strip() else {}
    except json.JSONDecodeError:
        parsed = {}
    result.update(prompt_tokens=response.get("prompt_eval_count") or 0, output_tokens=response.get("eval_count") or 0)
    criteria, levels = settings["criteria"], settings["levels"]
    if result["prompt_tokens"] + result["output_tokens"] >= args.num_ctx:
        result["error"] = "context_exceeded"  # Ollama silently cuts longer prompts
    elif response.get("done_reason") == "length":
        result["error"] = f"output_over_{MAX_OUTPUT_TOKENS}_tokens"
    elif not all(parsed.get(c) in levels for c in criteria):
        result["error"] = "invalid_answer"
    else:
        result.update({c: parsed[c] for c in criteria})
        result["justification"] = parsed.get(settings["justification_key"], "")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sample_json", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    # Any model served by Ollama can replace the default (the case study used qwen3:14b). The sampling defaults are
    # the ones its model card recommends for the thinking mode; use the recommendations of the model you choose.
    parser.add_argument("--model", default="qwen3:14b")
    parser.add_argument("--think", action=argparse.BooleanOptionalAction, default=True,
                        help="Reasoning mode, on by default as in the case study. Use --no-think with a model "
                             "that has no reasoning mode, or every item fails.")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-ctx", type=int, default=16384)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    args = parser.parse_args()

    config = Config(args.config)
    settings = config.section("judge")
    system, template = config.text("judge", "system_prompt"), config.text("judge", "user_prompt")
    criteria = settings["criteria"]
    schema = {
        "type": "object",
        "properties": {**{c: {"type": "string", "enum": settings["levels"]} for c in criteria},
                       settings["justification_key"]: {"type": "string"}},
        "required": criteria + [settings["justification_key"]],
        "additionalProperties": False,
    }
    data = load_json(args.sample_json)
    items = data["items"] if isinstance(data, dict) else data

    run_config = {k: getattr(args, k) for k in ("model", "think", "temperature", "top_p", "top_k", "min_p", "seed",
                                                 "num_ctx")}
    fingerprint = hashlib.sha256(json.dumps([run_config, system, template, schema], ensure_ascii=False)
                                 .encode("utf-8")).hexdigest()[:16]
    progress_path = args.output.with_name(args.output.name + ".progress.jsonl")
    done = {}
    for record in read_progress(progress_path):
        if record.get("config") == fingerprint and "error" not in record:
            done[record["id"]] = record
    log(f"Items: {len(items)} | already rated: {sum(i['id'] in done for i in items)}")

    if any(i["id"] not in done for i in items):
        args.ollama_url = local_url(args.ollama_url)
        args.model = require_model(args.ollama_url, args.model)
    results = []
    with progress_path.open("a", encoding="utf-8") as progress:
        for number, item in enumerate(items, start=1):
            if item["id"] not in done:
                done[item["id"]] = {**judge_item(item, args, system, template, settings, schema), "config": fingerprint}
                progress.write(json.dumps(done[item["id"]], ensure_ascii=False) + "\n")
                progress.flush()
                log(f"[{number}/{len(items)}] {item['id']}: {done[item['id']].get('error', 'ok')}")
            results.append({k: v for k, v in done[item["id"]].items() if k != "config"})

    write_json(args.output, {"config": {**run_config, "fingerprint": fingerprint}, "ratings": results})
    log(f"Done: {sum('error' not in r for r in results)} rated, {sum('error' in r for r in results)} with error")


if __name__ == "__main__":
    main()
