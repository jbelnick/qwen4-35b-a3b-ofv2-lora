#!/usr/bin/env python3
"""Curate aimar00/OpenFrontier-10K into clean Qwen4-35B-A3B SFT, DPO, and val splits.

Deterministic, read-only on source Parquet files. Emits Qwen4-native message dicts
with separate `reasoning_content` and `content` fields plus `reasoning_effort`
("low" or "high") so Qwen4ChatEncoder renders genuine `<think>` / `</think>`
control tokens and preserves low/high effort separation.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

# Matches summarized-thinking filler lines ("Still writing...", "Still working through...")
# without false-matching ordinary mid-sentence English ("while still running").
STILL_RE = re.compile(r"(?m)^\s*Still\s+[a-z]+ing\b")
THINK_RE = re.compile(r"^<think>\n(.*?)\n</think>\n\n(.*)$", re.DOTALL)
CONTROL_STRINGS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<think>",
    "</think>",
)
DROP_DOMAINS = {"long_context", "kernel"}
CLOSED_BOOK_SOURCE_SUBSTRS = (
    "swe-rebench",
    "swe-bench",
    "multi-swe-rl",
    "arvo-cybergym",
)


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def is_closed_book_source(source: str) -> bool:
    s = (source or "").lower()
    return any(sub in s for sub in CLOSED_BOOK_SOURCE_SUBSTRS)


def still_count(text: str) -> int:
    return len(STILL_RE.findall(text or ""))


def has_control_string(*parts: str) -> bool:
    for part in parts:
        if not part:
            continue
        for tok in CONTROL_STRINGS:
            if tok in part:
                return True
    return False


def est_tokens(chars: int) -> int:
    # Conservative code/math ratio so <=8192 est stays inside 8192 real tokens.
    return int((chars + 3.79) // 3.8)


def parse_think_message(content: str) -> tuple[str, str] | None:
    m = THINK_RE.match(content or "")
    if not m:
        return None
    reasoning, solution = m.group(1).strip(), m.group(2).strip()
    if not reasoning or not solution:
        return None
    return reasoning, solution


def assign_effort(reasoning: str, low_char_threshold: int) -> str:
    return "low" if len(reasoning) <= low_char_threshold else "high"


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Filter aimar00/OpenFrontier-10K into clean Qwen4-native base splits."
    )
    ap.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("./datasets/OpenFrontier-10K"),
        help="Local directory containing downloaded aimar00/OpenFrontier-10K files.",
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSONL splits.")
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--val-size", type=int, default=500)
    ap.add_argument("--max-est-tokens", type=int, default=8192)
    ap.add_argument("--max-still", type=int, default=0)
    ap.add_argument("--low-reasoning-chars", type=int, default=900)
    args = ap.parse_args()

    default_rows = pq.read_table(
        args.dataset_dir / "data/default/train-00000-of-00001.parquet"
    ).to_pylist()
    pref_rows = pq.read_table(
        args.dataset_dir / "data/preferences_clean/train-00000-of-00001.parquet"
    ).to_pylist()

    drop_reasons: collections.Counter[str] = collections.Counter()
    clean_sft_candidates: list[dict[str, Any]] = []

    for row in default_rows:
        domain = row["domain"]
        source = row["source"]
        prompt = (row["prompt"] or "").strip()
        reasoning = (row["reasoning"] or "").strip()
        solution = (row["solution"] or "").strip()

        if domain in DROP_DOMAINS:
            drop_reasons[f"domain:{domain}"] += 1
            continue
        if is_closed_book_source(source):
            drop_reasons["closed_book_swe_or_arvo"] += 1
            continue
        if not reasoning:
            drop_reasons["empty_reasoning"] += 1
            continue
        if not prompt or not solution:
            drop_reasons["empty_prompt_or_solution"] += 1
            continue
        if still_count(reasoning) > args.max_still or still_count(solution) > args.max_still:
            drop_reasons["still_filler"] += 1
            continue
        if has_control_string(prompt, reasoning, solution):
            drop_reasons["contains_qwen4_control_token"] += 1
            continue

        total_chars = len(prompt) + len(reasoning) + len(solution)
        etok = est_tokens(total_chars)
        if etok > args.max_est_tokens:
            drop_reasons["exceeds_max_est_tokens"] += 1
            continue

        effort = assign_effort(reasoning, args.low_reasoning_chars)
        clean_sft_candidates.append(
            {
                "id": row["id"],
                "prompt_hash": prompt_hash(prompt),
                "domain": domain,
                "source": source,
                "teacher": row["model"],
                "difficulty": row["difficulty"],
                "reasoning_effort": effort,
                "est_tokens": etok,
                "messages": [
                    {"role": "user", "content": prompt},
                    {
                        "role": "assistant",
                        "reasoning_content": reasoning,
                        "content": solution,
                    },
                ],
            }
        )

    # Filter preference pairs first so we know which prompt hashes are usable for DPO.
    dpo_drop_reasons: collections.Counter[str] = collections.Counter()
    clean_dpo_candidates: list[dict[str, Any]] = []

    for row in pref_rows:
        domain = row["domain"]
        source = row["source"]
        reason = row["rejected_reason"] or ""
        prompt = (row["prompt"] or "").strip()

        if domain in DROP_DOMAINS:
            dpo_drop_reasons[f"domain:{domain}"] += 1
            continue
        if is_closed_book_source(source):
            dpo_drop_reasons["closed_book_swe_or_arvo"] += 1
            continue
        if reason.startswith("loop_detected:") or reason == "trace_loop":
            dpo_drop_reasons["loop_detected_or_trace_loop"] += 1
            continue

        chosen_parsed = parse_think_message(row["chosen"][1]["content"])
        rejected_parsed = parse_think_message(row["rejected"][1]["content"])
        if not chosen_parsed or not rejected_parsed:
            dpo_drop_reasons["unparseable_or_empty_think"] += 1
            continue

        c_reas, c_sol = chosen_parsed
        r_reas, r_sol = rejected_parsed

        if (
            still_count(c_reas) > args.max_still
            or still_count(c_sol) > args.max_still
            or still_count(r_reas) > args.max_still
            or still_count(r_sol) > args.max_still
        ):
            dpo_drop_reasons["still_filler"] += 1
            continue
        if has_control_string(prompt, c_reas, c_sol, r_reas, r_sol):
            dpo_drop_reasons["contains_qwen4_control_token"] += 1
            continue

        max_chars = max(
            len(prompt) + len(c_reas) + len(c_sol),
            len(prompt) + len(r_reas) + len(r_sol),
        )
        etok = est_tokens(max_chars)
        if etok > args.max_est_tokens:
            dpo_drop_reasons["exceeds_max_est_tokens"] += 1
            continue

        effort = assign_effort(c_reas, args.low_reasoning_chars)
        clean_dpo_candidates.append(
            {
                "id": row["id"],
                "prompt_hash": prompt_hash(prompt),
                "domain": domain,
                "source": source,
                "rejected_reason": reason,
                "chosen_model": row["chosen_model"],
                "rejected_model": row["rejected_model"],
                "reasoning_effort": effort,
                "est_tokens": etok,
                "prompt": [{"role": "user", "content": prompt}],
                "chosen": [
                    {
                        "role": "assistant",
                        "reasoning_content": c_reas,
                        "content": c_sol,
                    }
                ],
                "rejected": [
                    {
                        "role": "assistant",
                        "reasoning_content": r_reas,
                        "content": r_sol,
                    }
                ],
            }
        )

    # Stratified validation split across unique prompt hashes from clean_sft_candidates.
    rng = random.Random(args.seed)
    by_domain: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for item in clean_sft_candidates:
        by_domain[item["domain"]].append(item)

    total_clean = len(clean_sft_candidates)
    val_hashes: set[str] = set()
    domain_targets: dict[str, int] = {}
    allocated = 0
    for dom in sorted(by_domain):
        n = len(by_domain[dom])
        t = max(1, round(args.val_size * n / total_clean))
        t = min(t, n)
        domain_targets[dom] = t
        allocated += t

    for dom in sorted(by_domain, key=lambda d: len(by_domain[d]), reverse=True):
        if allocated == args.val_size:
            break
        if allocated > args.val_size and domain_targets[dom] > 1:
            domain_targets[dom] -= 1
            allocated -= 1
        elif allocated < args.val_size and domain_targets[dom] < len(by_domain[dom]):
            domain_targets[dom] += 1
            allocated += 1

    for dom in sorted(by_domain):
        items = list(by_domain[dom])
        rng.shuffle(items)
        for item in items[: domain_targets[dom]]:
            val_hashes.add(item["prompt_hash"])

    dpo_train = [r for r in clean_dpo_candidates if r["prompt_hash"] not in val_hashes]
    dpo_val = [r for r in clean_dpo_candidates if r["prompt_hash"] in val_hashes]
    dpo_train_hashes = {r["prompt_hash"] for r in dpo_train}

    sft_val = [r for r in clean_sft_candidates if r["prompt_hash"] in val_hashes]
    sft_train = [
        r
        for r in clean_sft_candidates
        if r["prompt_hash"] not in val_hashes and r["prompt_hash"] not in dpo_train_hashes
    ]
    sft_held_for_dpo = [
        r
        for r in clean_sft_candidates
        if r["prompt_hash"] not in val_hashes and r["prompt_hash"] in dpo_train_hashes
    ]

    rng.shuffle(sft_train)
    rng.shuffle(dpo_train)

    sft_train_h = {r["prompt_hash"] for r in sft_train}
    sft_val_h = {r["prompt_hash"] for r in sft_val}
    dpo_train_h = {r["prompt_hash"] for r in dpo_train}
    assert sft_train_h.isdisjoint(sft_val_h), "SFT train/val prompt overlap!"
    assert dpo_train_h.isdisjoint(sft_val_h), "DPO train/val prompt overlap!"
    assert sft_train_h.isdisjoint(dpo_train_h), "SFT train / DPO train prompt overlap!"

    write_jsonl(args.out_dir / "sft_train.jsonl", sft_train)
    write_jsonl(args.out_dir / "sft_val.jsonl", sft_val)
    write_jsonl(args.out_dir / "dpo_train.jsonl", dpo_train)
    write_jsonl(args.out_dir / "dpo_val.jsonl", dpo_val)

    summary = {
        "source_dataset": str(args.dataset_dir),
        "seed": args.seed,
        "max_est_tokens": args.max_est_tokens,
        "max_still": args.max_still,
        "low_reasoning_chars": args.low_reasoning_chars,
        "sft_raw_rows": len(default_rows),
        "sft_drop_reasons": dict(sorted(drop_reasons.items())),
        "sft_clean_total": len(clean_sft_candidates),
        "sft_train_rows": len(sft_train),
        "sft_val_rows": len(sft_val),
        "sft_held_out_for_dpo_rows": len(sft_held_for_dpo),
        "sft_train_est_tokens_total": sum(r["est_tokens"] for r in sft_train),
        "sft_train_effort_counts": dict(
            collections.Counter(r["reasoning_effort"] for r in sft_train)
        ),
        "sft_train_domains": dict(
            sorted(collections.Counter(r["domain"] for r in sft_train).items())
        ),
        "sft_train_teachers": dict(
            sorted(collections.Counter(r["teacher"] for r in sft_train).items())
        ),
        "sft_val_domains": dict(
            sorted(collections.Counter(r["domain"] for r in sft_val).items())
        ),
        "dpo_raw_rows": len(pref_rows),
        "dpo_drop_reasons": dict(sorted(dpo_drop_reasons.items())),
        "dpo_train_rows": len(dpo_train),
        "dpo_train_unique_prompts": len(dpo_train_h),
        "dpo_val_rows": len(dpo_val),
        "dpo_train_domains": dict(
            sorted(collections.Counter(r["domain"] for r in dpo_train).items())
        ),
        "dpo_train_rejected_reasons": dict(
            sorted(collections.Counter(r["rejected_reason"] for r in dpo_train).items())
        ),
        "leakage_checks": {
            "sft_train_vs_val_overlap": 0,
            "dpo_train_vs_val_overlap": 0,
            "sft_train_vs_dpo_train_overlap": 0,
        },
    }
    summary_path = args.out_dir / "curation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
