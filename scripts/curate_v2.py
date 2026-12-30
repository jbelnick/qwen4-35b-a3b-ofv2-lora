#!/usr/bin/env python3
"""Curate OpenFrontier-10K v2: coding-first + verified multi-turn tool-use + frontier STEM reasoning.

Fixes v1's non-coding essay skew and 0% multi-turn tool-use gap while maintaining
zero cross-split prompt overlap and optional 13-gram decontamination against held-out tasks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

DEFAULT_SEED = 20261225

STILL_RE = re.compile(r"(?m)^\s*Still\s+[a-z]+ing\b")
CTRL_STRINGS = (
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<function=",
)

BASH_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a shell command in the workspace and return stdout/stderr.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "Shell command to execute"}},
            "required": ["command"],
        },
    },
}

STR_REPLACE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "str_replace_editor",
        "description": "View, create, or edit files in the repository.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "enum": ["view", "create", "str_replace", "insert", "undo_edit"]},
                "path": {"type": "string"},
                "file_text": {"type": "string"},
                "old_str": {"type": "string"},
                "new_str": {"type": "string"},
                "insert_line": {"type": "integer"},
                "view_range": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["command", "path"],
        },
    },
}

SUBMIT_SCHEMA = {
    "type": "function",
    "function": {
        "name": "submit",
        "description": "Submit the final verified solution and end the task.",
        "parameters": {"type": "object", "properties": {}},
    },
}

TOOL_SCHEMAS_BY_NAME = {
    "bash": BASH_TOOL_SCHEMA,
    "str_replace_editor": STR_REPLACE_SCHEMA,
    "submit": SUBMIT_SCHEMA,
}

FUNC_BLOCK_RE = re.compile(r"<function=([a-zA-Z0-9_]+)>\s*(.*?)\s*</function>", re.S)
PARAM_RE = re.compile(r"<parameter=([a-zA-Z0-9_]+)>(.*?)</parameter>", re.S)


def flatten_content(val) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts = []
        for item in val:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(val)


def est_tokens(obj) -> int:
    return max(1, len(json.dumps(obj, ensure_ascii=False)) // 3)


def prompt_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def ngrams13(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    if len(words) < 13:
        return set()
    return {" ".join(words[i : i + 13]) for i in range(len(words) - 12)}


def load_suite12_ngrams(suite12_dir: Path | None) -> set[str]:
    if suite12_dir is None:
        return set()
    sys.path.insert(0, str(suite12_dir))
    import harness  # type: ignore[import-not-found]

    grams: set[str] = set()
    for _tid, task in harness.ALL_TASKS.items():
        grams |= ngrams13(task.get("prompt", ""))
        for content in (task.get("files") or {}).values():
            grams |= ngrams13(content)
    return grams


def curate_openfrontier_rows(v1_dir: Path, rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Return (coding_rows, stem_rows) from curated OpenFrontier-10K base splits."""
    all_clean = []
    for fname in ("sft_train.jsonl", "sft_val.jsonl"):
        for line in (v1_dir / fname).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if est_tokens(r["messages"]) > 5500:
                continue
            r["tools"] = []
            r["bucket"] = (
                "of10k_coding"
                if r["domain"] in ("terminal_code", "engineering_swe", "cyber")
                else "of10k_stem"
            )
            all_clean.append(r)

    coding = [r for r in all_clean if r["bucket"] == "of10k_coding"]
    stem_by_dom: dict[str, list[dict]] = {}
    for r in all_clean:
        if r["bucket"] == "of10k_stem":
            stem_by_dom.setdefault(r["domain"], []).append(r)

    stem_caps = {
        "ml_math": 380,
        "ai_research": 320,
        "calibration_style": 85,
        "omniscience_cal": 85,
        "ai_ml_research": 22,
        "low_refusal_aligned": 80,
    }
    stem = []
    for dom, cap in stem_caps.items():
        pool = list(stem_by_dom.get(dom, []))
        rng.shuffle(pool)
        stem.extend(pool[:cap])

    return coding, stem


def parse_xml_tool_calls(text: str) -> tuple[str, list[dict]] | None:
    """Parse XML <function=name><parameter=k>v</parameter></function> blocks into structured tool_calls."""
    matches = list(FUNC_BLOCK_RE.finditer(text))
    if not matches:
        return None
    tcs = []
    for m in matches:
        name = m.group(1)
        if name not in TOOL_SCHEMAS_BY_NAME:
            return None
        body = m.group(2)
        params: dict[str, object] = {}
        for pm in PARAM_RE.finditer(body):
            k = pm.group(1)
            v: object = pm.group(2).strip("\n")
            if k in ("insert_line",):
                try:
                    v = int(str(v).strip())
                except Exception:
                    return None
            elif k in ("view_range",):
                try:
                    v = json.loads(str(v).strip())
                except Exception:
                    return None
            params[k] = v
        tcs.append({"type": "function", "function": {"name": name, "arguments": params}})
    cleaned_text = FUNC_BLOCK_RE.sub("", text).strip()
    return cleaned_text, tcs


def curate_swesmith_rows(raw_tools_dir: Path, rng: random.Random) -> list[dict]:
    """Extract clean, resolved=True multi-turn SWE-smith trajectories <= 7600 est tokens."""
    out = []
    seen_ids: set[str] = set()
    sources = list(sorted(raw_tools_dir.glob("swe_smith_tool_*.parquet")))

    for p in sources:
        t = pq.read_table(p)
        has_resolved = "resolved" in t.column_names
        has_inst = "instance_id" in t.column_names
        for i in range(t.num_rows):
            if has_resolved and not t["resolved"][i].as_py():
                continue
            inst_id = str(t["instance_id"][i].as_py()) if has_inst else f"{p.stem}_{i}"
            if inst_id in seen_ids:
                continue
            raw_msgs = t["messages"][i].as_py()
            if isinstance(raw_msgs, str):
                raw_msgs = json.loads(raw_msgs)
            if not isinstance(raw_msgs, list) or len(raw_msgs) < 5:
                continue
            if sum(len(json.dumps(m)) for m in raw_msgs) > 32000:
                continue

            clean_msgs = []
            tools_used = set()
            bad = False
            saw_first_user = False
            for m in raw_msgs:
                role = m.get("role")
                if role not in ("system", "user", "assistant", "tool"):
                    bad = True
                    break
                content = flatten_content(m.get("content")).strip()
                thought = flatten_content(m.get("thought")).strip()

                if role == "system":
                    sys_clean = content.split("You have access to the following functions:")[0].strip()
                    sys_clean = sys_clean.split("---- BEGIN FUNCTION")[0].strip()
                    if not sys_clean:
                        sys_clean = (
                            "You are a helpful software engineering assistant that uses tools "
                            "to inspect, edit, and test code."
                        )
                    if any(cs in sys_clean for cs in CTRL_STRINGS):
                        bad = True
                        break
                    clean_msgs.append({"role": "system", "content": sys_clean})
                elif role == "user":
                    if any(cs in content for cs in CTRL_STRINGS):
                        bad = True
                        break
                    if (
                        saw_first_user
                        and clean_msgs
                        and clean_msgs[-1]["role"] == "assistant"
                        and clean_msgs[-1].get("tool_calls")
                    ):
                        clean_msgs.append({"role": "tool", "content": content})
                    else:
                        saw_first_user = True
                        clean_msgs.append({"role": "user", "content": content})
                elif role == "tool":
                    if any(cs in content for cs in CTRL_STRINGS):
                        bad = True
                        break
                    clean_msgs.append({"role": "tool", "content": content})
                elif role == "assistant":
                    tcs_raw = m.get("tool_calls") or []
                    tcs_clean = []
                    if tcs_raw:
                        for tc in tcs_raw:
                            fn = tc.get("function") or {}
                            name = fn.get("name")
                            if name not in TOOL_SCHEMAS_BY_NAME:
                                bad = True
                                break
                            tools_used.add(name)
                            args_raw = fn.get("arguments", "{}")
                            if isinstance(args_raw, str):
                                try:
                                    args_obj = json.loads(args_raw)
                                except Exception:
                                    bad = True
                                    break
                            elif isinstance(args_raw, dict):
                                args_obj = args_raw
                            else:
                                bad = True
                                break
                            tcs_clean.append(
                                {"type": "function", "function": {"name": name, "arguments": args_obj}}
                            )
                    elif "<function=" in content:
                        parsed = parse_xml_tool_calls(content)
                        if parsed is None:
                            bad = True
                            break
                        content, tcs_clean = parsed
                        for tc in tcs_clean:
                            tools_used.add(tc["function"]["name"])
                    if bad:
                        break
                    if any(cs in content or cs in thought for cs in CTRL_STRINGS):
                        bad = True
                        break
                    if STILL_RE.search(thought):
                        bad = True
                        break
                    if not thought and content and tcs_clean:
                        thought = content
                        content = ""
                    asst_msg: dict[str, object] = {
                        "role": "assistant",
                        "reasoning_content": thought,
                        "content": content,
                    }
                    if tcs_clean:
                        asst_msg["tool_calls"] = tcs_clean
                    clean_msgs.append(asst_msg)

            if bad or not tools_used:
                continue
            if clean_msgs[-1]["role"] != "assistant":
                continue

            tools_list = [TOOL_SCHEMAS_BY_NAME[n] for n in sorted(tools_used)]
            if est_tokens({"tools": tools_list, "messages": clean_msgs}) > 7600:
                continue

            seen_ids.add(inst_id)
            out.append(
                {
                    "id": f"swe_agent_{inst_id}",
                    "domain": "agentic_swe_tool",
                    "bucket": "agentic_swe_tool",
                    "reasoning_effort": "low",
                    "tools": tools_list,
                    "messages": clean_msgs,
                }
            )

    rng.shuffle(out)
    return out


def curate_terminal_tool_rows(raw_tools_dir: Path, rng: random.Random, limit: int = 450) -> list[dict]:
    """Convert clean text_to_terminal bash reasoning+tool_call rows into Qwen4 native bash tool format."""
    t = pq.read_table(raw_tools_dir / "text_to_terminal_0.parquet")
    out = []
    seen = set()
    indices = list(range(t.num_rows))
    rng.shuffle(indices)
    for i in indices:
        if len(out) >= limit:
            break
        msgs = t["messages"][i].as_py()
        if isinstance(msgs, str):
            msgs = json.loads(msgs)
        if len(msgs) != 4:
            continue
        roles = [m.get("role") for m in msgs]
        if roles != ["system", "user", "reasoning", "tool_call"]:
            continue
        user_txt = flatten_content(msgs[1].get("content")).strip()
        h = prompt_hash(user_txt)
        if h in seen or len(user_txt) < 12:
            continue

        reason_raw = flatten_content(msgs[2].get("content")).strip()
        reason = re.sub(r"^<think>\s*", "", reason_raw)
        reason = re.sub(r"\s*</think>$", "", reason).strip()
        tc_raw = flatten_content(msgs[3].get("content")).strip()
        m = re.match(r"^<tool_call>\s*(\{.*\})\s*</tool_call>$", tc_raw, re.S)
        if not m or not reason:
            continue
        try:
            tc_obj = json.loads(m.group(1))
        except Exception:
            continue
        args = tc_obj.get("arguments") or {}
        cmd = args.get("command")
        if not isinstance(cmd, str) or not cmd.strip():
            continue
        if any(cs in user_txt or cs in reason or cs in cmd for cs in CTRL_STRINGS):
            continue
        if STILL_RE.search(reason):
            continue

        clean_msgs = [
            {
                "role": "system",
                "content": (
                    "You are a helpful coding and terminal assistant. "
                    "Use the bash tool when executing shell commands."
                ),
            },
            {"role": "user", "content": user_txt},
            {
                "role": "assistant",
                "reasoning_content": reason,
                "content": "",
                "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": cmd}}}],
            },
        ]
        if est_tokens(clean_msgs) > 2500:
            continue
        seen.add(h)
        out.append(
            {
                "id": f"term_tool_{i}",
                "domain": "terminal_bash_tool",
                "bucket": "terminal_bash_tool",
                "reasoning_effort": "low" if len(reason) <= 900 else "high",
                "tools": [BASH_TOOL_SCHEMA],
                "messages": clean_msgs,
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Curate the Qwen4-35B-A3B-OFv2 SFT dataset splits.")
    ap.add_argument(
        "--v1-dir",
        type=Path,
        required=True,
        help="Directory containing sft_train.jsonl and sft_val.jsonl from curate_openfrontier_base.py.",
    )
    ap.add_argument(
        "--raw-tools-dir",
        type=Path,
        required=True,
        help="Directory containing text_to_terminal_0.parquet and swe_smith_tool_{1..4}.parquet.",
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for v2 JSONL splits.")
    ap.add_argument(
        "--suite12-dir",
        type=Path,
        default=None,
        help="Optional directory containing Suite 12 harness.py for 13-gram decontamination.",
    )
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--terminal-limit", type=int, default=450)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    suite_grams = load_suite12_ngrams(args.suite12_dir)
    if suite_grams:
        print(f"Loaded {len(suite_grams):,} benchmark 13-grams for decontamination check.")
    else:
        print("No --suite12-dir supplied; skipping optional benchmark 13-gram filter.")

    of_coding, of_stem = curate_openfrontier_rows(args.v1_dir, rng)
    swesmith = curate_swesmith_rows(args.raw_tools_dir, rng)
    term_tool = curate_terminal_tool_rows(args.raw_tools_dir, rng, limit=args.terminal_limit)

    combined = of_coding + of_stem + swesmith + term_tool

    deduped = []
    seen_hashes = set()
    leaks = 0
    for r in combined:
        user_text = "\n".join(m.get("content", "") for m in r["messages"] if m.get("role") == "user")
        h = prompt_hash(user_text)
        if h in seen_hashes:
            continue
        if suite_grams and (ngrams13(user_text) & suite_grams):
            leaks += 1
            continue
        seen_hashes.add(h)
        r["_phash"] = h
        deduped.append(r)

    by_bucket: dict[str, list[dict]] = {}
    for r in deduped:
        by_bucket.setdefault(r["bucket"], []).append(r)

    train_rows, val_rows = [], []
    for _b, rows in sorted(by_bucket.items()):
        rng.shuffle(rows)
        n_val = max(10, min(80, int(len(rows) * 0.10)))
        val_rows.extend(rows[:n_val])
        train_rows.extend(rows[n_val:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    train_hashes = {r["_phash"] for r in train_rows}
    val_hashes = {r["_phash"] for r in val_rows}
    assert len(train_hashes & val_hashes) == 0, "Train/val prompt hash leak!"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [("sft_v2_train.jsonl", train_rows), ("sft_v2_val.jsonl", val_rows)]:
        with (args.out_dir / name).open("w", encoding="utf-8") as f:
            for r in rows:
                out_r = {k: v for k, v in r.items() if k != "_phash"}
                f.write(json.dumps(out_r, ensure_ascii=False) + "\n")

    summary = {
        "seed": args.seed,
        "suite12_13gram_leaks_dropped": leaks,
        "train_val_prompt_overlap": 0,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_est_tokens": sum(est_tokens(r["messages"]) for r in train_rows),
        "train_buckets": dict(Counter(r["bucket"] for r in train_rows)),
        "val_buckets": dict(Counter(r["bucket"] for r in val_rows)),
        "train_domains": dict(Counter(r["domain"] for r in train_rows)),
        "train_efforts": dict(Counter(r["reasoning_effort"] for r in train_rows)),
        "train_with_tools": sum(1 for r in train_rows if r.get("tools")),
    }
    (args.out_dir / "curation_v2_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
