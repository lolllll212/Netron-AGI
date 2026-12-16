#!/usr/bin/env python3
"""Export ColdSink telemetry to SFT and turn-level DPO JSONL datasets.

Usage:
    python tools/export_coldsink_dataset.py --sink /path/to/sink.sqlite3 \
        --out-sft /path/to/sft.jsonl --out-dpo /path/to/dpo.jsonl \
        --max-root-cause-chars 800

SFT contains only verified ACCEPT steps. DPO pairs require the exact same
``prefix_sha256`` *and* byte-identical ``messages_json`` snapshot, so divergent
multi-turn episodes are never paired.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from early_agi.core.cold_sink import ColdSink

REJECTED_STAGES = frozenset(
    {
        "V0",
        "V1",
        "V2",
        "V3",
        "V4",
        "V5",
        "V6",
        "hunk_error",
        "format_error",
        "duplicate_read",
        "timeout",
    }
)


def _records(records):
    """Yield non-reproducer MODEL_STEP payloads only."""
    for record in records:
        payload = record.payload
        if payload.get("directive") != "MODEL_STEP":
            continue
        if payload.get("reproducer"):
            continue
        yield record


def _prompt_messages(payload: dict[str, Any]) -> list[dict[str, Any]] | None:
    raw = payload.get("messages_json")
    if not isinstance(raw, str) or not raw:
        return None
    try:
        messages = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(messages, list) or not messages:
        return None
    if any(not isinstance(item, dict) for item in messages):
        return None
    return messages


def _action(payload: dict[str, Any], max_root_cause_chars: int) -> dict[str, Any] | None:
    raw = payload.get("action_json")
    if not isinstance(raw, str) or not raw:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict):
        return None
    root_cause = value.get("root_cause", payload.get("root_cause", ""))
    if not isinstance(root_cause, str) or len(root_cause) > max_root_cause_chars:
        return None
    actions = value.get("actions")
    if not isinstance(actions, list):
        return None
    done = value.get("done", False)
    if not isinstance(done, bool):
        done = bool(done)
    return {"root_cause": root_cause, "actions": actions, "done": done}


def _accepted(payload: dict[str, Any]) -> bool:
    return payload.get("rejection_stage") == "ACCEPT"


def _rejected_stage(payload: dict[str, Any]) -> str | None:
    stage = payload.get("rejection_stage")
    return stage if stage in REJECTED_STAGES else None


def _prefix_matches(payload: dict[str, Any], messages_json: str) -> bool:
    prefix = payload.get("prefix_sha256")
    if not isinstance(prefix, str) or len(prefix) != 64:
        return False
    return hashlib.sha256(messages_json.encode("utf-8")).hexdigest() == prefix


def export_dataset(
    sink_path: str,
    out_sft: str | None,
    out_dpo: str | None,
    max_root_cause_chars: int = 800,
) -> dict[str, int]:
    """Export verified SFT episodes and exact-prefix turn-level DPO pairs."""
    with ColdSink(sink_path) as sink:
        records = list(sink.records(kinds=["solve_event"], oldest_first=True))

    model_steps = list(_records(records))
    by_run: dict[str, list[Any]] = defaultdict(list)
    for record in model_steps:
        run_id = getattr(record.scope, "run_id", None)
        if run_id:
            by_run[run_id].append(record)

    sft_count = 0
    dpo_count = 0

    # SFT: only steps whose attempt reached full verification (ACCEPT).
    if out_sft:
        seen_sft = set()
        with open(out_sft, "w", encoding="utf-8") as stream:
            for run_id, steps in by_run.items():
                if not steps or not _accepted(steps[-1].payload):
                    continue
                for record in steps:
                    payload = record.payload
                    if not _accepted(payload):
                        continue
                    messages = _prompt_messages(payload)
                    action = _action(payload, max_root_cause_chars)
                    if messages is None or action is None:
                        continue
                    assistant = json.dumps(action, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    key = (run_id, payload.get("prefix_sha256"), assistant)
                    if key in seen_sft:
                        continue
                    seen_sft.add(key)
                    example = {
                        "messages": [*messages, {"role": "assistant", "content": assistant}],
                        "prefix_sha256": payload.get("prefix_sha256"),
                        "run_id": run_id,
                    }
                    stream.write(json.dumps(example, ensure_ascii=False) + "\n")
                    sft_count += 1

    # DPO: identical prefix hash AND identical prompt snapshot.
    if out_dpo:
        by_prefix: dict[tuple[str, str], list[Any]] = defaultdict(list)
        for record in model_steps:
            payload = record.payload
            messages_json = payload.get("messages_json")
            if not isinstance(messages_json, str) or not messages_json:
                continue
            if not _prefix_matches(payload, messages_json):
                continue
            by_prefix[(payload["prefix_sha256"], messages_json)].append(record)

        seen_dpo = set()
        with open(out_dpo, "w", encoding="utf-8") as stream:
            for (prefix, messages_json), steps in by_prefix.items():
                accepted = [record for record in steps if _accepted(record.payload)]
                rejected = [
                    (record, stage)
                    for record in steps
                    if (stage := _rejected_stage(record.payload)) is not None
                ]
                if not accepted or not rejected:
                    continue
                messages = _prompt_messages({"messages_json": messages_json})
                if messages is None:
                    continue
                for accept in accepted:
                    chosen = _action(accept.payload, max_root_cause_chars)
                    if chosen is None:
                        continue
                    for reject, stage in rejected:
                        rejected_action = _action(reject.payload, max_root_cause_chars)
                        if rejected_action is None or rejected_action == chosen:
                            continue
                        key = (
                            prefix,
                            json.dumps(chosen, sort_keys=True),
                            json.dumps(rejected_action, sort_keys=True),
                            stage,
                        )
                        if key in seen_dpo:
                            continue
                        seen_dpo.add(key)
                        pair = {
                            "prefix_sha256": prefix,
                            "prompt_messages": messages,
                            "chosen_action": chosen,
                            "rejected_action": rejected_action,
                            "rejection_stage": stage,
                        }
                        stream.write(json.dumps(pair, ensure_ascii=False) + "\n")
                        dpo_count += 1

    return {"sft_episodes": sft_count, "dpo_pairs": dpo_count}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sink", required=True, help="Path to ColdSink SQLite database")
    parser.add_argument("--out-sft", help="Output SFT JSONL path")
    parser.add_argument("--out-dpo", help="Output turn-level DPO JSONL path")
    parser.add_argument(
        "--max-root-cause-chars",
        type=int,
        default=800,
        help="Maximum root_cause length for export (default: 800)",
    )
    args = parser.parse_args(argv)

    if not args.out_sft and not args.out_dpo:
        parser.error("at least one of --out-sft or --out-dpo is required")

    sink_path = Path(args.sink)
    if not sink_path.exists():
        print(f"Sink not found: {sink_path}", file=sys.stderr)
        return 1

    result = export_dataset(
        str(sink_path),
        args.out_sft,
        args.out_dpo,
        args.max_root_cause_chars,
    )
    print(f"Exported: {result['sft_episodes']} SFT episodes, {result['dpo_pairs']} DPO pairs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
