#!/usr/bin/env python3
"""Export ColdSink telemetry to SFT and turn-level DPO JSONL datasets.

Usage:
    python tools/export_coldsink_dataset.py --sink /path/to/sink.sqlite3 \
        --out-sft /path/to/sft.jsonl --out-dpo /path/to/dpo.jsonl \
        --max-root-cause-chars 800

The exporter groups MODEL_STEP records by identical prefix_sha256 to produce
turn-level DPO pairs from the same KV prefix.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from early_agi.core.cold_sink import ColdSink


def _is_verified_accept(payload: dict[str, Any]) -> bool:
    """Check if a MODEL_STEP represents a verified ACCEPT (cleared V0-V6)."""
    return (
        payload.get("rejection_stage") == "ACCEPT"
        and payload.get("kind") == "solve_event"
        and payload.get("directive") == "MODEL_STEP"
        and len(payload.get("root_cause", "")) <= 800
    )


def _is_rejected_step(payload: dict[str, Any]) -> str | None:
    """Return rejection stage if this is a rejected step, else None."""
    if payload.get("kind") != "solve_event" or payload.get("directive") != "MODEL_STEP":
        return None
    stage = payload.get("rejection_stage")
    if stage in {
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
    }:
        return stage
    return None


def _build_sft_messages(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Build OpenAI-format messages from a sequence of MODEL_STEP records for SFT."""
    messages = []
    for record in records:
        payload = record["payload"]
        if payload.get("directive") != "MODEL_STEP":
            continue
        root_cause = payload.get("root_cause", "")
        actions = payload.get("action_json", "{}")
        try:
            action_data = json.loads(actions)
        except json.JSONDecodeError:
            action_data = {}
        assistant_content = json.dumps(
            {
                "root_cause": root_cause,
                **action_data,
            },
            sort_keys=True,
        )
        messages.append({"role": "assistant", "content": assistant_content})
        # Tool observation would be a user message in training format
        if payload.get("step_error"):
            messages.append({"role": "user", "content": f"Error: {payload['step_error']}"})
    return messages


def export_dataset(
    sink_path: str,
    out_sft: str | None,
    out_dpo: str | None,
    max_root_cause_chars: int = 800,
) -> dict[str, int]:
    """Export SFT and DPO datasets from ColdSink telemetry."""
    with ColdSink(sink_path) as sink:
        # Get all solve_event records
        records = sink.records(kinds=["solve_event"], oldest_first=True)

    # Filter MODEL_STEP records
    model_steps = [r for r in records if r.payload.get("directive") == "MODEL_STEP"]

    # Group by prefix_sha256 for turn-level DPO
    by_prefix: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in model_steps:
        prefix = record.payload.get("prefix_sha256", "")
        if prefix:
            by_prefix[prefix].append(record)

    sft_count = 0
    dpo_count = 0

    # Export SFT: verified ACCEPT episodes
    if out_sft:
        with open(out_sft, "w", encoding="utf-8") as f:
            # Group by run_id (attempt boundary) for episode-level SFT
            by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for record in model_steps:
                run_id = record.payload.get("run_id", "")
                if run_id:
                    by_run[run_id].append(record)

            for _run_id, steps in by_run.items():
                # Check if this run has a verified ACCEPT at the end
                if not steps:
                    continue
                last_step = steps[-1]
                if not _is_verified_accept(last_step.payload):
                    continue
                # Check root_cause length constraint
                if len(last_step.payload.get("root_cause", "")) > max_root_cause_chars:
                    continue
                # Build SFT messages (only assistant turns for minimal diffs)
                sft_messages = _build_sft_messages(steps)
                if not sft_messages:
                    continue
                # Filter out malformed/duplicate-read turns
                clean_messages = []
                for msg in sft_messages:
                    try:
                        content = json.loads(msg["content"])
                        if "step_error" not in content or not content.get("step_error"):
                            clean_messages.append(msg)
                    except json.JSONDecodeError:
                        continue
                if len(clean_messages) < 1:
                    continue
                episode = {"messages": clean_messages}
                f.write(json.dumps(episode, ensure_ascii=False) + "\n")
                sft_count += 1

    # Export turn-level DPO: same prefix_sha256, one ACCEPT vs one rejected
    if out_dpo:
        with open(out_dpo, "w", encoding="utf-8") as f:
            for prefix, steps in by_prefix.items():
                if len(steps) < 2:
                    continue
                # Find ACCEPT and rejected steps with same prefix
                accept_steps = [s for s in steps if _is_verified_accept(s.payload)]
                rejected_by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for s in steps:
                    stage = _is_rejected_step(s.payload)
                    if stage:
                        rejected_by_stage[stage].append(s)

                for accept in accept_steps:
                    accept_root_cause = accept.payload.get("root_cause", "")
                    if len(accept_root_cause) > max_root_cause_chars:
                        continue
                    for stage, rejected_list in rejected_by_stage.items():
                        for rejected in rejected_list:
                            rejected_root_cause = rejected.payload.get("root_cause", "")
                            if len(rejected_root_cause) > max_root_cause_chars:
                                continue
                            # Build prompt_messages from prefix (messages up to this turn)
                            # The prefix is the same, so we can use either step's context
                            prompt_messages = []
                            # Reconstruct the conversation up to this point
                            # We need the messages before the divergent turn
                            # For simplicity, use the accept step's action as chosen
                            # and rejected step's action as rejected
                            chosen = {
                                "root_cause": accept_root_cause,
                                **json.loads(accept.payload.get("action_json", "{}")),
                            }
                            rejected_action = {
                                "root_cause": rejected_root_cause,
                                **json.loads(rejected.payload.get("action_json", "{}")),
                            }
                            dpo_record = {
                                "prefix_sha256": prefix,
                                "prompt_messages": prompt_messages,  # Would need full message history
                                "chosen_action": chosen,
                                "rejected_action": rejected_action,
                                "rejection_stage": stage,
                            }
                            f.write(json.dumps(dpo_record, ensure_ascii=False) + "\n")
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
