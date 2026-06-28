#!/usr/bin/env python3
"""Summarize mini-swe-agent trajectories from the vLLM/SWE-bench run."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _usage(message: dict) -> dict:
    response = message.get("extra", {}).get("response", {})
    return response.get("usage") or {}


def summarize(path: Path) -> dict:
    data = json.loads(path.read_text())
    messages = data.get("messages", [])
    assistant = [m for m in messages if m.get("role") == "assistant"]
    tools = [m for m in messages if m.get("role") == "tool"]
    commands = []
    failed_tool_calls = 0
    output_bytes = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for msg in assistant:
        for action in msg.get("extra", {}).get("actions", []):
            if "command" in action:
                commands.append(action["command"])
        usage = _usage(msg)
        total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
        total_completion_tokens += int(usage.get("completion_tokens") or 0)

    for msg in tools:
        raw = msg.get("extra", {}).get("raw_output")
        if raw is None:
            raw = msg.get("content", "")
        output_bytes += len(str(raw).encode("utf-8", errors="ignore"))
        if msg.get("extra", {}).get("returncode", 0) != 0:
            failed_tool_calls += 1

    exit_messages = [m for m in messages if m.get("role") == "exit"]
    exit_info = exit_messages[-1].get("extra", {}) if exit_messages else {}

    return {
        "trajectory": str(path),
        "exit_status": exit_info.get("exit_status"),
        "submission_bytes": len((exit_info.get("submission") or "").encode()),
        "llm_calls": len(assistant),
        "tool_calls": len(tools),
        "failed_tool_calls": failed_tool_calls,
        "tool_output_bytes": output_bytes,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "total_tokens": total_prompt_tokens + total_completion_tokens,
        "commands": commands,
    }


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: summarize_trajectory.py TRAJ_JSON OUTPUT_JSON", file=sys.stderr)
        return 2
    summary = summarize(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
