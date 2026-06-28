#!/usr/bin/env python3
"""Export mini-swe-agent trajectory turns as lightweight trace JSONL."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path


def h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: export_mini_swe_trace.py TRAJ_JSON OUT_JSONL", file=sys.stderr)
        return 2
    traj = Path(sys.argv[1])
    out = Path(sys.argv[2])
    data = json.loads(traj.read_text())
    session_id = os.environ.get("MINI_SWE_SESSION_ID") or traj.stem
    model_name = os.environ.get("MINI_SWE_MODEL") or "unknown"
    records = []
    last_llm_node = None
    llm_idx = 0
    tool_idx = 0
    for msg in data.get("messages", []):
        role = msg.get("role")
        if role == "assistant":
            llm_idx += 1
            node_id = f"llm_{llm_idx:03d}"
            usage = msg.get("extra", {}).get("response", {}).get("usage", {})
            content = msg.get("content") or ""
            actions = msg.get("extra", {}).get("actions", [])
            rec = {
                "record_type": "llm_call",
                "session_id": session_id,
                "node_id": node_id,
                "parent_node_ids": [last_llm_node] if last_llm_node else [],
                "role": "coder",
                "model": model_name,
                "phase": "unknown",
                "prompt_text_hash": h(json.dumps(msg.get("extra", {}).get("response", {}), sort_keys=True)),
                "prompt_blocks": [
                    {
                        "block_id": f"{node_id}_assistant_content",
                        "block_type": "branch_private_history",
                        "token_len": int(usage.get("completion_tokens") or 0),
                        "text_hash": h(content),
                    }
                ],
                "input_tokens": int(usage.get("prompt_tokens") or 0),
                "output_tokens": int(usage.get("completion_tokens") or 0),
                "start_time": None,
                "first_token_time": None,
                "end_time": msg.get("extra", {}).get("timestamp"),
                "error": None,
                "reused_prefix_tokens": None,
                "kv_bytes_estimated": None,
                "next_role_prediction": None,
                "workflow_depth": llm_idx,
                "branch_id": "main",
                "is_on_critical_path": True,
                "actions": actions,
            }
            records.append(rec)
            last_llm_node = node_id
        elif role == "tool":
            tool_idx += 1
            raw = msg.get("extra", {}).get("raw_output")
            if raw is None:
                raw = msg.get("content") or ""
            rec = {
                "record_type": "tool_call",
                "session_id": session_id,
                "node_id": f"tool_{tool_idx:03d}",
                "parent_node_id": last_llm_node,
                "role": "coder",
                "tool_type": "shell",
                "args_hash": None,
                "start_time": None,
                "end_time": msg.get("extra", {}).get("timestamp"),
                "output_bytes": len(str(raw).encode("utf-8", errors="ignore")),
                "success": msg.get("extra", {}).get("returncode", 1) == 0,
                "next_llm_node_id": f"llm_{llm_idx + 1:03d}",
                "tool_output_block_id": f"tool_{tool_idx:03d}_output",
                "hot_state_bytes_before_tool": None,
                "hot_state_bytes_for_next_llm": None,
                "returncode": msg.get("extra", {}).get("returncode"),
            }
            records.append(rec)
    out.write_text("\n".join(json.dumps(r, sort_keys=True) for r in records) + "\n")
    print(f"wrote {len(records)} records to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
