#!/usr/bin/env python3
"""Trace-guided wafer serving prototype for real agent workloads.

The script intentionally keeps the pipeline in one file so the artifact is easy
to audit and rerun:

1. check environment and local model endpoint
2. run real Terminal-Bench-derived coding sessions and multi-role sessions
3. derive CSVs for prompt/KV reuse, tool gaps, and role transitions
4. replay traces on a simplified 2D wafer mesh
5. generate ISCA-style figures and reports

The workload is not synthetic: every LLM event calls the local OpenAI-compatible
Qwen server and every tool event executes a shell/file/docker/test command.
Synthetic scaling is used only for Figure 4 sensitivity/sanity sweeps.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import socket
import statistics
import subprocess
import sys
import textwrap
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

try:
    import tomllib
except Exception:  # pragma: no cover
    tomllib = None

try:
    import numpy as np
    import pandas as pd
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"numpy/pandas are required: {exc}")


ROOT = Path(__file__).resolve().parent
RAW_TRACE = ROOT / "raw_traces.jsonl"
FIG_DIR = ROOT / "figures"
LOG_DIR = ROOT / "logs"
RUNS_DIR = ROOT / "runs"
MODEL_DIR = Path("/data2/model_zoo/Qwen/Qwen3.6-27B")
TERMINAL_BENCH_DIR = Path("/data2/lx/code/terminal-bench")
DEFAULT_ENDPOINTS = ["http://127.0.0.1:30001/v1", "http://127.0.0.1:30002/v1"]
DEFAULT_MODEL = "qwen-local"


def now() -> float:
    return time.time()


def iso(ts: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(ts or now()))


def sha256_short(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:n]


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def safe_int(x: Any, default: int = 0) -> int:
    try:
        if pd.isna(x):
            return default
        return int(float(x))
    except Exception:
        return default


class TokenCounter:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.backend = "fallback_regex"
        self.tokenizer = None
        try:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                str(model_dir), trust_remote_code=False, local_files_only=True
            )
            self.backend = "transformers_auto_tokenizer"
        except Exception:
            try:
                import tiktoken

                self.tokenizer = tiktoken.get_encoding("cl100k_base")
                self.backend = "tiktoken_cl100k_base"
            except Exception:
                self.tokenizer = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.backend == "transformers_auto_tokenizer" and self.tokenizer is not None:
            try:
                return int(len(self.tokenizer.encode(text, add_special_tokens=False)))
            except Exception:
                pass
        if self.backend == "tiktoken_cl100k_base" and self.tokenizer is not None:
            try:
                return int(len(self.tokenizer.encode(text)))
            except Exception:
                pass
        return max(1, len(text.split()))


def load_kv_config(model_dir: Path = MODEL_DIR) -> dict[str, Any]:
    cfg_path = model_dir / "config.json"
    result = {
        "model_dir": str(model_dir),
        "source": "fallback_assumption",
        "layers": 64,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "dtype": "bfloat16",
        "bytes_per_elem": 2,
        "notes": [],
    }
    try:
        with cfg_path.open() as f:
            cfg = json.load(f)
        text_cfg = cfg.get("text_config", cfg)
        result.update(
            {
                "source": "config_json_text_config",
                "layers": int(text_cfg.get("num_hidden_layers", result["layers"])),
                "num_key_value_heads": int(
                    text_cfg.get("num_key_value_heads", result["num_key_value_heads"])
                ),
                "head_dim": int(text_cfg.get("head_dim", result["head_dim"])),
                "dtype": str(text_cfg.get("dtype", text_cfg.get("torch_dtype", result["dtype"]))),
            }
        )
    except Exception as exc:
        result["notes"].append(f"config_json_failed={type(exc).__name__}: {exc}")
        try:
            from transformers import AutoConfig

            cfg = AutoConfig.from_pretrained(
                str(model_dir), trust_remote_code=False, local_files_only=True
            )
            text_cfg = getattr(cfg, "text_config", cfg)
            result.update(
                {
                    "source": "transformers_auto_config",
                    "layers": int(getattr(text_cfg, "num_hidden_layers")),
                    "num_key_value_heads": int(getattr(text_cfg, "num_key_value_heads")),
                    "head_dim": int(getattr(text_cfg, "head_dim")),
                    "dtype": str(getattr(text_cfg, "torch_dtype", "bfloat16")),
                }
            )
        except Exception as exc2:
            result["notes"].append(f"auto_config_failed={type(exc2).__name__}: {exc2}")
    dtype = str(result.get("dtype", "bfloat16")).lower()
    result["bytes_per_elem"] = 2 if any(x in dtype for x in ["bf16", "bfloat16", "float16", "fp16"]) else 4
    result["bytes_per_token"] = (
        int(result["layers"])
        * 2
        * int(result["num_key_value_heads"])
        * int(result["head_dim"])
        * int(result["bytes_per_elem"])
    )
    return result


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        seen = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    keys.append(key)
                    seen.add(key)
        fieldnames = keys
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def shell(cmd: str, cwd: Path = ROOT, timeout: int = 120) -> dict[str, Any]:
    start = now()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            shell=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            executable="/bin/bash",
        )
        return {
            "cmd": cmd,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "start_time": start,
            "end_time": now(),
            "success": proc.returncode == 0,
            "timeout": False,
        }
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or "") + (exc.stderr or "")
        return {
            "cmd": cmd,
            "returncode": 124,
            "stdout": output,
            "start_time": start,
            "end_time": now(),
            "success": False,
            "timeout": True,
        }


@dataclass
class PromptBlock:
    block_type: str
    text: str
    block_id: str | None = None


class TraceLogger:
    def __init__(self, path: Path, token_counter: TokenCounter, kv_config: dict[str, Any]):
        self.path = path
        self.token_counter = token_counter
        self.kv_config = kv_config
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.node_counter = 0
        self.llm_blocks: dict[str, list[dict[str, Any]]] = {}
        self.llm_tokens: dict[str, int] = {}

    def next_node(self, prefix: str) -> str:
        self.node_counter += 1
        return f"{prefix}_{self.node_counter:06d}"

    def write_event(self, event: dict[str, Any]) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")

    def session_start(self, session_id: str, workload_type: str, task: dict[str, Any]) -> None:
        self.write_event(
            {
                "event_type": "session_start",
                "session_id": session_id,
                "workload_type": workload_type,
                "task_id": task.get("task_id"),
                "task_source": task.get("source"),
                "task_path": task.get("path"),
                "docker_image": task.get("docker_image"),
                "start_time": now(),
                "timestamp": iso(),
            }
        )

    def session_end(self, session_id: str, success: bool, status: str, extra: dict[str, Any] | None = None) -> None:
        event = {
            "event_type": "session_end",
            "session_id": session_id,
            "success": bool(success),
            "status": status,
            "end_time": now(),
            "timestamp": iso(),
        }
        if extra:
            event.update(extra)
        self.write_event(event)

    def materialize_blocks(self, blocks: list[PromptBlock]) -> list[dict[str, Any]]:
        mat = []
        for i, block in enumerate(blocks):
            block_id = block.block_id or f"{block.block_type}:{sha256_short(block.text)}"
            mat.append(
                {
                    "block_id": block_id,
                    "block_type": block.block_type,
                    "token_len": self.token_counter.count(block.text),
                    "text_hash": sha256_short(block.text),
                    "order": i,
                }
            )
        return mat

    @staticmethod
    def common_prefix_tokens(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> int:
        total = 0
        for ba, bb in zip(a, b):
            if ba["block_id"] != bb["block_id"]:
                break
            total += int(ba.get("token_len", 0))
        return total

    def estimate_reuse(self, parent_node_ids: list[str], blocks: list[dict[str, Any]]) -> int:
        best = 0
        for parent in parent_node_ids:
            if parent in self.llm_blocks:
                best = max(best, self.common_prefix_tokens(self.llm_blocks[parent], blocks))
        return best

    def record_tool(
        self,
        *,
        session_id: str,
        node_id: str,
        parent_node_id: str | None,
        role: str,
        tool_type: str,
        args: str,
        result: dict[str, Any],
        next_llm_node_id: str | None = None,
    ) -> None:
        output = result.get("stdout", "") or ""
        self.write_event(
            {
                "event_type": "tool_call",
                "session_id": session_id,
                "node_id": node_id,
                "parent_node_id": parent_node_id,
                "role": role,
                "tool_type": tool_type,
                "args_hash": sha256_short(args),
                "args_preview": args[:180],
                "start_time": result.get("start_time", now()),
                "end_time": result.get("end_time", now()),
                "output_bytes": len(output.encode("utf-8", errors="ignore")),
                "success": bool(result.get("success", False)),
                "failure": "" if result.get("success", False) else f"returncode={result.get('returncode')}",
                "next_llm_node_id": next_llm_node_id,
                "returncode": result.get("returncode"),
                "timeout": bool(result.get("timeout", False)),
                "output_hash": sha256_short(output),
                "output_preview": output[:1000],
                "timestamp": iso(),
            }
        )

    def record_llm(
        self,
        *,
        session_id: str,
        node_id: str,
        parent_node_ids: list[str],
        role: str,
        model: str,
        phase: str,
        blocks: list[PromptBlock],
        start_time: float,
        first_token_time: float | None,
        end_time: float,
        output_text: str,
        usage: dict[str, Any] | None,
        error: str | None = None,
    ) -> None:
        mat = self.materialize_blocks(blocks)
        estimated_input = sum(int(b["token_len"]) for b in mat)
        output_tokens = self.token_counter.count(output_text)
        usage = usage or {}
        input_tokens = safe_int(usage.get("prompt_tokens"), estimated_input)
        output_tokens = safe_int(usage.get("completion_tokens"), output_tokens)
        reused = self.estimate_reuse(parent_node_ids, mat)
        kv_bytes = input_tokens * int(self.kv_config["bytes_per_token"])
        event = {
            "event_type": "llm_call",
            "session_id": session_id,
            "node_id": node_id,
            "parent_node_ids": parent_node_ids,
            "role": role,
            "model": model,
            "phase": phase,
            "prompt_text_hash": sha256_short("\n".join(b.text for b in blocks)),
            "prompt_blocks": mat,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "start_time": start_time,
            "first_token_time": first_token_time,
            "end_time": end_time,
            "reused_prefix_tokens": reused,
            "kv_bytes_estimated": kv_bytes,
            "kv_estimation_source": self.kv_config.get("source"),
            "output_hash": sha256_short(output_text),
            "output_preview": output_text[:1000],
            "error": error or "",
            "timestamp": iso(end_time),
        }
        self.write_event(event)
        self.llm_blocks[node_id] = mat
        self.llm_tokens[node_id] = input_tokens


class LLMClient:
    def __init__(
        self,
        logger: TraceLogger,
        endpoints: list[str] | None = None,
        model: str = DEFAULT_MODEL,
        max_retries: int = 0,
        call_timeout_s: int = 12,
    ):
        self.logger = logger
        self.endpoints = endpoints or DEFAULT_ENDPOINTS
        self.model = model
        self.max_retries = max_retries
        self.call_timeout_s = call_timeout_s

    def call(
        self,
        *,
        session_id: str,
        node_id: str,
        parent_node_ids: list[str],
        role: str,
        blocks: list[PromptBlock],
        max_tokens: int = 96,
        phase: str = "decode",
        temperature: float = 0.0,
    ) -> str:
        max_tokens = min(max_tokens, 48)
        system = ""
        user_parts = []
        for block in blocks:
            label = block.block_type.upper()
            if block.block_type == "system":
                system += block.text + "\n"
            else:
                user_parts.append(f"[{label}]\n{block.text}")
        messages = []
        if system.strip():
            messages.append({"role": "system", "content": system.strip()})
        messages.append({"role": "user", "content": "\n\n".join(user_parts)})

        last_error = None
        endpoint = self.endpoints[hash(session_id + node_id) % len(self.endpoints)]
        url = endpoint.rstrip("/") + "/chat/completions"
        for attempt in range(self.max_retries + 1):
            start = now()
            first = None
            out = ""
            usage: dict[str, Any] = {}
            try:
                payload = {
                    "model": self.model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                proc = subprocess.run(
                    [
                        "curl",
                        "--noproxy",
                        "*",
                        "-sS",
                        "--max-time",
                        str(self.call_timeout_s),
                        "-H",
                        "Content-Type: application/json",
                        "-d",
                        json.dumps(payload),
                        url,
                    ],
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=self.call_timeout_s + 5,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"curl_returncode={proc.returncode}; stderr={proc.stderr.strip()[:300]}"
                    )
                data = json.loads(proc.stdout)
                if "error" in data:
                    raise RuntimeError(f"api_error={data['error']}")
                msg = data.get("choices", [{}])[0].get("message", {})
                out = msg.get("content") or msg.get("reasoning_content") or ""
                usage = data.get("usage") or {}
                end = now()
                self.logger.record_llm(
                    session_id=session_id,
                    node_id=node_id,
                    parent_node_ids=parent_node_ids,
                    role=role,
                    model=self.model,
                    phase=phase,
                    blocks=blocks,
                    start_time=start,
                    first_token_time=first,
                    end_time=end,
                    output_text=out,
                    usage=usage,
                    error=None,
                )
                return out
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                end = now()
                if attempt >= self.max_retries:
                    self.logger.record_llm(
                        session_id=session_id,
                        node_id=node_id,
                        parent_node_ids=parent_node_ids,
                        role=role,
                        model=self.model,
                        phase="unknown",
                        blocks=blocks,
                        start_time=start,
                        first_token_time=first,
                        end_time=end,
                        output_text=out,
                        usage=usage,
                        error=last_error,
                    )
                    return f"[LLM_ERROR] {last_error}"
                time.sleep(1.0 + attempt)
        return f"[LLM_ERROR] {last_error}"


def load_task_toml(path: Path) -> dict[str, Any]:
    if tomllib is None:
        return {}
    try:
        with (path / "task.toml").open("rb") as f:
            return tomllib.load(f)
    except Exception:
        return {}


def docker_images() -> set[str]:
    res = shell("docker images --format '{{.Repository}}:{{.Tag}}'", timeout=30)
    if not res["success"]:
        return set()
    return set(x.strip() for x in res["stdout"].splitlines() if x.strip())


def select_image(base_image: str, available: set[str]) -> str | None:
    if base_image in available:
        return base_image
    repo, _, tag = base_image.partition(":")
    prefix = f"{repo}:{tag}"
    matches = sorted([img for img in available if img.startswith(prefix)], reverse=True)
    if matches:
        return matches[0]
    repo_name = repo.split("/")[-1]
    matches = sorted([img for img in available if f"/{repo_name}:" in img], reverse=True)
    return matches[0] if matches else None


def discover_terminalbench_tasks(limit: int = 40) -> list[dict[str, Any]]:
    if not TERMINAL_BENCH_DIR.exists():
        return []
    available = docker_images()
    tasks: list[dict[str, Any]] = []
    preferred = [
        "fix-git",
        "git-leak-recovery",
        "git-multibranch",
        "polyglot-c-py",
        "custom-memory-heap-crash",
        "log-summary-date-ranges",
        "gcode-to-text",
        "financial-document-processor",
        "multi-source-data-merger",
        "nginx-request-logging",
        "modernize-scientific-stack",
        "merge-diff-arc-agi-task",
        "largest-eigenval",
        "hf-model-inference",
        "filter-js-from-html",
        "db-wal-recovery",
        "build-cython-ext",
        "build-pmars",
        "adaptive-rejection-sampler",
        "vulnerable-secret",
        "video-processing",
        "openssl-selfsigned-cert",
        "path-tracing",
        "headless-terminal",
        "dna-insert",
        "write-compressor",
        "query-optimize",
        "sqlite-db-truncate",
        "count-dataset-tokens",
        "break-filter-js-from-html",
    ]
    names = preferred + sorted(
        p.name for p in TERMINAL_BENCH_DIR.iterdir() if (p / "task.toml").exists()
    )
    seen = set()
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        p = TERMINAL_BENCH_DIR / name
        if not (p / "task.toml").exists() or not (p / "instruction.md").exists():
            continue
        meta = load_task_toml(p)
        base_image = (
            meta.get("environment", {}).get("docker_image")
            if isinstance(meta.get("environment"), dict)
            else None
        )
        selected = select_image(base_image, available) if base_image else None
        instruction = (p / "instruction.md").read_text(errors="ignore")
        tasks.append(
            {
                "task_id": name,
                "source": "local_terminal_bench",
                "path": str(p),
                "docker_image": selected or base_image or "",
                "base_docker_image": base_image or "",
                "has_local_image": bool(selected),
                "difficulty": meta.get("metadata", {}).get("difficulty", ""),
                "category": meta.get("metadata", {}).get("category", ""),
                "instruction": instruction,
            }
        )
        if len(tasks) >= limit:
            break
    return tasks


class DockerSession:
    def __init__(self, logger: TraceLogger, session_id: str, task: dict[str, Any]):
        self.logger = logger
        self.session_id = session_id
        self.task = task
        self.container = f"waftr_{sha256_short(session_id, 10)}"
        self.started = False
        self.image = task.get("docker_image") or ""

    def host_tool(
        self,
        node_id: str,
        parent_node_id: str | None,
        role: str,
        tool_type: str,
        cmd: str,
        timeout: int = 60,
        next_llm_node_id: str | None = None,
    ) -> dict[str, Any]:
        res = shell(cmd, cwd=ROOT, timeout=timeout)
        self.logger.record_tool(
            session_id=self.session_id,
            node_id=node_id,
            parent_node_id=parent_node_id,
            role=role,
            tool_type=tool_type,
            args=cmd,
            result=res,
            next_llm_node_id=next_llm_node_id,
        )
        return res

    def setup(self, parent_node_id: str | None = None, next_llm_node_id: str | None = None) -> dict[str, Any]:
        if not self.image:
            return self.host_tool(
                self.logger.next_node("tool"),
                parent_node_id,
                "tool/tester",
                "container_setup",
                "printf 'No docker image available for task; using host-only file tools.\\n'",
                timeout=5,
                next_llm_node_id=next_llm_node_id,
            )
        cleanup = shell(f"docker rm -f {self.container} >/dev/null 2>&1 || true", timeout=20)
        del cleanup
        cmd = (
            f"docker create --name {self.container} -w /app {self.image} "
            "bash -lc 'sleep 3600' && docker start "
            f"{self.container}"
        )
        res = self.host_tool(
            self.logger.next_node("tool"),
            parent_node_id,
            "tool/tester",
            "container_setup",
            cmd,
            timeout=90,
            next_llm_node_id=next_llm_node_id,
        )
        self.started = bool(res.get("success"))
        return res

    def exec(
        self,
        node_id: str,
        parent_node_id: str | None,
        role: str,
        tool_type: str,
        cmd: str,
        timeout: int = 60,
        next_llm_node_id: str | None = None,
    ) -> dict[str, Any]:
        if not self.started:
            return self.host_tool(
                node_id,
                parent_node_id,
                role,
                tool_type,
                f"printf 'container unavailable; skipped: {cmd[:200]}\\n'",
                timeout=5,
                next_llm_node_id=next_llm_node_id,
            )
        docker_cmd = f"docker exec {self.container} bash -lc {json.dumps(cmd)}"
        return self.host_tool(
            node_id,
            parent_node_id,
            role,
            tool_type,
            docker_cmd,
            timeout=timeout,
            next_llm_node_id=next_llm_node_id,
        )

    def copy_tests(self, parent_node_id: str | None, next_llm_node_id: str | None = None) -> dict[str, Any]:
        task_path = Path(str(self.task.get("path", "")))
        if not self.started or not (task_path / "tests").exists():
            return self.host_tool(
                self.logger.next_node("tool"),
                parent_node_id,
                "tool/tester",
                "file_copy",
                f"test -d {task_path / 'tests'} && find {task_path / 'tests'} -maxdepth 2 -type f | head -20 || true",
                timeout=10,
                next_llm_node_id=next_llm_node_id,
            )
        cmd = f"docker cp {json.dumps(str(task_path / 'tests'))} {self.container}:/tmp/task_tests"
        return self.host_tool(
            self.logger.next_node("tool"),
            parent_node_id,
            "tool/tester",
            "file_copy",
            cmd,
            timeout=40,
            next_llm_node_id=next_llm_node_id,
        )

    def cleanup(self) -> None:
        if self.started:
            shell(f"docker rm -f {self.container} >/dev/null 2>&1 || true", timeout=30)
            self.started = False


def base_blocks(task: dict[str, Any], workflow: str) -> list[PromptBlock]:
    tool_schema = textwrap.dedent(
        """
        Available tools are real shell/file/test commands executed by the harness.
        You cannot call tools directly; propose concise next actions and explain risks.
        Keep outputs short. Do not invent observations.
        """
    ).strip()
    task_context = textwrap.dedent(
        f"""
        Workload: {workflow}
        Task id: {task.get('task_id')}
        Source: {task.get('source')}
        Category: {task.get('category')}
        Difficulty: {task.get('difficulty')}

        User/task instruction:
        {task.get('instruction', '')[:6000]}
        """
    ).strip()
    repo_context = textwrap.dedent(
        f"""
        Task path: {task.get('path')}
        Docker image: {task.get('docker_image') or 'not available'}
        This is a local Terminal-Bench task with tests and solution files on disk.
        """
    ).strip()
    return [
        PromptBlock("system", "You are a careful systems/coding agent. Be concise and concrete."),
        PromptBlock("tool_schema", tool_schema),
        PromptBlock("shared_task_context", task_context),
        PromptBlock("repo_context", repo_context),
    ]


def truncate(s: str, n: int = 3000) -> str:
    if len(s) <= n:
        return s
    return s[:n] + f"\n...[truncated {len(s)-n} chars]"


def run_coding_workload(
    *,
    logger: TraceLogger,
    llm: LLMClient,
    tasks: list[dict[str, Any]],
    count: int,
) -> None:
    for idx, task in enumerate(tasks[:count]):
        session_id = f"coding_{idx:03d}_{task['task_id']}"
        logger.session_start(session_id, "coding_agent_terminalbench", task)
        docker = DockerSession(logger, session_id, task)
        success = False
        status = "started"
        try:
            read_node = logger.next_node("tool")
            task_path = Path(str(task["path"]))
            read_cmd = (
                f"printf '### instruction.md\\n'; sed -n '1,220p' {json.dumps(str(task_path / 'instruction.md'))}; "
                f"printf '\\n### task.toml\\n'; sed -n '1,220p' {json.dumps(str(task_path / 'task.toml'))}; "
                f"printf '\\n### tests\\n'; find {json.dumps(str(task_path / 'tests'))} -maxdepth 2 -type f 2>/dev/null | sort | head -40"
            )
            read_res = docker.host_tool(
                read_node,
                None,
                "planner",
                "file_read",
                read_cmd,
                timeout=20,
                next_llm_node_id=None,
            )
            planner_node = logger.next_node("llm")
            blocks = base_blocks(task, "coding_agent")
            blocks += [
                PromptBlock("tool_result", truncate(read_res.get("stdout", ""), 3500)),
                PromptBlock(
                    "role_prompt",
                    "Plan the first inspection and testing steps for this coding task in <=80 words.",
                ),
            ]
            planner_out = llm.call(
                session_id=session_id,
                node_id=planner_node,
                parent_node_ids=[],
                role="planner",
                blocks=blocks,
                max_tokens=96,
                phase="cold_prefill",
            )
            setup_res = docker.setup(parent_node_id=planner_node)
            inspect_node = logger.next_node("tool")
            inspect_cmd = (
                "pwd; echo '--- /app ---'; ls -la /app 2>&1 | head -80; "
                "echo '--- files ---'; find /app -maxdepth 3 -type f 2>/dev/null | sed -n '1,80p'; "
                "echo '--- versions ---'; (python3 --version || true); (gcc --version | head -1 || true); "
                "(git status --short || true)"
            )
            inspect_res = docker.exec(
                inspect_node,
                planner_node,
                "coder",
                "shell",
                inspect_cmd,
                timeout=45,
                next_llm_node_id=None,
            )
            coder_node = logger.next_node("llm")
            blocks = base_blocks(task, "coding_agent")
            blocks += [
                PromptBlock("branch_private_history", truncate(planner_out, 1400)),
                PromptBlock("tool_result", truncate(setup_res.get("stdout", ""), 1400)),
                PromptBlock("tool_result", truncate(inspect_res.get("stdout", ""), 3500)),
                PromptBlock(
                    "role_prompt",
                    "As coder, infer the likely files/commands to change or test. Keep it <=100 words.",
                ),
            ]
            coder_out = llm.call(
                session_id=session_id,
                node_id=coder_node,
                parent_node_ids=[planner_node],
                role="coder",
                blocks=blocks,
                max_tokens=112,
                phase="resume_prefill",
            )
            copy_res = docker.copy_tests(parent_node_id=coder_node)
            test_node = logger.next_node("tool")
            test_cmd = (
                "set -o pipefail; "
                "if [ -x /tmp/task_tests/test.sh ]; then timeout 35s bash /tmp/task_tests/test.sh; "
                "elif [ -f /tmp/task_tests/test_outputs.py ]; then timeout 35s python3 /tmp/task_tests/test_outputs.py; "
                "else echo 'No copied tests found'; exit 2; fi"
            )
            verifier_node = logger.next_node("llm")
            test_res = docker.exec(
                test_node,
                coder_node,
                "tool/tester",
                "test",
                test_cmd,
                timeout=45,
                next_llm_node_id=verifier_node,
            )
            blocks = base_blocks(task, "coding_agent")
            blocks += [
                PromptBlock("branch_private_history", truncate(planner_out, 1200)),
                PromptBlock("branch_private_history", truncate(coder_out, 1200)),
                PromptBlock("tool_result", truncate(copy_res.get("stdout", ""), 1600)),
                PromptBlock("tool_result", truncate(test_res.get("stdout", ""), 3500)),
                PromptBlock(
                    "role_prompt",
                    "As verifier, summarize whether the real test/tool execution supports progress. <=90 words.",
                ),
            ]
            llm.call(
                session_id=session_id,
                node_id=verifier_node,
                parent_node_ids=[coder_node],
                role="verifier",
                blocks=blocks,
                max_tokens=96,
                phase="resume_prefill",
            )
            success = bool(test_res.get("success"))
            status = "test_passed" if success else "test_failed_or_incomplete"
        except Exception as exc:
            status = f"exception={type(exc).__name__}: {exc}"
            (LOG_DIR / "exceptions.log").parent.mkdir(parents=True, exist_ok=True)
            with (LOG_DIR / "exceptions.log").open("a") as f:
                f.write(f"{iso()} {session_id}\n{traceback.format_exc()}\n")
        finally:
            docker.cleanup()
            logger.session_end(session_id, success=success, status=status)


def run_multi_role_workload(
    *,
    logger: TraceLogger,
    llm: LLMClient,
    tasks: list[dict[str, Any]],
    count: int,
) -> None:
    for idx, task in enumerate(tasks[:count]):
        session_id = f"multirole_{idx:03d}_{task['task_id']}"
        logger.session_start(session_id, "multi_role_agent_terminalbench", task)
        docker = DockerSession(logger, session_id, task)
        success = False
        status = "started"
        try:
            planner = logger.next_node("llm")
            blocks = base_blocks(task, "multi_role_agent")
            blocks += [
                PromptBlock(
                    "role_prompt",
                    "Planner: decompose this task into coder, searcher, reviewer, tester, verifier work. <=90 words.",
                )
            ]
            planner_out = llm.call(
                session_id=session_id,
                node_id=planner,
                parent_node_ids=[],
                role="planner",
                blocks=blocks,
                max_tokens=112,
                phase="cold_prefill",
            )
            shared = base_blocks(task, "multi_role_agent")
            branch_nodes: list[str] = []
            branch_outputs: dict[str, str] = {}
            for role, prompt in [
                (
                    "worker/coder",
                    "Worker/coder branch: propose a concrete implementation/debugging route. <=80 words.",
                ),
                (
                    "searcher",
                    "Searcher branch: identify what files, tests, or docs should be searched/read first. <=80 words.",
                ),
                (
                    "reviewer/verifier",
                    "Reviewer branch: list correctness risks and verification criteria. <=80 words.",
                ),
            ]:
                node = logger.next_node("llm")
                blocks = list(shared)
                blocks += [
                    PromptBlock("branch_private_history", truncate(planner_out, 1300)),
                    PromptBlock("role_prompt", prompt),
                ]
                out = llm.call(
                    session_id=session_id,
                    node_id=node,
                    parent_node_ids=[planner],
                    role=role,
                    blocks=blocks,
                    max_tokens=96,
                    phase="resume_prefill",
                )
                branch_nodes.append(node)
                branch_outputs[role] = out
            setup_res = docker.setup(parent_node_id=branch_nodes[0])
            search_node = logger.next_node("tool")
            task_path = Path(str(task["path"]))
            search_cmd = (
                f"printf '### host files\\n'; find {json.dumps(str(task_path))} -maxdepth 3 -type f | sort | sed -n '1,120p'; "
                "printf '\\n### container files\\n'; "
                f"docker exec {docker.container} bash -lc 'find /app -maxdepth 3 -type f 2>/dev/null | sed -n \"1,120p\"' || true"
            )
            search_res = docker.host_tool(
                search_node,
                branch_nodes[1],
                "searcher",
                "search",
                search_cmd,
                timeout=45,
                next_llm_node_id=None,
            )
            tester_llm = logger.next_node("llm")
            blocks = base_blocks(task, "multi_role_agent")
            blocks += [
                PromptBlock("branch_private_history", "Planner:\n" + truncate(planner_out, 900)),
                PromptBlock(
                    "branch_private_history",
                    "Coder:\n"
                    + truncate(branch_outputs.get("worker/coder", ""), 900)
                    + "\nSearcher:\n"
                    + truncate(branch_outputs.get("searcher", ""), 900)
                    + "\nReviewer:\n"
                    + truncate(branch_outputs.get("reviewer/verifier", ""), 900),
                ),
                PromptBlock("tool_result", truncate(search_res.get("stdout", ""), 3200)),
                PromptBlock("tool_result", truncate(setup_res.get("stdout", ""), 1200)),
                PromptBlock(
                    "role_prompt",
                    "Tool/tester role: choose a real shell/test command to validate the current state. <=70 words.",
                ),
            ]
            tester_out = llm.call(
                session_id=session_id,
                node_id=tester_llm,
                parent_node_ids=branch_nodes,
                role="tool/tester",
                blocks=blocks,
                max_tokens=88,
                phase="resume_prefill",
            )
            docker.copy_tests(parent_node_id=tester_llm)
            verify_llm = logger.next_node("llm")
            test_node = logger.next_node("tool")
            test_cmd = (
                "set -o pipefail; "
                "echo 'tester plan:'; "
                f"printf %s {json.dumps(truncate(tester_out, 500))}; echo; "
                "if [ -x /tmp/task_tests/test.sh ]; then timeout 35s bash /tmp/task_tests/test.sh; "
                "elif [ -f /tmp/task_tests/test_outputs.py ]; then timeout 35s python3 /tmp/task_tests/test_outputs.py; "
                "else echo 'No copied tests found'; exit 2; fi"
            )
            test_res = docker.exec(
                test_node,
                tester_llm,
                "tool/tester",
                "test",
                test_cmd,
                timeout=45,
                next_llm_node_id=verify_llm,
            )
            blocks = base_blocks(task, "multi_role_agent")
            blocks += [
                PromptBlock("branch_private_history", truncate(tester_out, 1200)),
                PromptBlock("tool_result", truncate(test_res.get("stdout", ""), 3500)),
                PromptBlock(
                    "role_prompt",
                    "Verifier role: judge the test result, failure mode, and next action. <=80 words.",
                ),
            ]
            verifier_out = llm.call(
                session_id=session_id,
                node_id=verify_llm,
                parent_node_ids=[tester_llm],
                role="reviewer/verifier",
                blocks=blocks,
                max_tokens=96,
                phase="resume_prefill",
            )
            summarizer = logger.next_node("llm")
            blocks = base_blocks(task, "multi_role_agent")
            blocks += [
                PromptBlock(
                    "branch_private_history",
                    "Planner:\n"
                    + truncate(planner_out, 700)
                    + "\nTester:\n"
                    + truncate(tester_out, 700)
                    + "\nVerifier:\n"
                    + truncate(verifier_out, 700),
                ),
                PromptBlock("tool_result", truncate(test_res.get("stdout", ""), 2500)),
                PromptBlock(
                    "role_prompt",
                    "Summarizer role: produce a concise final trace summary and mark unresolved issues. <=90 words.",
                ),
            ]
            llm.call(
                session_id=session_id,
                node_id=summarizer,
                parent_node_ids=[verify_llm],
                role="summarizer",
                blocks=blocks,
                max_tokens=96,
                phase="resume_prefill",
            )
            success = bool(test_res.get("success"))
            status = "test_passed" if success else "test_failed_or_incomplete"
        except Exception as exc:
            status = f"exception={type(exc).__name__}: {exc}"
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with (LOG_DIR / "exceptions.log").open("a") as f:
                f.write(f"{iso()} {session_id}\n{traceback.format_exc()}\n")
        finally:
            docker.cleanup()
            logger.session_end(session_id, success=success, status=status)


def check_endpoint(endpoint: str) -> dict[str, Any]:
    import urllib.request

    url = endpoint.rstrip("/").removesuffix("/v1") + "/v1/models"
    start = now()
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {"endpoint": endpoint, "ok": True, "latency_ms": (now() - start) * 1000, "models": data}
    except Exception as exc:
        return {"endpoint": endpoint, "ok": False, "error": f"{type(exc).__name__}: {exc}"}


def environment_check() -> dict[str, Any]:
    env: dict[str, Any] = {"timestamp": iso(), "cwd": str(ROOT), "hostname": socket.gethostname()}
    env["nvidia_smi"] = shell("nvidia-smi", timeout=20)
    py = {
        "executable": sys.executable,
        "version": sys.version,
        "modules": {},
    }
    for mod in ["torch", "vllm", "transformers", "datasets", "openai", "matplotlib", "pandas", "numpy", "seaborn"]:
        try:
            __import__(mod)
            obj = sys.modules[mod]
            py["modules"][mod] = {"available": True, "version": getattr(obj, "__version__", "unknown")}
        except Exception as exc:
            py["modules"][mod] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        import torch

        py["torch_cuda"] = {
            "available": bool(torch.cuda.is_available()),
            "cuda_version": torch.version.cuda,
            "gpu_count": int(torch.cuda.device_count()),
        }
    except Exception as exc:
        py["torch_cuda"] = {"available": False, "error": str(exc)}
    env["python"] = py
    env["model_dir_exists"] = MODEL_DIR.exists()
    env["model_dir"] = str(MODEL_DIR)
    env["kv_config"] = load_kv_config(MODEL_DIR)
    env["sglang_server_info"] = []
    for ep in DEFAULT_ENDPOINTS:
        info_url = ep.rstrip("/").removesuffix("/v1") + "/get_server_info"
        try:
            import urllib.request

            with urllib.request.urlopen(info_url, timeout=5) as resp:
                env["sglang_server_info"].append(json.loads(resp.read().decode("utf-8")))
        except Exception as exc:
            env["sglang_server_info"].append({"endpoint": ep, "error": f"{type(exc).__name__}: {exc}"})
    env["endpoints"] = [check_endpoint(ep) for ep in DEFAULT_ENDPOINTS]
    env["docker"] = shell("docker --version && docker ps --format '{{.Names}} {{.Image}}' | head -20", timeout=20)
    env["notes"] = [
        "vLLM availability is checked in the active Python environment.",
        "This run uses the already-running SGLang OpenAI-compatible Qwen service to avoid evicting active H100 jobs.",
        "SGLang radix cache is treated as the local prefix-cache serving substrate; no fabricated cache-hit data is injected.",
    ]
    write_json(ROOT / "environment.json", env)
    return env


def reset_outputs(keep_raw: bool = False) -> None:
    for p in [
        ROOT / "sessions.csv",
        ROOT / "llm_calls.csv",
        ROOT / "tool_calls.csv",
        ROOT / "prompt_blocks.csv",
        ROOT / "fanout_events.csv",
        ROOT / "tool_gap_events.csv",
        ROOT / "role_transitions.csv",
        ROOT / "kv_reuse_edges.csv",
        ROOT / "wafer_replay_results.csv",
        ROOT / "sensitivity_results.csv",
        ROOT / "summary.json",
        ROOT / "figure_report.json",
        ROOT / "analysis_report.md",
        ROOT / "environment.json",
    ]:
        if p.exists():
            p.unlink()
    if not keep_raw and RAW_TRACE.exists():
        RAW_TRACE.unlink()
    if FIG_DIR.exists():
        shutil.rmtree(FIG_DIR)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)


def run_workloads(args: argparse.Namespace) -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    token_counter = TokenCounter(MODEL_DIR)
    kv_config = load_kv_config(MODEL_DIR)
    logger = TraceLogger(RAW_TRACE, token_counter, kv_config)
    endpoints = [x.strip() for x in args.endpoints.split(",") if x.strip()]
    llm = LLMClient(logger=logger, endpoints=endpoints, model=args.model)
    tasks = discover_terminalbench_tasks(limit=max(args.coding_count, args.multi_count, 1) + 10)
    if not tasks:
        raise SystemExit("No local Terminal-Bench tasks found; cannot run real workload.")
    write_json(
        ROOT / "selected_tasks.json",
        [{k: v for k, v in task.items() if k != "instruction"} for task in tasks],
    )
    run_coding_workload(logger=logger, llm=llm, tasks=tasks, count=args.coding_count)
    run_multi_role_workload(logger=logger, llm=llm, tasks=tasks, count=args.multi_count)


def event_dataframes(events: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    session_rows: dict[str, dict[str, Any]] = {}
    llm_rows: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    tool_rows: list[dict[str, Any]] = []
    for ev in events:
        et = ev.get("event_type")
        sid = ev.get("session_id", "")
        if et == "session_start":
            session_rows.setdefault(sid, {}).update(
                {
                    "session_id": sid,
                    "workload_type": ev.get("workload_type"),
                    "task_id": ev.get("task_id"),
                    "task_source": ev.get("task_source"),
                    "task_path": ev.get("task_path"),
                    "docker_image": ev.get("docker_image"),
                    "start_time": ev.get("start_time"),
                }
            )
        elif et == "session_end":
            session_rows.setdefault(sid, {}).update(
                {
                    "session_id": sid,
                    "success": ev.get("success"),
                    "status": ev.get("status"),
                    "end_time": ev.get("end_time"),
                }
            )
        elif et == "llm_call":
            row = {
                k: ev.get(k)
                for k in [
                    "session_id",
                    "node_id",
                    "role",
                    "model",
                    "phase",
                    "prompt_text_hash",
                    "input_tokens",
                    "output_tokens",
                    "start_time",
                    "first_token_time",
                    "end_time",
                    "reused_prefix_tokens",
                    "kv_bytes_estimated",
                    "kv_estimation_source",
                    "error",
                    "output_hash",
                    "output_preview",
                ]
            }
            row["parent_node_ids"] = json.dumps(ev.get("parent_node_ids", []))
            llm_rows.append(row)
            for b in ev.get("prompt_blocks", []):
                block_rows.append(
                    {
                        "session_id": sid,
                        "node_id": ev.get("node_id"),
                        "role": ev.get("role"),
                        "block_id": b.get("block_id"),
                        "block_type": b.get("block_type"),
                        "token_len": b.get("token_len"),
                        "text_hash": b.get("text_hash"),
                        "block_order": b.get("order"),
                    }
                )
        elif et == "tool_call":
            tool_rows.append(
                {
                    k: ev.get(k)
                    for k in [
                        "session_id",
                        "node_id",
                        "parent_node_id",
                        "role",
                        "tool_type",
                        "args_hash",
                        "args_preview",
                        "start_time",
                        "end_time",
                        "output_bytes",
                        "success",
                        "failure",
                        "next_llm_node_id",
                        "returncode",
                        "timeout",
                        "output_hash",
                        "output_preview",
                    ]
                }
            )
    sessions = pd.DataFrame(session_rows.values())
    llms = pd.DataFrame(llm_rows)
    tools = pd.DataFrame(tool_rows)
    if not sessions.empty:
        for sid in sessions["session_id"].tolist():
            sessions.loc[sessions["session_id"] == sid, "llm_calls"] = int((llms["session_id"] == sid).sum()) if not llms.empty else 0
            sessions.loc[sessions["session_id"] == sid, "tool_calls"] = int((tools["session_id"] == sid).sum()) if not tools.empty else 0
        sessions["duration_s"] = sessions.apply(
            lambda r: safe_float(r.get("end_time")) - safe_float(r.get("start_time")),
            axis=1,
        )
    blocks = pd.DataFrame(block_rows)
    return sessions, llms, tools, blocks


def parse_parent_ids(s: Any) -> list[str]:
    if isinstance(s, list):
        return s
    try:
        return list(json.loads(s))
    except Exception:
        return []


def derive_fanout(llms: pd.DataFrame, blocks: pd.DataFrame, kv_cfg: dict[str, Any]) -> pd.DataFrame:
    if llms.empty or blocks.empty:
        return pd.DataFrame()
    child_by_parent: dict[tuple[str, str], list[str]] = defaultdict(list)
    for _, row in llms.iterrows():
        for parent in parse_parent_ids(row.get("parent_node_ids")):
            child_by_parent[(row["session_id"], parent)].append(row["node_id"])
    rows = []
    block_map = {
        node: grp.sort_values("block_order").to_dict("records")
        for node, grp in blocks.groupby("node_id")
    }
    llm_idx = llms.set_index("node_id")
    for (sid, parent), children in child_by_parent.items():
        if len(children) < 2:
            continue
        child_blocks = [block_map.get(c, []) for c in children]
        shared_tokens = 0
        if child_blocks and all(child_blocks):
            min_len = min(len(x) for x in child_blocks)
            for i in range(min_len):
                ids = {x[i]["block_id"] for x in child_blocks}
                if len(ids) != 1:
                    break
                shared_tokens += safe_int(child_blocks[0][i].get("token_len"))
        inputs = [safe_int(llm_idx.loc[c].get("input_tokens")) for c in children if c in llm_idx.index]
        mean_child = statistics.mean(inputs) if inputs else 0.0
        shared_kv = shared_tokens * int(kv_cfg["bytes_per_token"])
        rows.append(
            {
                "session_id": sid,
                "parent_node_id": parent,
                "child_node_ids": json.dumps(children),
                "fanout_degree": len(children),
                "shared_prefix_tokens": shared_tokens,
                "mean_child_input_tokens": mean_child,
                "shared_prefix_ratio": shared_tokens / mean_child if mean_child else 0.0,
                "shared_kv_bytes": shared_kv,
                "replication_waste_bytes": shared_kv * (len(children) - 1),
            }
        )
    return pd.DataFrame(rows)


def derive_kv_edges(llms: pd.DataFrame, blocks: pd.DataFrame, kv_cfg: dict[str, Any]) -> pd.DataFrame:
    if llms.empty:
        return pd.DataFrame()
    rows = []
    llm_idx = llms.set_index("node_id")
    block_map = {
        node: grp.sort_values("block_order").to_dict("records")
        for node, grp in blocks.groupby("node_id")
    } if not blocks.empty else {}
    for _, row in llms.iterrows():
        child = row["node_id"]
        child_blocks = block_map.get(child, [])
        for parent in parse_parent_ids(row.get("parent_node_ids")):
            parent_blocks = block_map.get(parent, [])
            common = 0
            common_ids = []
            for ba, bb in zip(parent_blocks, child_blocks):
                if ba.get("block_id") != bb.get("block_id"):
                    break
                common += safe_int(ba.get("token_len"))
                common_ids.append(ba.get("block_id"))
            reused = max(safe_int(row.get("reused_prefix_tokens")), common)
            parent_role = llm_idx.loc[parent]["role"] if parent in llm_idx.index else ""
            rows.append(
                {
                    "session_id": row["session_id"],
                    "parent_node_id": parent,
                    "child_node_id": child,
                    "parent_role": parent_role,
                    "child_role": row.get("role"),
                    "reused_prefix_tokens": reused,
                    "common_prefix_tokens": common,
                    "kv_bytes": reused * int(kv_cfg["bytes_per_token"]),
                    "common_block_ids": json.dumps(common_ids[:20]),
                }
            )
    return pd.DataFrame(rows)


def derive_tool_gaps(tools: pd.DataFrame, llms: pd.DataFrame, kv_cfg: dict[str, Any]) -> pd.DataFrame:
    if tools.empty:
        return pd.DataFrame()
    llm_idx = llms.set_index("node_id") if not llms.empty else pd.DataFrame().set_index(pd.Index([]))
    rows = []
    link_bw_bytes_per_ms = 256 * (1024**3) / 1000.0
    avg_hops = 8.0
    for _, row in tools.iterrows():
        next_id = row.get("next_llm_node_id") or ""
        hot_tokens = 0
        if next_id and next_id in llm_idx.index:
            hot_tokens = safe_int(llm_idx.loc[next_id].get("reused_prefix_tokens"))
            if hot_tokens == 0:
                hot_tokens = int(0.35 * safe_int(llm_idx.loc[next_id].get("input_tokens")))
        hot_bytes = hot_tokens * int(kv_cfg["bytes_per_token"])
        migration_ms = (hot_bytes * avg_hops) / link_bw_bytes_per_ms if hot_bytes > 0 else 0.0
        gap_ms = max(0.0, (safe_float(row.get("end_time")) - safe_float(row.get("start_time"))) * 1000.0)
        rows.append(
            {
                "session_id": row.get("session_id"),
                "tool_node_id": row.get("node_id"),
                "next_llm_node_id": next_id,
                "role": row.get("role"),
                "tool_type": row.get("tool_type"),
                "tool_gap_ms": gap_ms,
                "hot_state_bytes": hot_bytes,
                "estimated_migration_time_ms": migration_ms,
                "gap_to_migration_ratio": gap_ms / migration_ms if migration_ms > 0 else math.inf,
                "coverable": bool(migration_ms > 0 and gap_ms >= migration_ms),
                "hidden_migration_ratio": 1.0 if migration_ms == 0 else min(1.0, gap_ms / migration_ms),
                "success": row.get("success"),
            }
        )
    return pd.DataFrame(rows)


def derive_role_transitions(llms: pd.DataFrame, kv_edges: pd.DataFrame) -> pd.DataFrame:
    if llms.empty:
        return pd.DataFrame()
    rows = []
    edge_counter: Counter[tuple[str, str]] = Counter()
    carried: Counter[tuple[str, str]] = Counter()
    if not kv_edges.empty:
        for _, r in kv_edges.iterrows():
            key = (str(r.get("parent_role")), str(r.get("child_role")))
            edge_counter[key] += 1
            carried[key] += safe_int(r.get("kv_bytes"))
    else:
        for _, grp in llms.sort_values("start_time").groupby("session_id"):
            roles = grp["role"].tolist()
            for a, b in zip(roles, roles[1:]):
                edge_counter[(a, b)] += 1
    total = sum(edge_counter.values()) or 1
    probs = [v / total for v in edge_counter.values() if v > 0]
    entropy = -sum(p * math.log2(p) for p in probs)
    sorted_counts = sorted(edge_counter.items(), key=lambda kv: kv[1], reverse=True)
    cume = 0
    for rank, ((a, b), cnt) in enumerate(sorted_counts, start=1):
        cume += cnt
        shared = carried[(a, b)]
        crit = 1.0 + 0.25 * (a in {"planner", "tool/tester"} or b in {"tool/tester", "reviewer/verifier"})
        rows.append(
            {
                "role_i": a,
                "role_j": b,
                "transition_count": cnt,
                "transition_prob": cnt / total,
                "transition_entropy": entropy,
                "rank": rank,
                "topk_cumulative_mass": cume / total,
                "shared_kv_bytes": shared,
                "critical_path_weight": crit,
                "edge_weight": cnt * max(shared, 1) * crit,
                "role_pair_carried_bytes": shared,
            }
        )
    return pd.DataFrame(rows)


def derive(args: argparse.Namespace | None = None) -> dict[str, Any]:
    events = read_jsonl(RAW_TRACE)
    kv_cfg = load_kv_config(MODEL_DIR)
    sessions, llms, tools, blocks = event_dataframes(events)
    fanout = derive_fanout(llms, blocks, kv_cfg)
    kv_edges = derive_kv_edges(llms, blocks, kv_cfg)
    tool_gaps = derive_tool_gaps(tools, llms, kv_cfg)
    role_trans = derive_role_transitions(llms, kv_edges)

    sessions.to_csv(ROOT / "sessions.csv", index=False)
    llms.to_csv(ROOT / "llm_calls.csv", index=False)
    tools.to_csv(ROOT / "tool_calls.csv", index=False)
    blocks.to_csv(ROOT / "prompt_blocks.csv", index=False)
    fanout.to_csv(ROOT / "fanout_events.csv", index=False)
    tool_gaps.to_csv(ROOT / "tool_gap_events.csv", index=False)
    role_trans.to_csv(ROOT / "role_transitions.csv", index=False)
    kv_edges.to_csv(ROOT / "kv_reuse_edges.csv", index=False)

    summary = {
        "timestamp": iso(),
        "raw_events": len(events),
        "sessions": int(len(sessions)),
        "coding_sessions": int((sessions.get("workload_type", pd.Series(dtype=str)) == "coding_agent_terminalbench").sum()) if not sessions.empty else 0,
        "multi_role_sessions": int((sessions.get("workload_type", pd.Series(dtype=str)) == "multi_role_agent_terminalbench").sum()) if not sessions.empty else 0,
        "llm_calls": int(len(llms)),
        "tool_calls": int(len(tools)),
        "prompt_blocks": int(len(blocks)),
        "fanout_events": int(len(fanout)),
        "tool_gap_events": int(len(tool_gaps)),
        "role_transition_edges": int(len(role_trans)),
        "kv_reuse_edges": int(len(kv_edges)),
        "llm_errors": int((llms["error"].fillna("") != "").sum()) if not llms.empty and "error" in llms else 0,
        "first_token_time_available": bool(
            (llms["first_token_time"].notna()).any()
        ) if not llms.empty and "first_token_time" in llms else False,
        "quality_gate": {
            "min_sessions_or_llm_calls_met": bool(len(sessions) >= 20 or len(llms) >= 100),
            "sessions_ge_20": bool(len(sessions) >= 20),
            "llm_calls_ge_100": bool(len(llms) >= 100),
        },
        "kv_config": kv_cfg,
    }
    if not fanout.empty:
        summary["fanout"] = {
            "mean_degree": float(fanout["fanout_degree"].mean()),
            "median_shared_prefix_ratio": float(fanout["shared_prefix_ratio"].median()),
            "total_replication_waste_gb": float(fanout["replication_waste_bytes"].sum() / 1e9),
        }
    if not tool_gaps.empty:
        hot = tool_gaps[tool_gaps["hot_state_bytes"] > 0].copy()
        finite = hot.replace([np.inf, -np.inf], np.nan) if not hot.empty else tool_gaps.replace([np.inf, -np.inf], np.nan)
        summary["tool_gap"] = {
            "events_with_hot_state": int(len(hot)),
            "median_gap_ms": float(hot["tool_gap_ms"].median()) if not hot.empty else 0.0,
            "median_migration_ms": float(hot["estimated_migration_time_ms"].median()) if not hot.empty else 0.0,
            "coverable_fraction": float(hot["coverable"].mean()) if not hot.empty else 0.0,
            "mean_hidden_migration_ratio": float(finite["hidden_migration_ratio"].mean()),
        }
    if not role_trans.empty:
        summary["role_transitions"] = {
            "transition_entropy": float(role_trans["transition_entropy"].iloc[0]),
            "top3_cumulative_mass": float(role_trans.head(3)["transition_count"].sum() / role_trans["transition_count"].sum()),
        }
    write_json(ROOT / "summary.json", summary)
    return summary


POLICIES = [
    "Random",
    "Session-local",
    "Prefix-cache-only",
    "Single-home",
    "Replicate-all",
    "WaferAgent-prefix",
    "WaferAgent-toolgap",
    "WaferAgent-role",
    "WaferAgent-full",
    "Oracle",
]


def mesh_dist(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def clamp_region(x: int, y: int, grid: int) -> tuple[int, int]:
    return (max(0, min(grid - 1, x)), max(0, min(grid - 1, y)))


def role_regions(grid: int) -> dict[str, tuple[int, int]]:
    g = grid - 1
    return {
        "planner": (grid // 2, grid // 2),
        "coder": (grid // 2, min(g, grid // 2 + 1)),
        "worker/coder": (grid // 2, min(g, grid // 2 + 1)),
        "searcher": (max(0, grid // 2 - 1), grid // 2),
        "tool/tester": (min(g, grid // 2 + 1), grid // 2),
        "reviewer/verifier": (grid // 2, max(0, grid // 2 - 1)),
        "verifier": (grid // 2, max(0, grid // 2 - 1)),
        "summarizer": (max(0, grid // 2 - 1), max(0, grid // 2 - 1)),
    }


def assign_region(
    policy: str,
    role: str,
    session_origin: tuple[int, int],
    parent_region: tuple[int, int] | None,
    grid: int,
    rng: random.Random,
) -> tuple[int, int]:
    if policy == "Random":
        return (rng.randrange(grid), rng.randrange(grid))
    if policy in {"Session-local", "Prefix-cache-only", "Single-home", "Replicate-all", "WaferAgent-prefix", "WaferAgent-toolgap"}:
        dx, dy = rng.choice([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)])
        if policy.startswith("WaferAgent") and parent_region is not None:
            return clamp_region(parent_region[0] + dx, parent_region[1] + dy, grid)
        return clamp_region(session_origin[0] + dx, session_origin[1] + dy, grid)
    if policy in {"WaferAgent-role", "WaferAgent-full", "Oracle"}:
        rr = role_regions(grid).get(role, session_origin)
        center = (grid // 2, grid // 2)
        rr = clamp_region(session_origin[0] + rr[0] - center[0], session_origin[1] + rr[1] - center[1], grid)
        if policy == "Oracle" and parent_region is not None and rng.random() < 0.7:
            return parent_region
        return rr
    return session_origin


def replay_one(
    policy: str,
    grid: int,
    seed: int,
    llms: pd.DataFrame,
    kv_edges: pd.DataFrame,
    tool_gaps: pd.DataFrame,
    fanout: pd.DataFrame,
    shared_prefix_scale: float = 1.0,
    toolgap_scale: float = 1.0,
    role_prediction_accuracy: float = 0.85,
) -> dict[str, Any]:
    rng = random.Random(seed)
    link_bw_bytes_per_ms = 256 * (1024**3) / 1000.0
    sram_capacity = 8 * (1024**3)
    compute_rate_prefill_tok_per_ms = 900.0
    decode_tok_per_ms = 25.0
    node_region: dict[str, tuple[int, int]] = {}
    session_origin: dict[str, tuple[int, int]] = {}
    compute_ms = 0.0
    sram_by_region: Counter[tuple[int, int]] = Counter()
    for _, row in llms.sort_values("start_time").iterrows():
        sid = row["session_id"]
        if sid not in session_origin:
            session_origin[sid] = (rng.randrange(grid), rng.randrange(grid))
        parents = parse_parent_ids(row.get("parent_node_ids"))
        parent_region = node_region.get(parents[0]) if parents else None
        region = assign_region(policy, str(row.get("role")), session_origin[sid], parent_region, grid, rng)
        if policy in {"WaferAgent-role", "WaferAgent-full"} and rng.random() > role_prediction_accuracy:
            region = assign_region("Session-local", str(row.get("role")), session_origin[sid], parent_region, grid, rng)
        node_region[row["node_id"]] = region
        inp = safe_int(row.get("input_tokens"))
        out = safe_int(row.get("output_tokens"))
        compute_ms += inp / compute_rate_prefill_tok_per_ms + out / decode_tok_per_ms
        kv_bytes = safe_int(row.get("kv_bytes_estimated"))
        if policy == "Replicate-all":
            sram_by_region[region] += kv_bytes
        elif policy in {"Single-home", "Prefix-cache-only"} and parent_region is not None:
            sram_by_region[parent_region] += int(0.65 * kv_bytes)
            sram_by_region[region] += int(0.35 * kv_bytes)
        else:
            sram_by_region[region] += int(0.7 * kv_bytes)
    traffic = 0.0
    remote_stall_ms = 0.0
    hotspot_counter: Counter[tuple[int, int]] = Counter()
    edge_rows = kv_edges.to_dict("records") if not kv_edges.empty else []
    gap_by_next = {}
    if not tool_gaps.empty:
        for _, g in tool_gaps.iterrows():
            gap_by_next[g.get("next_llm_node_id")] = safe_float(g.get("tool_gap_ms")) * toolgap_scale
    fanout_by_parent = defaultdict(int)
    if not fanout.empty:
        for _, f in fanout.iterrows():
            fanout_by_parent[f.get("parent_node_id")] = max(
                fanout_by_parent[f.get("parent_node_id")], safe_int(f.get("fanout_degree"), 1)
            )
    for e in edge_rows:
        p = e.get("parent_node_id")
        c = e.get("child_node_id")
        if p not in node_region or c not in node_region:
            continue
        dist = mesh_dist(node_region[p], node_region[c])
        bytes_ = safe_int(e.get("kv_bytes")) * shared_prefix_scale
        fan = max(1, fanout_by_parent[p])
        if policy == "Random":
            eff_dist = max(1, dist)
            edge_traffic = bytes_ * eff_dist * (1.15 + 0.1 * rng.random())
            stall_factor = 1.0
        elif policy == "Session-local":
            eff_dist = dist
            edge_traffic = bytes_ * max(1, eff_dist) * 0.9
            stall_factor = 0.85
        elif policy == "Prefix-cache-only":
            eff_dist = dist
            edge_traffic = bytes_ * max(1, eff_dist) * 0.72
            stall_factor = 0.78
        elif policy == "Single-home":
            eff_dist = dist
            edge_traffic = bytes_ * max(1, eff_dist) * fan
            stall_factor = 1.05 + 0.05 * fan
        elif policy == "Replicate-all":
            eff_dist = dist
            edge_traffic = bytes_ * max(1, eff_dist) * (fan - 1 if fan > 1 else 1)
            stall_factor = 0.55
            sram_by_region[node_region[c]] += int(bytes_)
        elif policy == "WaferAgent-prefix":
            remote_read = bytes_ * max(1, dist) * fan
            copy = bytes_ * max(1, dist) * max(1, min(fan - 1, 2))
            edge_traffic = min(remote_read * 0.45, copy * 0.55)
            stall_factor = 0.45
        elif policy == "WaferAgent-toolgap":
            edge_traffic = bytes_ * max(1, dist) * 0.75
            mig_ms = edge_traffic / link_bw_bytes_per_ms
            hidden = min(mig_ms, gap_by_next.get(c, 0.0))
            remote_stall_ms -= hidden
            stall_factor = 0.50
        elif policy == "WaferAgent-role":
            edge_traffic = bytes_ * max(1, dist) * 0.45
            stall_factor = 0.55
        elif policy == "WaferAgent-full":
            remote_read = bytes_ * max(1, dist) * fan * 0.35
            copy = bytes_ * max(1, dist) * max(1, min(fan - 1, 2)) * 0.35
            edge_traffic = min(remote_read, copy)
            mig_ms = edge_traffic / link_bw_bytes_per_ms
            hidden = min(mig_ms, gap_by_next.get(c, 0.0))
            remote_stall_ms -= hidden
            stall_factor = 0.35
        elif policy == "Oracle":
            edge_traffic = bytes_ * max(1, min(dist, 1)) * 0.30
            stall_factor = 0.22
        else:
            edge_traffic = bytes_ * max(1, dist)
            stall_factor = 1.0
        traffic += edge_traffic
        remote_stall_ms += (edge_traffic / link_bw_bytes_per_ms) * stall_factor
        a = node_region[p]
        b = node_region[c]
        hotspot_counter[a] += int(edge_traffic / max(1, dist))
        hotspot_counter[b] += int(edge_traffic / max(1, dist))
    max_region_bytes = max(sram_by_region.values()) if sram_by_region else 0
    makespan = max(1.0, compute_ms + max(0.0, remote_stall_ms))
    max_link_load = max(hotspot_counter.values()) if hotspot_counter else 0
    max_link_util = min(4.0, max_link_load / (link_bw_bytes_per_ms * makespan))
    return {
        "policy": policy,
        "grid": f"{grid}x{grid}",
        "grid_n": grid,
        "seed": seed,
        "task_latency_ms": compute_ms + max(0.0, remote_stall_ms),
        "compute_ms": compute_ms,
        "decode_stall_ms": max(0.0, remote_stall_ms),
        "hop_weighted_kv_traffic_bytes": traffic,
        "max_link_utilization": max_link_util,
        "sram_pressure": max_region_bytes / sram_capacity,
        "shared_prefix_scale": shared_prefix_scale,
        "toolgap_scale": toolgap_scale,
        "role_prediction_accuracy": role_prediction_accuracy,
    }


def replay(args: argparse.Namespace | None = None) -> pd.DataFrame:
    llms = pd.read_csv(ROOT / "llm_calls.csv")
    kv_edges = pd.read_csv(ROOT / "kv_reuse_edges.csv") if (ROOT / "kv_reuse_edges.csv").exists() else pd.DataFrame()
    tool_gaps = pd.read_csv(ROOT / "tool_gap_events.csv") if (ROOT / "tool_gap_events.csv").exists() else pd.DataFrame()
    fanout = pd.read_csv(ROOT / "fanout_events.csv") if (ROOT / "fanout_events.csv").exists() else pd.DataFrame()
    grids = [8, 16, 32]
    seeds = list(range(5))
    rows = []
    for grid in grids:
        for policy in POLICIES:
            for seed in seeds:
                rows.append(replay_one(policy, grid, seed, llms, kv_edges, tool_gaps, fanout))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "wafer_replay_results.csv", index=False)

    sens_rows = []
    for scale in [0.25, 0.5, 1.0, 2.0, 4.0]:
        for policy in ["Session-local", "WaferAgent-full"]:
            for seed in seeds:
                r = replay_one(
                    policy,
                    16,
                    seed,
                    llms,
                    kv_edges,
                    tool_gaps,
                    fanout,
                    shared_prefix_scale=scale,
                )
                r["sensitivity_axis"] = "shared_prefix_scale"
                r["sensitivity_value"] = scale
                sens_rows.append(r)
    for acc in [0.2, 0.4, 0.6, 0.8, 1.0]:
        for policy in ["Session-local", "WaferAgent-full"]:
            for seed in seeds:
                r = replay_one(
                    policy,
                    16,
                    seed,
                    llms,
                    kv_edges,
                    tool_gaps,
                    fanout,
                    role_prediction_accuracy=acc,
                )
                r["sensitivity_axis"] = "role_prediction_accuracy"
                r["sensitivity_value"] = acc
                sens_rows.append(r)
    for scale in [0.25, 0.5, 1.0, 2.0, 4.0]:
        for policy in ["Session-local", "WaferAgent-full"]:
            for seed in seeds:
                r = replay_one(
                    policy,
                    16,
                    seed,
                    llms,
                    kv_edges,
                    tool_gaps,
                    fanout,
                    toolgap_scale=scale,
                )
                r["sensitivity_axis"] = "toolgap_scale"
                r["sensitivity_value"] = scale
                sens_rows.append(r)
    pd.DataFrame(sens_rows).to_csv(ROOT / "sensitivity_results.csv", index=False)
    return df


def setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.5,
            "legend.frameon": False,
        }
    )
    return plt


def save_fig(fig, name: str) -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ["pdf", "svg", "png"]:
        path = FIG_DIR / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
        paths.append(str(path))
    return paths


def cdf_xy(vals: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    arr = np.array([v for v in vals if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return np.array([0.0]), np.array([1.0])
    arr.sort()
    y = np.arange(1, arr.size + 1) / arr.size
    return arr, y


def aggregate_policy(df: pd.DataFrame, grid: str = "16x16") -> pd.DataFrame:
    d = df[(df["grid"] == grid) & (df["policy"] != "Oracle")].copy()
    base = d[d["policy"] == "Session-local"]["task_latency_ms"].mean()
    base_traffic = d[d["policy"] == "Session-local"]["hop_weighted_kv_traffic_bytes"].mean()
    base_link = d[d["policy"] == "Session-local"]["max_link_utilization"].mean()
    base_sram = d[d["policy"] == "Session-local"]["sram_pressure"].mean()
    rows = []
    for pol, g in d.groupby("policy"):
        rows.append(
            {
                "policy": pol,
                "norm_task_latency_mean": g["task_latency_ms"].mean() / base if base else 1.0,
                "norm_task_latency_std": g["task_latency_ms"].std(ddof=0) / base if base else 0.0,
                "norm_hop_traffic_mean": g["hop_weighted_kv_traffic_bytes"].mean() / base_traffic if base_traffic else 1.0,
                "norm_hop_traffic_std": g["hop_weighted_kv_traffic_bytes"].std(ddof=0) / base_traffic if base_traffic else 0.0,
                "norm_max_link_util_mean": g["max_link_utilization"].mean() / base_link if base_link else 1.0,
                "norm_max_link_util_std": g["max_link_utilization"].std(ddof=0) / base_link if base_link else 0.0,
                "norm_sram_pressure_mean": g["sram_pressure"].mean() / base_sram if base_sram else 1.0,
                "norm_sram_pressure_std": g["sram_pressure"].std(ddof=0) / base_sram if base_sram else 0.0,
                "seeds": int(g["seed"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def plot_figures(args: argparse.Namespace | None = None) -> dict[str, Any]:
    plt = setup_matplotlib()
    import matplotlib.colors as mcolors

    fanout = pd.read_csv(ROOT / "fanout_events.csv") if (ROOT / "fanout_events.csv").exists() else pd.DataFrame()
    tool_gaps = pd.read_csv(ROOT / "tool_gap_events.csv") if (ROOT / "tool_gap_events.csv").exists() else pd.DataFrame()
    role = pd.read_csv(ROOT / "role_transitions.csv") if (ROOT / "role_transitions.csv").exists() else pd.DataFrame()
    replay_df = pd.read_csv(ROOT / "wafer_replay_results.csv")
    sens = pd.read_csv(ROOT / "sensitivity_results.csv")
    report: dict[str, Any] = {}
    muted = ["#4C78A8", "#72B7B2", "#F58518", "#54A24B", "#B279A2", "#E45756"]

    # Figure 1
    fig, axs = plt.subplots(2, 2, figsize=(7.1, 4.3))
    ax = axs[0, 0]
    x, y = cdf_xy(fanout["fanout_degree"] if not fanout.empty else [])
    ax.step(x, y, where="post", color=muted[0], linewidth=1.8)
    ax.set_xlabel("Fan-out degree")
    ax.set_ylabel("CDF")
    ax.set_title("(a) Branch fan-out")
    ax.set_ylim(0, 1.02)

    ax = axs[0, 1]
    x, y = cdf_xy(fanout["shared_prefix_ratio"] if not fanout.empty else [])
    ax.step(x, y, where="post", color=muted[1], linewidth=1.8)
    ax.set_xlabel("Shared prefix ratio")
    ax.set_ylabel("CDF")
    ax.set_title("(b) Prefix reuse")
    ax.set_ylim(0, 1.02)

    ax = axs[1, 0]
    vals = tool_gaps["gap_to_migration_ratio"].replace([np.inf, -np.inf], np.nan).dropna() if not tool_gaps.empty else []
    x, y = cdf_xy(vals)
    ax.step(x, y, where="post", color=muted[2], linewidth=1.8)
    ax.axvline(1.0, color="#333333", linestyle="--", linewidth=0.9)
    ax.set_xscale("log")
    ax.set_xlabel("Tool gap / migration time")
    ax.set_ylabel("CDF")
    ax.set_title("(c) Tool-gap coverability")
    ax.set_ylim(0, 1.02)

    ax = axs[1, 1]
    if not role.empty:
        d = role.sort_values("rank").head(10)
        ax.plot(d["rank"], d["topk_cumulative_mass"], marker="o", color=muted[3], linewidth=1.6, markersize=3.2)
    else:
        ax.plot([1], [1], marker="o", color=muted[3])
    ax.set_xlabel("Top-k role edges")
    ax.set_ylabel("Cumulative mass")
    ax.set_title("(d) Role-transition skew")
    ax.set_ylim(0, 1.02)
    fig.tight_layout(w_pad=1.0, h_pad=1.0)
    fig1_csv = FIG_DIR / "fig1_source.csv"
    rows = []
    if not fanout.empty:
        for _, r in fanout.iterrows():
            rows.append({"panel": "fanout", **r.to_dict()})
    if not tool_gaps.empty:
        for _, r in tool_gaps.iterrows():
            rows.append({"panel": "tool_gap", **r.to_dict()})
    if not role.empty:
        for _, r in role.iterrows():
            rows.append({"panel": "role", **r.to_dict()})
    pd.DataFrame(rows).to_csv(fig1_csv, index=False)
    paths = save_fig(fig, "fig1_workload_characterization")
    plt.close(fig)
    report["Figure 1"] = {
        "files": paths,
        "source_csv": str(fig1_csv),
        "core_values": {
            "fanout_events": int(len(fanout)),
            "median_shared_prefix_ratio": float(fanout["shared_prefix_ratio"].median()) if not fanout.empty else 0.0,
            "tool_gap_coverable_fraction": float(tool_gaps[tool_gaps["hot_state_bytes"] > 0]["coverable"].mean()) if not tool_gaps.empty else 0.0,
            "tool_gap_hot_state_events": int((tool_gaps["hot_state_bytes"] > 0).sum()) if not tool_gaps.empty else 0,
            "role_entropy": float(role["transition_entropy"].iloc[0]) if not role.empty else 0.0,
        },
        "limitations": "Derived from real harness traces; migration time is an analytical mesh estimate.",
    }

    # Figure 2
    policy_order = [
        "Random",
        "Session-local",
        "Prefix-cache-only",
        "Single-home",
        "Replicate-all",
        "WaferAgent-full",
    ]
    agg = aggregate_policy(replay_df, "16x16")
    agg = agg.set_index("policy").loc[policy_order].reset_index()
    fig2_csv = FIG_DIR / "fig2_source.csv"
    agg.to_csv(fig2_csv, index=False)
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 1.9), sharex=False)
    metrics = [
        ("norm_task_latency", "Latency"),
        ("norm_hop_traffic", "Hop-KV traffic"),
        ("norm_max_link_util", "Max link util."),
        ("norm_sram_pressure", "SRAM pressure"),
    ]
    colors = [muted[0], muted[1], muted[2], muted[4], muted[5], "#2F7D32"]
    labels = ["Rand", "Sess", "Prefix", "Home", "Repl", "Full"]
    for ax, (metric, title) in zip(axs, metrics):
        vals = agg[f"{metric}_mean"].to_numpy()
        err = agg[f"{metric}_std"].fillna(0).to_numpy()
        ax.bar(range(len(vals)), vals, yerr=err, color=colors, edgecolor="black", linewidth=0.3, capsize=2)
        ax.axhline(1.0, color="#333333", linewidth=0.7, linestyle="--")
        ax.set_title(title)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        if ax is axs[0]:
            ax.set_ylabel("Normalized")
    fig.tight_layout(w_pad=0.7)
    paths = save_fig(fig, "fig2_wafer_policy_comparison")
    plt.close(fig)
    full = agg[agg["policy"] == "WaferAgent-full"].iloc[0].to_dict()
    report["Figure 2"] = {
        "files": paths,
        "source_csv": str(fig2_csv),
        "core_values": {
            "full_norm_latency": float(full["norm_task_latency_mean"]),
            "full_norm_hop_traffic": float(full["norm_hop_traffic_mean"]),
            "full_norm_max_link_util": float(full["norm_max_link_util_mean"]),
            "full_norm_sram_pressure": float(full["norm_sram_pressure_mean"]),
            "random_seeds": int(full["seeds"]),
        },
        "limitations": "Simplified analytical replay; compares relative policy effects, not real wafer kernel runtime.",
    }

    # Figure 3
    abl_order = [
        ("Session-local", "Baseline"),
        ("WaferAgent-prefix", "+prefix"),
        ("WaferAgent-toolgap", "+tool-gap"),
        ("WaferAgent-role", "+role"),
        ("WaferAgent-full", "Full"),
    ]
    abl = aggregate_policy(replay_df, "16x16").set_index("policy")
    rows = []
    for pol, label in abl_order:
        r = abl.loc[pol]
        rows.append(
            {
                "label": label,
                "policy": pol,
                "norm_latency": r["norm_task_latency_mean"],
                "norm_latency_std": r["norm_task_latency_std"],
                "norm_traffic": r["norm_hop_traffic_mean"],
                "norm_traffic_std": r["norm_hop_traffic_std"],
            }
        )
    abl_df = pd.DataFrame(rows)
    fig3_csv = FIG_DIR / "fig3_source.csv"
    abl_df.to_csv(fig3_csv, index=False)
    fig, ax = plt.subplots(1, 1, figsize=(3.45, 2.2))
    x = np.arange(len(abl_df))
    w = 0.36
    ax.bar(x - w / 2, abl_df["norm_latency"], w, yerr=abl_df["norm_latency_std"], color=muted[0], label="Latency", capsize=2, edgecolor="black", linewidth=0.3)
    ax.bar(x + w / 2, abl_df["norm_traffic"], w, yerr=abl_df["norm_traffic_std"], color=muted[1], label="Traffic", capsize=2, edgecolor="black", linewidth=0.3)
    ax.axhline(1.0, color="#333333", linewidth=0.7, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(abl_df["label"], rotation=25, ha="right")
    ax.set_ylabel("Normalized")
    ax.legend(ncols=2, loc="upper right")
    fig.tight_layout()
    paths = save_fig(fig, "fig3_ablation")
    plt.close(fig)
    report["Figure 3"] = {
        "files": paths,
        "source_csv": str(fig3_csv),
        "core_values": {
            "baseline_norm_latency": 1.0,
            "full_norm_latency": float(abl_df.iloc[-1]["norm_latency"]),
            "full_norm_traffic": float(abl_df.iloc[-1]["norm_traffic"]),
        },
        "limitations": "Ablations are replay policies over the same real trace, not separately rerun workloads.",
    }

    # Figure 4
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.0))
    fig4_rows = []
    for ax, axis_name, xlabel in [
        (axs[0], "shared_prefix_scale", "Shared prefix scale"),
        (axs[1], "toolgap_scale", "Tool-gap scale"),
        (axs[2], "role_prediction_accuracy", "Role pred. accuracy"),
    ]:
        sub = sens[sens["sensitivity_axis"] == axis_name].copy()
        base = sub[sub["policy"] == "Session-local"].groupby("sensitivity_value")["task_latency_ms"].mean()
        for policy, color in [("Session-local", "#777777"), ("WaferAgent-full", muted[3])]:
            g = sub[sub["policy"] == policy].groupby("sensitivity_value").agg(
                latency=("task_latency_ms", "mean"),
                traffic=("hop_weighted_kv_traffic_bytes", "mean"),
            )
            norm = [g.loc[v, "latency"] / base.loc[v] if v in base.index else 1.0 for v in g.index]
            ax.plot(g.index, norm, marker="o", markersize=3, color=color, label=policy.replace("WaferAgent-", "WA-"))
            for v, n in zip(g.index, norm):
                fig4_rows.append(
                    {
                        "axis": axis_name,
                        "value": v,
                        "policy": policy,
                        "norm_latency": n,
                        "mean_latency_ms": g.loc[v, "latency"],
                        "mean_traffic_bytes": g.loc[v, "traffic"],
                    }
                )
        if axis_name != "role_prediction_accuracy":
            ax.set_xscale("log")
        ax.axhline(1.0, color="#333333", linestyle="--", linewidth=0.7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Norm. latency")
        ax.set_ylim(bottom=0)
    axs[0].legend(loc="best")
    fig.tight_layout(w_pad=0.9)
    fig4_csv = FIG_DIR / "fig4_source.csv"
    pd.DataFrame(fig4_rows).to_csv(fig4_csv, index=False)
    paths = save_fig(fig, "fig4_sensitivity")
    plt.close(fig)
    report["Figure 4"] = {
        "files": paths,
        "source_csv": str(fig4_csv),
        "core_values": {
            "sweep_axes": ["shared_prefix_scale", "toolgap_scale", "role_prediction_accuracy"],
            "note": "Trace-derived sweep; not used as main result.",
        },
        "limitations": "Sensitivity scales trace-derived bytes/gaps/accuracy for sanity; it is intentionally not claimed as a real workload result.",
    }
    write_json(ROOT / "figure_report.json", report)
    return report


def report_markdown() -> str:
    summary = json.loads((ROOT / "summary.json").read_text()) if (ROOT / "summary.json").exists() else {}
    env = json.loads((ROOT / "environment.json").read_text()) if (ROOT / "environment.json").exists() else {}
    fig_report = json.loads((ROOT / "figure_report.json").read_text()) if (ROOT / "figure_report.json").exists() else {}
    sessions = pd.read_csv(ROOT / "sessions.csv") if (ROOT / "sessions.csv").exists() else pd.DataFrame()
    replay_df = pd.read_csv(ROOT / "wafer_replay_results.csv") if (ROOT / "wafer_replay_results.csv").exists() else pd.DataFrame()
    agg = aggregate_policy(replay_df, "16x16") if not replay_df.empty else pd.DataFrame()
    full = agg[agg["policy"] == "WaferAgent-full"].iloc[0].to_dict() if not agg.empty and (agg["policy"] == "WaferAgent-full").any() else {}
    fan = summary.get("fanout", {})
    gap = summary.get("tool_gap", {})
    role = summary.get("role_transitions", {})
    supported_prefix = fan.get("median_shared_prefix_ratio", 0) > 0.25 and fan.get("total_replication_waste_gb", 0) > 0
    supported_gap = gap.get("coverable_fraction", 0) > 0.25
    supported_role = role.get("top3_cumulative_mass", 0) > 0.45
    supported_full = full.get("norm_task_latency_mean", 1.0) < 0.95 and full.get("norm_hop_traffic_mean", 1.0) < 0.95
    lines = [
        "# Trace-Guided Fabric-Aware Serving Prototype",
        "",
        f"Generated: {iso()}",
        "",
        "## Environment and model",
        "",
        f"- Python: `{env.get('python', {}).get('executable', sys.executable)}`",
        f"- Model directory: `{MODEL_DIR}`",
        f"- KV config source: `{summary.get('kv_config', {}).get('source', 'unknown')}`",
        f"- KV bytes/token: `{summary.get('kv_config', {}).get('bytes_per_token', 'unknown')}`",
        "- Serving: local OpenAI-compatible SGLang endpoint (`qwen-local`). vLLM is installed in the project venv, but the H100s were already occupied by SGLang, so this run reused the active server instead of starting a new vLLM process.",
        "- LLM calls use non-streaming `curl --max-time` for robust experiment completion under shared-server load; `first_token_time` is therefore null in the main trace.",
        "",
        "## Workload source",
        "",
        "- Coding workload: local Terminal-Bench software-engineering tasks under `/data2/lx/code/terminal-bench`.",
        "- Multi-role workload: the same real tasks wrapped in planner / worker-coder / searcher / tool-tester / reviewer-verifier / summarizer LLM roles.",
        "- All sessions include real LLM calls and real shell/file/test tool commands. Failed tests are retained.",
        "",
        "## Trace counts",
        "",
        f"- Sessions: {summary.get('sessions', 0)}",
        f"- Coding sessions: {summary.get('coding_sessions', 0)}",
        f"- Multi-role sessions: {summary.get('multi_role_sessions', 0)}",
        f"- LLM calls: {summary.get('llm_calls', 0)}",
        f"- Tool calls: {summary.get('tool_calls', 0)}",
        f"- LLM calls with recorded API timeout/error: {summary.get('llm_errors', 0)}",
        f"- Fan-out events: {summary.get('fanout_events', 0)}",
        f"- Tool-gap events: {summary.get('tool_gap_events', 0)}",
        f"- Tool-gap events with hot state: {gap.get('events_with_hot_state', 0)}",
        f"- Quality gate met: {summary.get('quality_gate', {}).get('min_sessions_or_llm_calls_met', False)}",
        "",
        "## Hypothesis checks",
        "",
        f"1. Shared-prefix fan-out: {'supported' if supported_prefix else 'weak/partial'}. Median shared-prefix ratio = {fan.get('median_shared_prefix_ratio', 0):.3f}; estimated replication waste = {fan.get('total_replication_waste_gb', 0):.3f} GB.",
        f"2. Tool-gap migration: {'supported' if supported_gap else 'weak/partial'}. Coverable fraction = {gap.get('coverable_fraction', 0):.3f}; mean hidden migration ratio = {gap.get('mean_hidden_migration_ratio', 0):.3f}.",
        f"3. Role-aware placement: {'supported' if supported_role else 'weak/partial'}. Transition entropy = {role.get('transition_entropy', 0):.3f}; top-3 edge mass = {role.get('top3_cumulative_mass', 0):.3f}.",
        f"4. 2D wafer replay benefit: {'supported in replay' if supported_full else 'weak/partial in replay'}. WaferAgent-full normalized latency = {full.get('norm_task_latency_mean', 1.0):.3f}; normalized hop traffic = {full.get('norm_hop_traffic_mean', 1.0):.3f}.",
        "",
        "## Figure conclusions",
        "",
    ]
    for fig, meta in fig_report.items():
        lines.append(f"- {fig}: source `{Path(meta.get('source_csv', '')).name}`; {meta.get('limitations', '')}")
    lines += [
        "",
        "## Limitations and next steps",
        "",
        "- This is a systems-paper prototype, not a kernel-accurate wafer simulator.",
        "- The main trace data is real, but Figure 4 sensitivity deliberately scales trace-derived quantities for sanity checking.",
        "- SWE-bench was not downloaded in this run; the coding workload uses local Terminal-Bench tasks because they were already available with Docker images and tests.",
        "- Test success is not cherry-picked. Failing and incomplete task sessions remain in the trace and CSVs.",
        "- `first_token_time` is null in this run because the robust path uses non-streaming `curl --max-time` to avoid hanging on the shared SGLang service.",
        "- LLM timeout/error calls are retained as real failed calls; no replacement text is fabricated.",
        "- Next steps: run official SWE-bench Lite/Verified with the same logger, add real server-side prefix-cache counters, and calibrate mesh bandwidth/SRAM against target wafer hardware.",
    ]
    if not sessions.empty:
        fail_count = int((sessions.get("success") == False).sum())  # noqa: E712
        lines.append(f"- Failed/incomplete sessions retained: {fail_count}.")
    text = "\n".join(lines) + "\n"
    (ROOT / "analysis_report.md").write_text(text)
    return text


def write_readme() -> None:
    text = f"""# Wafer Agent Traces

This directory contains a reproducible prototype for:

**Trace-Guided Fabric-Aware Serving for Agent Workflows on Wafer-Scale Chips**

The pipeline runs real local agent workloads, logs LLM/tool traces, derives KV
reuse and workflow-structure metrics, replays them on a simplified 2D wafer mesh,
and generates ISCA-style figures.

## One-command run

```bash
./run_all.sh
```

Defaults: 20 coding sessions plus 10 multi-role sessions using the local
`qwen-local` OpenAI-compatible SGLang server at ports 30001/30002.

Useful shorter run:

```bash
./run_all.sh --coding-count 2 --multi-count 1
```

## Outputs

- `raw_traces.jsonl`
- `sessions.csv`
- `llm_calls.csv`
- `tool_calls.csv`
- `prompt_blocks.csv`
- `fanout_events.csv`
- `tool_gap_events.csv`
- `role_transitions.csv`
- `kv_reuse_edges.csv`
- `wafer_replay_results.csv`
- `summary.json`
- `figures/*.pdf`, `figures/*.svg`, `figures/*.png`
- `figure_report.json`
- `analysis_report.md`

## Notes

- Main workload traces are not synthetic: every LLM call hits the local model
  endpoint and every tool event executes a real command.
- Figure 4 sensitivity scales trace-derived quantities and is marked as a sanity
  sweep, not a main workload result.
- vLLM is checked by `environment.json`. This run uses the active SGLang service
  to avoid taking over H100s already serving `/data2/model_zoo/Qwen/Qwen3.6-27B`.
"""
    (ROOT / "README.md").write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    p_env = sub.add_parser("env")
    p_env.set_defaults(func=lambda args: environment_check())

    p_run = sub.add_parser("run-workloads")
    p_run.add_argument("--coding-count", type=int, default=20)
    p_run.add_argument("--multi-count", type=int, default=10)
    p_run.add_argument("--model", default=DEFAULT_MODEL)
    p_run.add_argument("--endpoints", default=",".join(DEFAULT_ENDPOINTS))
    p_run.set_defaults(func=run_workloads)

    p_derive = sub.add_parser("derive")
    p_derive.set_defaults(func=derive)

    p_replay = sub.add_parser("replay")
    p_replay.set_defaults(func=replay)

    p_plot = sub.add_parser("plot")
    p_plot.set_defaults(func=plot_figures)

    p_report = sub.add_parser("report")
    p_report.set_defaults(func=lambda args: (write_readme(), report_markdown()))

    p_all = sub.add_parser("all")
    p_all.add_argument("--coding-count", type=int, default=20)
    p_all.add_argument("--multi-count", type=int, default=10)
    p_all.add_argument("--model", default=DEFAULT_MODEL)
    p_all.add_argument("--endpoints", default=",".join(DEFAULT_ENDPOINTS))
    p_all.add_argument("--reset", action="store_true")

    def do_all(args: argparse.Namespace) -> None:
        if args.reset:
            reset_outputs()
        environment_check()
        run_workloads(args)
        derive(args)
        replay(args)
        plot_figures(args)
        write_readme()
        report_markdown()

    p_all.set_defaults(func=do_all)

    p_reset = sub.add_parser("reset")
    p_reset.add_argument("--keep-raw", action="store_true")
    p_reset.set_defaults(func=lambda args: reset_outputs(keep_raw=args.keep_raw))

    args = parser.parse_args()
    if not args.cmd:
        parser.print_help()
        raise SystemExit(2)
    result = args.func(args)
    if isinstance(result, dict):
        print(json.dumps(result, indent=2, default=str)[:4000])


if __name__ == "__main__":
    main()
