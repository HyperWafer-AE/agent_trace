#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import shutil
import socket
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import tomllib
except Exception:  # pragma: no cover
    tomllib = None

import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW_TRACE = ROOT / "raw_traces_round2.jsonl"
MODEL_DIR_DEFAULT = Path("/data2/model_zoo/Qwen/Qwen3.6-27B")


def now() -> float:
    return time.time()


def iso(ts: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(ts or now()))


def sha(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:n]


def safe_int(x: Any, default: int = 0) -> int:
    try:
        if pd.isna(x):
            return default
        return int(float(x))
    except Exception:
        return default


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def shell(cmd: str, cwd: Path = ROOT, timeout: int = 30) -> dict[str, Any]:
    start = now()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            shell=True,
            executable="/bin/bash",
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
        return {
            "cmd": cmd,
            "start_time": start,
            "end_time": now(),
            "stdout": proc.stdout,
            "returncode": proc.returncode,
            "success": proc.returncode == 0,
            "timeout": False,
        }
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or "") + (exc.stderr or "")
        return {
            "cmd": cmd,
            "start_time": start,
            "end_time": now(),
            "stdout": out,
            "returncode": 124,
            "success": False,
            "timeout": True,
        }


def truncate(text: str, n: int = 2400) -> str:
    if text is None:
        return ""
    return text if len(text) <= n else text[:n] + f"\n...[truncated {len(text)-n} chars]"


class TokenCounter:
    def __init__(self, model_path: str | Path):
        self.backend = "regex"
        self.tokenizer = None
        try:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                str(model_path), local_files_only=True, trust_remote_code=False
            )
            self.backend = "transformers"
        except Exception:
            try:
                import tiktoken

                self.tokenizer = tiktoken.get_encoding("cl100k_base")
                self.backend = "tiktoken"
            except Exception:
                self.tokenizer = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.backend == "transformers" and self.tokenizer is not None:
            try:
                return len(self.tokenizer.encode(text, add_special_tokens=False))
            except Exception:
                pass
        if self.backend == "tiktoken" and self.tokenizer is not None:
            try:
                return len(self.tokenizer.encode(text))
            except Exception:
                pass
        return max(1, len(text.split()))


def load_kv_config(model_path: str | Path) -> dict[str, Any]:
    model_path = Path(model_path)
    cfg = {
        "model_path": str(model_path),
        "source": "fallback",
        "layers": 64,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "dtype": "bfloat16",
        "bytes_per_elem": 2,
        "notes": [],
    }
    try:
        data = json.loads((model_path / "config.json").read_text())
        text_cfg = data.get("text_config", data)
        cfg.update(
            {
                "source": "config_json_text_config",
                "layers": int(text_cfg.get("num_hidden_layers", cfg["layers"])),
                "num_key_value_heads": int(
                    text_cfg.get("num_key_value_heads", cfg["num_key_value_heads"])
                ),
                "head_dim": int(text_cfg.get("head_dim", cfg["head_dim"])),
                "dtype": str(text_cfg.get("dtype", cfg["dtype"])),
            }
        )
    except Exception as exc:
        cfg["notes"].append(f"config_json_failed={type(exc).__name__}: {exc}")
    dtype = str(cfg["dtype"]).lower()
    cfg["bytes_per_elem"] = 2 if "16" in dtype or "bf" in dtype else 4
    cfg["bytes_per_token"] = (
        int(cfg["layers"])
        * 2
        * int(cfg["num_key_value_heads"])
        * int(cfg["head_dim"])
        * int(cfg["bytes_per_elem"])
    )
    return cfg


@dataclass
class PromptBlock:
    block_type: str
    text: str
    block_id: str | None = None


class TraceLogger:
    def __init__(self, token_counter: TokenCounter, kv_config: dict[str, Any]):
        self.token_counter = token_counter
        self.kv_config = kv_config
        self.node_counter = 0
        self.llm_blocks: dict[str, list[dict[str, Any]]] = {}
        self.llm_kv_bytes: dict[str, int] = {}
        self.llm_tokens: dict[str, int] = {}
        RAW_TRACE.parent.mkdir(parents=True, exist_ok=True)

    def reset(self) -> None:
        self.node_counter = 0
        self.llm_blocks.clear()
        self.llm_kv_bytes.clear()
        self.llm_tokens.clear()
        if RAW_TRACE.exists():
            RAW_TRACE.unlink()

    def node(self, prefix: str) -> str:
        self.node_counter += 1
        return f"{prefix}_{self.node_counter:07d}"

    def write(self, event: dict[str, Any]) -> None:
        with RAW_TRACE.open("a") as f:
            f.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")

    def session_start(self, session_id: str, workload_type: str, task: dict[str, Any]) -> None:
        self.write(
            {
                "event_type": "session_start",
                "session_id": session_id,
                "workload_type": workload_type,
                "task_id": task.get("task_id"),
                "benchmark": task.get("benchmark"),
                "controlled": bool(task.get("controlled", False)),
                "task_path": task.get("path"),
                "docker_image": task.get("docker_image", ""),
                "start_time": now(),
                "timestamp": iso(),
            }
        )

    def session_end(self, session_id: str, success: bool, status: str, extra: dict[str, Any] | None = None) -> None:
        ev = {
            "event_type": "session_end",
            "session_id": session_id,
            "success": bool(success),
            "status": status,
            "end_time": now(),
            "timestamp": iso(),
        }
        if extra:
            ev.update(extra)
        self.write(ev)

    def blocks(self, blocks: list[PromptBlock]) -> list[dict[str, Any]]:
        out = []
        for i, b in enumerate(blocks):
            bid = b.block_id or f"{b.block_type}:{sha(b.text)}"
            out.append(
                {
                    "block_id": bid,
                    "block_type": b.block_type,
                    "token_len": self.token_counter.count(b.text),
                    "text_hash": sha(b.text),
                    "order": i,
                }
            )
        return out

    @staticmethod
    def common_prefix(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> int:
        total = 0
        for x, y in zip(a, b):
            if x.get("block_id") != y.get("block_id"):
                break
            total += safe_int(x.get("token_len"))
        return total

    def reuse_tokens(self, parents: list[str], blocks: list[dict[str, Any]]) -> int:
        best = 0
        for parent in parents:
            if parent in self.llm_blocks:
                best = max(best, self.common_prefix(self.llm_blocks[parent], blocks))
        return best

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
        usage: dict[str, Any],
        error: str,
        next_role_prediction: str,
        workflow_depth: int,
        branch_id: str,
        is_on_critical_path: bool,
        fanout_kind: str = "none",
    ) -> None:
        mat = self.blocks(blocks)
        est_input = sum(safe_int(b.get("token_len")) for b in mat)
        input_tokens = safe_int(usage.get("prompt_tokens"), est_input)
        output_tokens = safe_int(usage.get("completion_tokens"), self.token_counter.count(output_text))
        reused = self.reuse_tokens(parent_node_ids, mat)
        kv_bytes = input_tokens * int(self.kv_config["bytes_per_token"])
        self.llm_blocks[node_id] = mat
        self.llm_kv_bytes[node_id] = kv_bytes
        self.llm_tokens[node_id] = input_tokens
        self.write(
            {
                "event_type": "llm_call",
                "session_id": session_id,
                "node_id": node_id,
                "parent_node_ids": parent_node_ids,
                "role": role,
                "model": model,
                "phase": phase,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "start_time": start_time,
                "first_token_time": first_token_time,
                "end_time": end_time,
                "error": error,
                "prompt_text_hash": sha("\n".join(b.text for b in blocks)),
                "prompt_blocks": mat,
                "reused_prefix_tokens": reused,
                "kv_bytes_estimated": kv_bytes,
                "next_role_prediction": next_role_prediction,
                "workflow_depth": workflow_depth,
                "branch_id": branch_id,
                "is_on_critical_path": bool(is_on_critical_path),
                "fanout_kind": fanout_kind,
                "output_hash": sha(output_text),
                "output_preview": output_text[:700],
                "timestamp": iso(end_time),
            }
        )

    def record_tool(
        self,
        *,
        session_id: str,
        node_id: str,
        parent_node_id: str,
        role: str,
        tool_type: str,
        args: str,
        result: dict[str, Any],
        next_llm_node_id: str,
    ) -> str:
        stdout = result.get("stdout", "") or ""
        block_id = f"tool_result:{sha(stdout)}"
        hot_before = self.llm_kv_bytes.get(parent_node_id, 0)
        hot_next = hot_before
        self.write(
            {
                "event_type": "tool_call",
                "session_id": session_id,
                "node_id": node_id,
                "parent_node_id": parent_node_id,
                "role": role,
                "tool_type": tool_type,
                "args_hash": sha(args),
                "args_preview": args[:220],
                "start_time": result.get("start_time", now()),
                "end_time": result.get("end_time", now()),
                "output_bytes": len(stdout.encode("utf-8", errors="ignore")),
                "success": bool(result.get("success", False)),
                "next_llm_node_id": next_llm_node_id,
                "tool_output_block_id": block_id,
                "hot_state_bytes_before_tool": hot_before,
                "hot_state_bytes_for_next_llm": hot_next,
                "returncode": result.get("returncode"),
                "timeout": bool(result.get("timeout", False)),
                "output_hash": sha(stdout),
                "output_preview": stdout[:900],
                "timestamp": iso(result.get("end_time", now())),
            }
        )
        return block_id


class LLMClient:
    def __init__(self, logger: TraceLogger, cfg: dict[str, Any]):
        self.logger = logger
        self.model = cfg["model"]["name"]
        self.endpoints = cfg["model"]["endpoints"]
        self.max_tokens = int(cfg["model"].get("max_tokens", 32))
        self.call_timeout_s = int(cfg["model"].get("call_timeout_s", 8))

    def call(
        self,
        *,
        session_id: str,
        node_id: str,
        parent_node_ids: list[str],
        role: str,
        blocks: list[PromptBlock],
        phase: str,
        workflow_depth: int,
        branch_id: str,
        next_role_prediction: str = "",
        is_on_critical_path: bool = True,
        fanout_kind: str = "none",
    ) -> str:
        system = ""
        parts = []
        for b in blocks:
            if b.block_type == "system":
                system += b.text + "\n"
            else:
                parts.append(f"[{b.block_type.upper()}]\n{b.text}")
        messages = []
        if system.strip():
            messages.append({"role": "system", "content": system.strip()})
        messages.append({"role": "user", "content": "\n\n".join(parts)})
        endpoint = self.endpoints[hash(session_id + node_id) % len(self.endpoints)].rstrip("/")
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": 0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        start = now()
        output = ""
        usage: dict[str, Any] = {}
        error = ""
        try:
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
                    endpoint + "/chat/completions",
                ],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.call_timeout_s + 3,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"curl={proc.returncode}: {proc.stderr[:240]}")
            data = json.loads(proc.stdout)
            if data.get("error"):
                raise RuntimeError(str(data["error"])[:240])
            msg = data.get("choices", [{}])[0].get("message", {})
            output = msg.get("content") or msg.get("reasoning_content") or ""
            usage = data.get("usage") or {}
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        end = now()
        self.logger.record_llm(
            session_id=session_id,
            node_id=node_id,
            parent_node_ids=parent_node_ids,
            role=role,
            model=self.model,
            phase=phase if not error else "unknown",
            blocks=blocks,
            start_time=start,
            first_token_time=None,
            end_time=end,
            output_text=output,
            usage=usage,
            error=error,
            next_role_prediction=next_role_prediction,
            workflow_depth=workflow_depth,
            branch_id=branch_id,
            is_on_critical_path=is_on_critical_path,
            fanout_kind=fanout_kind,
        )
        return output if output.strip() else f"[LLM_EMPTY_OR_ERROR] {error}".strip()


def read_toml_task(path: Path) -> dict[str, Any]:
    if tomllib is None:
        return {}
    try:
        return tomllib.loads((path / "task.toml").read_text())
    except Exception:
        return {}


def docker_images() -> set[str]:
    res = shell("docker images --format '{{.Repository}}:{{.Tag}}'", timeout=25)
    return set(x.strip() for x in res.get("stdout", "").splitlines() if x.strip())


def select_image(base: str, available: set[str]) -> str:
    if base in available:
        return base
    repo, _, tag = base.partition(":")
    matches = sorted([x for x in available if x.startswith(f"{repo}:{tag}")], reverse=True)
    if matches:
        return matches[0]
    short = repo.split("/")[-1]
    matches = sorted([x for x in available if f"/{short}:" in x], reverse=True)
    return matches[0] if matches else base


def terminalbench_tasks(cfg: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    root = Path(cfg["workload"]["terminalbench_dir"])
    available = docker_images()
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
        "query-optimize",
    ]
    names = preferred + sorted(p.name for p in root.iterdir() if (p / "task.toml").exists())
    tasks = []
    seen = set()
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        p = root / name
        if not (p / "instruction.md").exists():
            continue
        meta = read_toml_task(p)
        base_img = meta.get("environment", {}).get("docker_image", "") if isinstance(meta.get("environment"), dict) else ""
        tasks.append(
            {
                "task_id": name,
                "benchmark": "terminal_bench",
                "path": str(p),
                "instruction": (p / "instruction.md").read_text(errors="ignore"),
                "docker_image": select_image(base_img, available) if base_img else "",
                "category": meta.get("metadata", {}).get("category", ""),
                "difficulty": meta.get("metadata", {}).get("difficulty", ""),
            }
        )
        if len(tasks) >= limit:
            break
    return tasks


def local_repo_tasks(limit: int) -> list[dict[str, Any]]:
    candidates = [
        Path("/home/duzc/data/experiments/agent_trace_upload"),
        Path("/home/duzc/data/agent_wafer/skeleton_existence_profile"),
        Path("/home/duzc/data/agent_wafer"),
    ]
    prompts = [
        "Inspect the repository, identify the main test command, and run a focused sanity check. If a failure appears, propose a minimal patch.",
        "Find the data-processing entry point, inspect related tests, and verify one command path. Summarize any reproducibility issue.",
        "Review the plotting/report generation code path, run a lightweight validation command, and produce a debugging note.",
        "Search for TODO/error-prone code paths, inspect one candidate, and run the nearest available check.",
    ]
    tasks = []
    i = 0
    for repo in candidates:
        if not repo.exists():
            continue
        for prompt in prompts:
            tasks.append(
                {
                    "task_id": f"local_repo_{i:03d}_{repo.name}",
                    "benchmark": "local_repo_repair",
                    "path": str(repo),
                    "instruction": prompt,
                    "docker_image": "",
                    "category": "repo-debugging",
                    "difficulty": "mixed",
                }
            )
            i += 1
            if len(tasks) >= limit:
                return tasks
    return tasks


class ToolRunner:
    def __init__(self, logger: TraceLogger, cfg: dict[str, Any], session_id: str, task: dict[str, Any]):
        self.logger = logger
        self.cfg = cfg
        self.session_id = session_id
        self.task = task
        self.timeout = int(cfg["workload"].get("tool_timeout_s", 18))
        self.container = f"r2_{sha(session_id, 10)}"
        self.container_started = False
        self.workdir = Path(task["path"])

    def cleanup(self) -> None:
        if self.container_started:
            shell(f"docker rm -f {self.container} >/dev/null 2>&1 || true", timeout=20)
        self.container_started = False

    def setup_container(self, parent: str, next_llm: str) -> str:
        img = self.task.get("docker_image", "")
        node = self.logger.node("tool")
        if not img:
            res = shell("printf 'host workload: no docker setup needed\\n'", timeout=5)
            self.logger.record_tool(
                session_id=self.session_id,
                node_id=node,
                parent_node_id=parent,
                role="docker",
                tool_type="docker",
                args="host workload",
                result=res,
                next_llm_node_id=next_llm,
            )
            return res["stdout"]
        shell(f"docker rm -f {self.container} >/dev/null 2>&1 || true", timeout=20)
        cmd = f"docker create --name {self.container} -w /app {img} bash -lc 'sleep 1800' && docker start {self.container}"
        res = shell(cmd, timeout=45)
        self.container_started = bool(res["success"])
        self.logger.record_tool(
            session_id=self.session_id,
            node_id=node,
            parent_node_id=parent,
            role="docker",
            tool_type="docker",
            args=cmd,
            result=res,
            next_llm_node_id=next_llm,
        )
        return res["stdout"]

    def run_tool(self, parent: str, next_llm: str, role: str, tool_type: str, command: str) -> str:
        node = self.logger.node("tool")
        if self.container_started and tool_type in {"shell", "test", "build", "patch", "search", "file_read"}:
            cmd = f"docker exec {self.container} bash -lc {json.dumps(command)}"
            res = shell(cmd, timeout=self.timeout)
        else:
            res = shell(command, cwd=self.workdir if self.workdir.exists() else ROOT, timeout=self.timeout)
        self.logger.record_tool(
            session_id=self.session_id,
            node_id=node,
            parent_node_id=parent,
            role=role,
            tool_type=tool_type,
            args=command,
            result=res,
            next_llm_node_id=next_llm,
        )
        return res.get("stdout", "")


def base_blocks(task: dict[str, Any], workload: str) -> list[PromptBlock]:
    return [
        PromptBlock("system", "You are a concise autonomous coding/research agent. Use observations, do not invent them."),
        PromptBlock(
            "tool_schema",
            "Tools are executed by the harness: file_read, search, shell, test, build, docker, patch, network_api. Reply with concise plans or summaries.",
        ),
        PromptBlock(
            "shared_task_context",
            f"workload={workload}\nbenchmark={task.get('benchmark')}\ntask_id={task.get('task_id')}\ncategory={task.get('category')}\ndifficulty={task.get('difficulty')}\ninstruction={truncate(task.get('instruction',''), 2200)}",
        ),
        PromptBlock("repo_context", f"path={task.get('path')}\ndocker_image={task.get('docker_image','')}"),
    ]


def choose_roles(planner_output: str, task: dict[str, Any], sid: str) -> list[str]:
    roles = []
    text = planner_output.lower()
    for role in ["coder", "searcher", "tester", "reviewer", "summarizer"]:
        if role in text:
            roles.append(role)
    if len(roles) < 2:
        pool = ["coder", "searcher", "tester", "reviewer", "summarizer"]
        rng = random.Random(int(sha(sid + task.get("task_id", ""), 8), 16))
        k = 2 + rng.randrange(4)
        roles = rng.sample(pool, k)
    # Preserve order while bounding fan-out.
    out = []
    for role in roles:
        if role not in out and role in {"coder", "searcher", "tester", "reviewer", "summarizer"}:
            out.append(role)
    return out[:5]


def run_dynamic_coding_session(
    logger: TraceLogger,
    llm: LLMClient,
    cfg: dict[str, Any],
    task: dict[str, Any],
    idx: int,
) -> None:
    sid = f"nat_code_{idx:03d}_{task['benchmark']}_{task['task_id']}"
    logger.session_start(sid, "natural_coding_agent", task)
    tr = ToolRunner(logger, cfg, sid, task)
    status = "started"
    success = False
    try:
        root_node = logger.node("llm")
        root = llm.call(
            session_id=sid,
            node_id=root_node,
            parent_node_ids=[],
            role="planner",
            phase="cold_prefill",
            workflow_depth=0,
            branch_id="root",
            blocks=base_blocks(task, "natural_coding_agent")
            + [PromptBlock("role_prompt", "Plan 3-5 adaptive debugging actions. Mention likely tools by name.")],
            next_role_prediction="searcher",
            is_on_critical_path=True,
        )
        parent = root_node

        if task.get("docker_image"):
            next_node = logger.node("llm")
            setup_out = tr.setup_container(parent, next_node)
            prev_out = llm.call(
                session_id=sid,
                node_id=next_node,
                parent_node_ids=[parent],
                role="searcher",
                phase="resume_prefill",
                workflow_depth=1,
                branch_id="search",
                blocks=base_blocks(task, "natural_coding_agent")
                + [PromptBlock("branch_private_history", truncate(root)), PromptBlock("tool_result", truncate(setup_out))],
                next_role_prediction="coder",
            )
            parent = next_node
        else:
            prev_out = root

        if task.get("benchmark") == "terminal_bench":
            task_path = Path(task["path"])
            read_cmd = f"sed -n '1,180p' {json.dumps(str(task_path / 'instruction.md'))}"
            copy_next = logger.node("llm")
            copy_out = tr.run_tool(
                parent,
                copy_next,
                "tester",
                "docker",
                f"docker cp {json.dumps(str(task_path / 'tests'))} {tr.container}:/tmp/task_tests || true",
            )
            _ = llm.call(
                session_id=sid,
                node_id=copy_next,
                parent_node_ids=[parent],
                role="tester",
                phase="resume_prefill",
                workflow_depth=2,
                branch_id="test_setup",
                blocks=base_blocks(task, "natural_coding_agent") + [PromptBlock("tool_result", truncate(copy_out))],
                next_role_prediction="coder",
            )
            parent = copy_next
        else:
            read_cmd = "sed -n '1,160p' README.md 2>/dev/null || find . -maxdepth 2 -type f | head -40"

        tool_plan = [
            ("file_read", "printf '### task/instruction\\n'; {read_cmd}; printf '\\n### tree\\n'; find . -maxdepth 3 -type f | sed -n '1,80p'"),
            ("search", "grep -R \"TODO\\|FIXME\\|pytest\\|unittest\\|def test\\|assert\" -n . 2>/dev/null | head -80"),
            ("shell", "pwd; ls -la; git status --short 2>/dev/null || true; python3 --version 2>/dev/null || true"),
            ("build", "if [ -f pyproject.toml ] || [ -f setup.py ]; then python3 -m compileall -q .; else echo 'no python build metadata'; fi"),
            ("test", "if [ -d /tmp/task_tests ] && [ -x /tmp/task_tests/test.sh ]; then timeout 15s bash /tmp/task_tests/test.sh; elif [ -d tests ]; then timeout 15s sh -c 'pytest -q tests || bash tests/test.sh'; else echo 'no tests found'; fi"),
            ("patch", "mkdir -p /tmp/agent_round2_notes; printf '%s\\n' 'debug note generated by round2 agent' > /tmp/agent_round2_notes/{sid}.txt; cat /tmp/agent_round2_notes/{sid}.txt"),
        ]
        obs = prev_out
        for depth, (tool_type, templ) in enumerate(tool_plan, start=2):
            next_llm = logger.node("llm")
            cmd = templ.format(read_cmd=read_cmd, sid=sid)
            obs = tr.run_tool(parent, next_llm, "coder" if tool_type != "test" else "tester", tool_type, cmd)
            role = "reviewer" if tool_type in {"build", "test"} else "coder"
            _ = llm.call(
                session_id=sid,
                node_id=next_llm,
                parent_node_ids=[parent],
                role=role,
                phase="resume_prefill",
                workflow_depth=depth,
                branch_id=f"step{depth}",
                blocks=base_blocks(task, "natural_coding_agent")
                + [
                    PromptBlock("branch_private_history", truncate(root, 900)),
                    PromptBlock("tool_result", truncate(obs)),
                    PromptBlock("role_prompt", "Choose the next debugging action or summarize what the observation implies."),
                ],
                next_role_prediction="tester" if tool_type in {"shell", "build"} else "reviewer",
                is_on_critical_path=True,
            )
            parent = next_llm
            if tool_type == "test" and "failed" not in obs.lower() and "error" not in obs.lower():
                success = True
        status = "completed_dynamic_loop"
        if not success:
            success = "0 failed" in obs.lower() or "passed" in obs.lower()
    except Exception as exc:
        status = f"exception={type(exc).__name__}: {exc}"
    finally:
        tr.cleanup()
        logger.session_end(sid, success=success, status=status)


def run_multi_role_session(logger: TraceLogger, llm: LLMClient, cfg: dict[str, Any], task: dict[str, Any], idx: int) -> None:
    sid = f"nat_multi_{idx:03d}_{task['benchmark']}_{task['task_id']}"
    logger.session_start(sid, "natural_multi_role_agent", task)
    tr = ToolRunner(logger, cfg, sid, task)
    success = False
    status = "started"
    try:
        planner_node = logger.node("llm")
        plan = llm.call(
            session_id=sid,
            node_id=planner_node,
            parent_node_ids=[],
            role="planner",
            phase="cold_prefill",
            workflow_depth=0,
            branch_id="root",
            blocks=base_blocks(task, "natural_multi_role_agent")
            + [
                PromptBlock(
                    "role_prompt",
                    "Dynamically choose 2-5 roles from coder/searcher/tester/reviewer/summarizer. Do not choose every role unless needed.",
                )
            ],
            next_role_prediction="dynamic_roles",
        )
        roles = choose_roles(plan, task, sid)
        if task.get("docker_image"):
            setup_node = logger.node("llm")
            setup_out = tr.setup_container(planner_node, setup_node)
            _ = llm.call(
                session_id=sid,
                node_id=setup_node,
                parent_node_ids=[planner_node],
                role="docker",
                phase="resume_prefill",
                workflow_depth=1,
                branch_id="setup",
                blocks=base_blocks(task, "natural_multi_role_agent")
                + [PromptBlock("branch_private_history", truncate(plan)), PromptBlock("tool_result", truncate(setup_out))],
                next_role_prediction="fanout",
            )
            parent = setup_node
        else:
            parent = planner_node

        child_nodes = []
        child_outputs = {}
        for j, role in enumerate(roles):
            node = logger.node("llm")
            out = llm.call(
                session_id=sid,
                node_id=node,
                parent_node_ids=[parent],
                role=role,
                phase="resume_prefill",
                workflow_depth=2,
                branch_id=f"role_{j}_{role}",
                fanout_kind="natural",
                blocks=base_blocks(task, "natural_multi_role_agent")
                + [PromptBlock("branch_private_history", truncate(plan)), PromptBlock("role_prompt", f"You are the {role}. Produce your own branch analysis and tool need.")],
                next_role_prediction="merge",
                is_on_critical_path=role in {"tester", "reviewer", "coder"},
            )
            child_nodes.append(node)
            child_outputs[role] = out

            tool_next = logger.node("llm")
            if role == "searcher":
                cmd, ttype = "find . -maxdepth 3 -type f | sed -n '1,120p'; grep -R \"TODO\\|FIXME\\|test\\|error\" -n . 2>/dev/null | head -60", "search"
            elif role == "tester":
                cmd, ttype = "if [ -d /tmp/task_tests ] && [ -x /tmp/task_tests/test.sh ]; then timeout 15s bash /tmp/task_tests/test.sh; elif [ -d tests ]; then timeout 15s sh -c 'pytest -q tests || bash tests/test.sh'; else echo no-tests; fi", "test"
            elif role == "coder":
                cmd, ttype = "pwd; ls -la; git status --short 2>/dev/null || true; mkdir -p /tmp/agent_round2_notes; echo coder-note > /tmp/agent_round2_notes/coder.txt; cat /tmp/agent_round2_notes/coder.txt", "patch"
            elif role == "reviewer":
                cmd, ttype = "find . -maxdepth 2 -type f | head -50; python3 --version 2>/dev/null || true", "file_read"
            else:
                cmd, ttype = "printf 'summarizer has no external dependency; checking cwd\\n'; pwd", "shell"
            obs = tr.run_tool(node, tool_next, role, ttype, cmd)
            _ = llm.call(
                session_id=sid,
                node_id=tool_next,
                parent_node_ids=[node],
                role=role,
                phase="resume_prefill",
                workflow_depth=3,
                branch_id=f"role_{j}_{role}_after_tool",
                blocks=base_blocks(task, "natural_multi_role_agent")
                + [PromptBlock("branch_private_history", truncate(out)), PromptBlock("tool_result", truncate(obs))],
                next_role_prediction="merge",
                is_on_critical_path=role in {"tester", "reviewer", "coder"},
            )
            child_nodes.append(tool_next)
            if ttype == "test" and "failed" not in obs.lower() and "error" not in obs.lower():
                success = True

        merge = logger.node("llm")
        merge_text = "\n".join(f"{k}: {truncate(v, 300)}" for k, v in child_outputs.items())
        verdict = llm.call(
            session_id=sid,
            node_id=merge,
            parent_node_ids=child_nodes[-len(roles):] if len(child_nodes) >= len(roles) else child_nodes,
            role="reviewer",
            phase="resume_prefill",
            workflow_depth=4,
            branch_id="merge",
            blocks=base_blocks(task, "natural_multi_role_agent")
            + [PromptBlock("branch_private_history", merge_text), PromptBlock("role_prompt", "Merge branch outputs; identify critical path and unresolved risks.")],
            next_role_prediction="summarizer",
            is_on_critical_path=True,
        )
        summary_node = logger.node("llm")
        _ = llm.call(
            session_id=sid,
            node_id=summary_node,
            parent_node_ids=[merge],
            role="summarizer",
            phase="resume_prefill",
            workflow_depth=5,
            branch_id="summary",
            blocks=base_blocks(task, "natural_multi_role_agent") + [PromptBlock("branch_private_history", truncate(verdict))],
            next_role_prediction="done",
            is_on_critical_path=True,
        )
        status = f"completed_dynamic_roles_{'-'.join(roles)}"
    except Exception as exc:
        status = f"exception={type(exc).__name__}: {exc}"
    finally:
        tr.cleanup()
        logger.session_end(sid, success=success, status=status, extra={"selected_roles": status})


def run_controlled_fanout(logger: TraceLogger, llm: LLMClient, cfg: dict[str, Any], tasks: list[dict[str, Any]]) -> None:
    degrees = cfg["workload"].get("controlled_fanout_degrees", [1, 2, 4, 8])
    for i, task in enumerate(tasks[: int(cfg["workload"].get("controlled_fanout_tasks", 6))]):
        for degree in degrees:
            ctask = dict(task)
            ctask["controlled"] = True
            sid = f"ctrl_fanout_{i:03d}_d{degree}_{task['task_id']}"
            logger.session_start(sid, "controlled_fanout_sweep", ctask)
            start = now()
            try:
                root = logger.node("llm")
                root_out = llm.call(
                    session_id=sid,
                    node_id=root,
                    parent_node_ids=[],
                    role="planner",
                    phase="cold_prefill",
                    workflow_depth=0,
                    branch_id="root",
                    blocks=base_blocks(ctask, "controlled_fanout_sweep")
                    + [PromptBlock("role_prompt", f"Prepare a shared plan for {degree} independent worker branches.")],
                    next_role_prediction="worker",
                    fanout_kind="controlled",
                )
                read_next = logger.node("llm")
                tr = ToolRunner(logger, cfg, sid, ctask)
                read_cmd = "sed -n '1,120p' README.md 2>/dev/null || find . -maxdepth 2 -type f | head -60"
                if ctask.get("benchmark") == "terminal_bench":
                    read_cmd = f"sed -n '1,120p' {json.dumps(str(Path(ctask['path']) / 'instruction.md'))}"
                obs = tr.run_tool(root, read_next, "searcher", "file_read", read_cmd)
                _ = llm.call(
                    session_id=sid,
                    node_id=read_next,
                    parent_node_ids=[root],
                    role="searcher",
                    phase="resume_prefill",
                    workflow_depth=1,
                    branch_id="shared_read",
                    blocks=base_blocks(ctask, "controlled_fanout_sweep")
                    + [PromptBlock("branch_private_history", truncate(root_out)), PromptBlock("tool_result", truncate(obs))],
                    next_role_prediction="fanout",
                    fanout_kind="controlled",
                )
                children = []
                for b in range(degree):
                    node = logger.node("llm")
                    _ = llm.call(
                        session_id=sid,
                        node_id=node,
                        parent_node_ids=[read_next],
                        role=f"worker_{b}",
                        phase="resume_prefill",
                        workflow_depth=2,
                        branch_id=f"ctrl_branch_{b}",
                        blocks=base_blocks(ctask, "controlled_fanout_sweep")
                        + [
                            PromptBlock("branch_private_history", truncate(root_out, 700)),
                            PromptBlock("tool_result", truncate(obs, 900)),
                            PromptBlock("role_prompt", f"Worker branch {b}: independently reason about this task; do not copy other branches."),
                        ],
                        next_role_prediction="merge",
                        fanout_kind="controlled",
                        is_on_critical_path=b == 0,
                    )
                    children.append(node)
                merge = logger.node("llm")
                _ = llm.call(
                    session_id=sid,
                    node_id=merge,
                    parent_node_ids=children,
                    role="summarizer",
                    phase="resume_prefill",
                    workflow_depth=3,
                    branch_id="merge",
                    blocks=base_blocks(ctask, "controlled_fanout_sweep")
                    + [PromptBlock("role_prompt", f"Merge {degree} controlled fan-out branches; summarize disagreement.")],
                    next_role_prediction="done",
                    fanout_kind="controlled",
                    is_on_critical_path=True,
                )
                logger.session_end(sid, success=True, status=f"controlled_degree_{degree}", extra={"duration_s": now() - start, "fanout_degree": degree})
            except Exception as exc:
                logger.session_end(sid, success=False, status=f"exception={type(exc).__name__}: {exc}")


def run_workloads(cfg: dict[str, Any]) -> None:
    model_path = cfg["model"].get("model_path", str(MODEL_DIR_DEFAULT))
    token_counter = TokenCounter(model_path)
    kv_cfg = load_kv_config(model_path)
    logger = TraceLogger(token_counter, kv_cfg)
    logger.reset()
    llm = LLMClient(logger, cfg)
    tb_count = int(cfg["workload"].get("coding_terminalbench_sessions", 18))
    local_count = int(cfg["workload"].get("coding_local_repo_sessions", 12))
    multi_count = int(cfg["workload"].get("multi_role_sessions", 25))
    tb_tasks = terminalbench_tasks(cfg, max(tb_count, multi_count, 1) + 8)
    local_tasks = local_repo_tasks(local_count)
    selected = {"terminal_bench": [{k: v for k, v in t.items() if k != "instruction"} for t in tb_tasks], "local_repo": local_tasks}
    (ROOT / "selected_tasks_round2.json").write_text(json.dumps(selected, indent=2))
    idx = 0
    for task in tb_tasks[:tb_count]:
        run_dynamic_coding_session(logger, llm, cfg, task, idx)
        idx += 1
    for task in local_tasks[:local_count]:
        run_dynamic_coding_session(logger, llm, cfg, task, idx)
        idx += 1
    mixed = (tb_tasks + local_tasks) * 4
    for j, task in enumerate(mixed[:multi_count]):
        run_multi_role_session(logger, llm, cfg, task, j)
    run_controlled_fanout(logger, llm, cfg, tb_tasks + local_tasks)


def environment_record(cfg: dict[str, Any]) -> dict[str, Any]:
    env: dict[str, Any] = {
        "timestamp": iso(),
        "hostname": socket.gethostname(),
        "python": sys.version,
        "executable": sys.executable,
        "model_path": cfg["model"].get("model_path"),
        "endpoints": cfg["model"].get("endpoints"),
        "gpu_occupancy": shell("nvidia-smi", timeout=20),
        "sglang_cli_version": shell("/data2/hyb_data/envs/sglang-v0510/bin/sglang version", timeout=20),
        "sglang_gpu1_process": shell("ps -eo pid,ppid,stat,pcpu,pmem,etime,cmd | rg '30004|qwen3.6-27b-sglang-gpu1' || true", timeout=10),
        "modules": {},
        "serving_probe": [],
        "agent_framework_probe": {},
    }
    for mod in ["torch", "transformers", "vllm", "sglang", "openai", "pandas", "matplotlib"]:
        try:
            m = __import__(mod)
            env["modules"][mod] = {"available": True, "version": getattr(m, "__version__", "unknown")}
            if mod == "torch":
                env["cuda"] = {
                    "available": bool(m.cuda.is_available()),
                    "torch_cuda": getattr(m.version, "cuda", None),
                    "gpu_count": int(m.cuda.device_count()),
                }
        except Exception as exc:
            env["modules"][mod] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    for framework in ["mini_swe_agent", "sweagent", "aider", "openhands", "langgraph", "autogen"]:
        try:
            __import__(framework)
            env["agent_framework_probe"][framework] = True
        except Exception:
            env["agent_framework_probe"][framework] = False
    for ep in cfg["model"].get("endpoints", []):
        res = shell(
            f"curl --noproxy '*' -sS --max-time 5 {ep.rstrip('/')}/models | head -c 2000",
            timeout=8,
        )
        env["serving_probe"].append({"endpoint": ep, "success": res["success"], "output": res["stdout"]})
    env["kv_config"] = load_kv_config(cfg["model"].get("model_path", MODEL_DIR_DEFAULT))
    (ROOT / "environment_round2.json").write_text(json.dumps(env, indent=2))
    return env


def read_events() -> list[dict[str, Any]]:
    if not RAW_TRACE.exists():
        return []
    return [json.loads(line) for line in RAW_TRACE.read_text().splitlines() if line.strip()]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys: list[str] = []
    seen = set()
    for row in rows:
        for k in row:
            if k not in seen:
                keys.append(k)
                seen.add(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in keys})


def derive_csvs(cfg: dict[str, Any]) -> dict[str, Any]:
    events = read_events()
    sessions: dict[str, dict[str, Any]] = {}
    llm_rows: list[dict[str, Any]] = []
    tool_rows: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    for e in events:
        et = e.get("event_type")
        sid = e.get("session_id")
        if et == "session_start":
            sessions.setdefault(sid, {}).update({k: e.get(k) for k in ["session_id", "workload_type", "task_id", "benchmark", "controlled", "task_path", "docker_image", "start_time"]})
        elif et == "session_end":
            sessions.setdefault(sid, {}).update({k: e.get(k) for k in ["success", "status", "end_time", "duration_s", "fanout_degree"]})
        elif et == "llm_call":
            row = {k: e.get(k) for k in ["session_id", "node_id", "role", "model", "phase", "input_tokens", "output_tokens", "start_time", "first_token_time", "end_time", "error", "reused_prefix_tokens", "kv_bytes_estimated", "next_role_prediction", "workflow_depth", "branch_id", "is_on_critical_path", "fanout_kind", "output_hash", "output_preview"]}
            row["parent_node_ids"] = json.dumps(e.get("parent_node_ids", []))
            llm_rows.append(row)
            for b in e.get("prompt_blocks", []):
                block_rows.append({"session_id": sid, "node_id": e.get("node_id"), "role": e.get("role"), "block_id": b.get("block_id"), "block_type": b.get("block_type"), "token_len": b.get("token_len"), "text_hash": b.get("text_hash"), "block_order": b.get("order")})
        elif et == "tool_call":
            tool_rows.append({k: e.get(k) for k in ["session_id", "node_id", "parent_node_id", "role", "tool_type", "args_hash", "args_preview", "start_time", "end_time", "output_bytes", "success", "next_llm_node_id", "tool_output_block_id", "hot_state_bytes_before_tool", "hot_state_bytes_for_next_llm", "returncode", "timeout", "output_hash", "output_preview"]})

    sessions_df = pd.DataFrame(sessions.values())
    llm_df = pd.DataFrame(llm_rows)
    tool_df = pd.DataFrame(tool_rows)
    block_df = pd.DataFrame(block_rows)
    if not sessions_df.empty:
        sessions_df["duration_s"] = sessions_df.apply(lambda r: safe_float(r.get("end_time")) - safe_float(r.get("start_time")), axis=1)
        sessions_df["llm_calls"] = sessions_df["session_id"].map(llm_df.groupby("session_id").size() if not llm_df.empty else {})
        sessions_df["tool_calls"] = sessions_df["session_id"].map(tool_df.groupby("session_id").size() if not tool_df.empty else {})
    sessions_df.to_csv(ROOT / "sessions_round2.csv", index=False)
    llm_df.to_csv(ROOT / "llm_calls_round2.csv", index=False)
    tool_df.to_csv(ROOT / "tool_calls_round2.csv", index=False)
    block_df.to_csv(ROOT / "prompt_blocks_round2.csv", index=False)

    kv_cfg = load_kv_config(cfg["model"].get("model_path", MODEL_DIR_DEFAULT))
    block_map = {n: g.sort_values("block_order").to_dict("records") for n, g in block_df.groupby("node_id")} if not block_df.empty else {}
    llm_idx = llm_df.set_index("node_id") if not llm_df.empty else pd.DataFrame()
    fan_child: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    kv_edges = []
    for _, row in llm_df.iterrows():
        parents = json.loads(row.get("parent_node_ids", "[]"))
        for p in parents:
            kind = row.get("fanout_kind") if row.get("fanout_kind") in {"natural", "controlled"} else "natural"
            fan_child[(row["session_id"], p, kind)].append(row["node_id"])
            common = TraceLogger.common_prefix(block_map.get(p, []), block_map.get(row["node_id"], []))
            reused = max(common, safe_int(row.get("reused_prefix_tokens")))
            kv_edges.append({
                "session_id": row["session_id"],
                "parent_node_id": p,
                "child_node_id": row["node_id"],
                "parent_role": llm_idx.loc[p]["role"] if p in llm_idx.index else "",
                "child_role": row.get("role"),
                "workflow_depth": row.get("workflow_depth"),
                "branch_id": row.get("branch_id"),
                "is_on_critical_path": row.get("is_on_critical_path"),
                "reused_prefix_tokens": reused,
                "common_prefix_tokens": common,
                "kv_bytes": reused * int(kv_cfg["bytes_per_token"]),
            })
    kv_df = pd.DataFrame(kv_edges)
    kv_df.to_csv(ROOT / "kv_reuse_edges_round2.csv", index=False)

    fan_rows = []
    for (sid, parent, kind), children in fan_child.items():
        if len(children) < 2:
            continue
        child_blocks = [block_map.get(c, []) for c in children]
        shared = 0
        if child_blocks and all(child_blocks):
            for cols in zip(*child_blocks):
                ids = {x.get("block_id") for x in cols}
                if len(ids) != 1:
                    break
                shared += safe_int(cols[0].get("token_len"))
        inputs = [safe_int(llm_idx.loc[c].get("input_tokens")) for c in children if c in llm_idx.index]
        mean_input = sum(inputs) / len(inputs) if inputs else 0
        shared_kv = shared * int(kv_cfg["bytes_per_token"])
        fan_rows.append({
            "session_id": sid,
            "parent_node_id": parent,
            "fanout_kind": kind,
            "child_node_ids": json.dumps(children),
            "fanout_degree": len(children),
            "shared_prefix_tokens": shared,
            "mean_child_input_tokens": mean_input,
            "shared_prefix_ratio": shared / mean_input if mean_input else 0,
            "shared_kv_bytes": shared_kv,
            "replication_waste_bytes": shared_kv * max(0, len(children) - 1),
        })
    fan_df = pd.DataFrame(fan_rows)
    fan_df.to_csv(ROOT / "fanout_events_round2.csv", index=False)

    tool_gap_rows = []
    for _, t in tool_df.iterrows():
        hot = safe_int(t.get("hot_state_bytes_for_next_llm"))
        gap_ms = max(0, (safe_float(t.get("end_time")) - safe_float(t.get("start_time"))) * 1000)
        # Existing KV can move during the tool; tool output itself is excluded.
        mig_ms = (hot * 8) / (256 * (1024**3) / 1000) if hot > 0 else 0
        tool_gap_rows.append({
            "session_id": t.get("session_id"),
            "tool_node_id": t.get("node_id"),
            "next_llm_node_id": t.get("next_llm_node_id"),
            "role": t.get("role"),
            "tool_type": t.get("tool_type"),
            "tool_gap_ms": gap_ms,
            "hot_state_bytes": hot,
            "estimated_migration_time_ms": mig_ms,
            "gap_to_migration_ratio": gap_ms / mig_ms if mig_ms > 0 else math.inf,
            "coverable": bool(mig_ms > 0 and gap_ms >= mig_ms),
            "hidden_migration_ratio": 1.0 if mig_ms == 0 else min(1.0, gap_ms / mig_ms),
        })
    tool_gap_df = pd.DataFrame(tool_gap_rows)
    tool_gap_df.to_csv(ROOT / "tool_gap_events_round2.csv", index=False)

    role_counter: Counter[tuple[str, str]] = Counter()
    role_bytes: Counter[tuple[str, str]] = Counter()
    if not kv_df.empty:
        for _, r in kv_df.iterrows():
            key = (str(r.get("parent_role")), str(r.get("child_role")))
            role_counter[key] += 1
            role_bytes[key] += safe_int(r.get("kv_bytes"))
    total = sum(role_counter.values()) or 1
    probs = [v / total for v in role_counter.values() if v]
    entropy = -sum(p * math.log2(p) for p in probs)
    role_rows = []
    cume = 0
    for rank, (key, cnt) in enumerate(role_counter.most_common(), start=1):
        cume += cnt
        role_rows.append({
            "role_i": key[0],
            "role_j": key[1],
            "transition_count": cnt,
            "transition_prob": cnt / total,
            "transition_entropy": entropy,
            "rank": rank,
            "topk_cumulative_mass": cume / total,
            "role_pair_carried_bytes": role_bytes[key],
            "edge_weight": role_bytes[key] * cnt,
        })
    pd.DataFrame(role_rows).to_csv(ROOT / "role_transitions_round2.csv", index=False)
    cp_df = kv_df[kv_df.get("is_on_critical_path", False).astype(str).isin(["True", "true", "1"])] if not kv_df.empty else pd.DataFrame()
    cp_df.to_csv(ROOT / "critical_path_edges_round2.csv", index=False)

    summary = {
        "timestamp": iso(),
        "sessions": int(len(sessions_df)),
        "natural_sessions": int((sessions_df.get("controlled", False) == False).sum()) if not sessions_df.empty else 0,  # noqa: E712
        "controlled_sessions": int((sessions_df.get("controlled", False) == True).sum()) if not sessions_df.empty else 0,  # noqa: E712
        "llm_calls": int(len(llm_df)),
        "tool_calls": int(len(tool_df)),
        "llm_errors": int((llm_df.get("error", pd.Series(dtype=str)).fillna("") != "").sum()) if not llm_df.empty else 0,
        "failed_sessions": int((sessions_df.get("success", pd.Series(dtype=bool)) == False).sum()) if not sessions_df.empty else 0,  # noqa: E712
        "fanout_events": int(len(fan_df)),
        "natural_fanout_events": int((fan_df.get("fanout_kind", pd.Series(dtype=str)) == "natural").sum()) if not fan_df.empty else 0,
        "controlled_fanout_events": int((fan_df.get("fanout_kind", pd.Series(dtype=str)) == "controlled").sum()) if not fan_df.empty else 0,
        "hot_state_tool_gaps": int((tool_gap_df.get("hot_state_bytes", pd.Series(dtype=int)) > 0).sum()) if not tool_gap_df.empty else 0,
        "hot_state_tool_types": sorted(tool_gap_df[tool_gap_df.get("hot_state_bytes", 0) > 0]["tool_type"].dropna().unique().tolist()) if not tool_gap_df.empty else [],
        "role_entropy": float(entropy),
        "kv_config": kv_cfg,
    }
    summary["quality_gate"] = {
        "natural_sessions_ge_50_or_llm_ge_300": bool(summary["natural_sessions"] >= 50 or summary["llm_calls"] >= 300),
        "fanout_events_ge_30": bool(summary["fanout_events"] >= 30),
        "hot_state_tool_gaps_ge_50": bool(summary["hot_state_tool_gaps"] >= 50),
        "hot_state_tool_types_ge_3": bool(len(summary["hot_state_tool_types"]) >= 3),
    }
    (ROOT / "summary_round2.json").write_text(json.dumps(summary, indent=2))
    return summary
