# Round3 Adaptive Prefix Admission

## Setup

- Model serving recorded from Round2: `qwen3.6-27b-sglang-gpu1` at `http://127.0.0.1:30004/v1`.
- Model path: `/data2/model_zoo/Qwen/Qwen3.6-27B`.
- Round3 did not call the model again (`model_calls_in_round3 = 0`); it replays frozen Round2 trace CSV copies.
- Main replay scope is natural-only. Controlled fan-out rows are used only for stress/sanity Figure R3-5.

## Natural-only data scale

- Natural sessions: 56.
- Natural LLM calls: 544.
- Natural tool calls: 298.
- Natural fan-out events: 86.
- Natural hot-state tool gaps: 298.

## Why old full can hurt

Round2's issue was aggressive prefix replication. In this natural-only replay, the old full policy has normalized latency=1.024, traffic=1.978, and SRAM pressure=0.163. On the all-scope replay that includes controlled fan-out stress rows, old full has latency=1.052 and traffic=2.118. The mechanism is the same: old prefix replication adds copy traffic and SRAM pressure without enough admission control.

## Did adaptive prefix fix it?

Full-adaptive with balanced admission has normalized latency=0.995, normalized traffic=1.587, max-link=1.201, and SRAM pressure=0.105. Full-adaptive is therefore better than Session-local on latency and better than old full on traffic.

Toolgap-role without prefix is a strong control: normalized latency=0.995, traffic=1.587, and SRAM pressure=0.101. If Full-adaptive is not clearly better, the trace/replay currently supports tool-gap plus learned role placement more strongly than prefix replication.

Full-adaptive still has higher hop-weighted traffic than Session-local. The breakdown indicates that learned-role placement reduces SRAM footprint and tool-gap hiding keeps latency below baseline, but role offsets can increase hop distance relative to session-local placement. Adaptive prefix admission prevents the old replication explosion rather than creating a traffic win by itself: balanced admission accepts 71.0 one-replica copies and rejects 147.0 candidates for low fan-out/reuse.

## Admission decisions

Balanced Full-adaptive mean over seeds: prefix candidates=218.0, accepted replicas=71.0, SRAM rejects=0.0, hotspot rejects=0.0, low-fanout/reuse rejects=147.0, cost rejects=0.0.

Admission mode sweep:

- conservative: latency=0.995, traffic=1.587, SRAM=0.101, accepted_replicas=0.0
- balanced: latency=0.995, traffic=1.587, SRAM=0.105, accepted_replicas=71.0
- aggressive: latency=1.024, traffic=1.978, SRAM=0.129, accepted_replicas=205.2

## Figures

- Figure R3-1: old-prefix negative motivation and balanced admission breakdown.
- Figure R3-2: natural-only policy comparison.
- Figure R3-3: adaptive prefix sensitivity over replicas, SRAM threshold, and admission mode.
- Figure R3-4: incremental adaptive ablation with old-prefix negative path.
- Figure R3-5: natural vs controlled sanity only; not used as a main claim.

## Limitations

- Replay is still analytical wafer replay, not a real wafer kernel or hardware counter trace.
- Main trace comes from the self-written dynamic runtime inherited from Round2.
- The supplemental mini-SWE-agent/SWE-bench trajectory is not yet integrated into the main replay.
- No streaming first-token time is available.
- There are no real prefix-cache hit counters from SGLang; shared-prefix reuse remains trace-derived.
