"""Create (or update) ElevenAgents agents for audio-arena benchmarks.

ElevenLabs agents need their client tools registered up front, so each
(benchmark, LLM) pair gets its own agent: the benchmark's tools are created as
client tools and attached via ``tool_ids``. Agent ids are saved to a local,
gitignored registry (``elevenagents_agents.json``) that the ``elevenagents``
pipeline reads at run time.

Examples:
    export ELEVENLABS_API_KEY=...
    uv run python scripts/elevenagents_setup.py appointment_bench --llm gpt-4.1 --dry-run
    uv run python scripts/elevenagents_setup.py appointment_bench --llm gpt-4.1
    uv run python scripts/elevenagents_setup.py all --llm claude-sonnet-4-5
    uv run python scripts/elevenagents_setup.py appointment_bench --llm gpt-4.1 --update

Then run:
    uv run audio-arena run appointment_bench --model elevenagents-gpt-4.1
"""

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

from audio_arena.pipelines.elevenagents import (
    DEFAULT_API_BASE,
    load_registry,
    registry_path,
)
from audio_arena.pipelines.elevenagents_config import (
    DEFAULT_ASR_PROVIDER,
    DEFAULT_TTS_MODEL,
    DEFAULT_TURN_TIMEOUT_SECONDS,
    DEFAULT_VOICE_ID,
    agent_config_snapshot,
    build_agent_config,
    build_client_tool_config,
)

BENCHMARKS = [
    "conversation_bench",
    "appointment_bench",
    "assistant_bench",
    "event_bench",
    "grocery_bench",
    "product_bench",
]


def _client(api_key: str, base: str) -> httpx.Client:
    return httpx.Client(
        base_url=base.rstrip("/"),
        headers={"xi-api-key": api_key},
        timeout=60.0,
    )


def _check(resp: httpx.Response, what: str) -> dict:
    if resp.status_code >= 400:
        sys.exit(f"{what} failed ({resp.status_code}): {resp.text[:800]}")
    return resp.json()


def setup_benchmark(args, benchmark_name: str, client, registry: dict) -> None:
    config_module = importlib.import_module(f"benchmarks.{benchmark_name}.config")
    benchmark = config_module.BenchmarkConfig
    system_instruction = benchmark.system_instruction
    tools = benchmark.tools_schema.standard_tools

    existing = registry.get(benchmark_name, {}).get(args.llm)
    update = bool(args.update and existing)
    if args.update and not existing:
        print(f"[{benchmark_name}] no registered agent for llm={args.llm}; creating a new one")

    tool_configs = []
    for schema in tools:
        tool_config, warnings = build_client_tool_config(
            schema, pre_tool_speech=args.pre_tool_speech
        )
        tool_configs.append(tool_config)
        for w in warnings:
            print(f"[{benchmark_name}] WARNING: {w}")

    tool_ids: list[str]
    if update and not args.refresh_tools:
        tool_ids = list(existing.get("tool_ids", []))
    elif args.dry_run:
        tool_ids = [f"<tool_id:{c['name']}>" for c in tool_configs]
    else:
        tool_ids = []
        for tool_config in tool_configs:
            data = _check(
                client.post("/v1/convai/tools", json={"tool_config": tool_config}),
                f"create tool {tool_config['name']}",
            )
            tool_ids.append(data["id"])
            print(f"[{benchmark_name}] tool {tool_config['name']} -> {data['id']}")

    agent_body = build_agent_config(
        name=f"audio-arena-{benchmark_name}-{args.llm}",
        system_instruction=system_instruction,
        llm=args.llm,
        tool_ids=tool_ids,
        asr_provider=args.asr_provider,
        tts_model=args.tts_model,
        voice_id=args.voice_id,
        turn_timeout=args.turn_timeout,
        temperature=args.temperature,
    )

    if args.dry_run:
        printable = json.loads(json.dumps(agent_body))
        printable["conversation_config"]["agent"]["prompt"]["prompt"] = (
            f"<{len(system_instruction)} chars of benchmark system prompt>"
        )
        print(f"[{benchmark_name}] DRY RUN tool configs:")
        print(json.dumps(tool_configs, indent=2))
        print(f"[{benchmark_name}] DRY RUN agent body:")
        print(json.dumps(printable, indent=2))
        return

    if update:
        agent_id = existing["agent_id"]
        _check(client.patch(f"/v1/convai/agents/{agent_id}", json=agent_body), "update agent")
        print(f"[{benchmark_name}] updated agent {agent_id}")
    else:
        data = _check(client.post("/v1/convai/agents/create", json=agent_body), "create agent")
        agent_id = data["agent_id"]
        print(f"[{benchmark_name}] created agent {agent_id}")

    registry.setdefault(benchmark_name, {})[args.llm] = {
        "agent_id": agent_id,
        "tool_ids": tool_ids,
        "config": agent_config_snapshot(agent_body),
    }


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("benchmark", help=f"Benchmark name or 'all' ({', '.join(BENCHMARKS)})")
    p.add_argument("--llm", default="gpt-4.1", help="ElevenLabs LLM id backing the agent (default: gpt-4.1)")
    p.add_argument("--asr-provider", default=DEFAULT_ASR_PROVIDER, help="ElevenLabs STT provider (default: %(default)s)")
    p.add_argument("--tts-model", default=DEFAULT_TTS_MODEL, help="ElevenLabs TTS model (default: %(default)s)")
    p.add_argument("--voice-id", default=DEFAULT_VOICE_ID, help="ElevenLabs voice id (default: %(default)s)")
    p.add_argument("--turn-timeout", type=float, default=DEFAULT_TURN_TIMEOUT_SECONDS, help="Seconds before the agent re-engages a silent user")
    p.add_argument("--temperature", type=float, default=None, help="LLM temperature (default: platform default)")
    p.add_argument("--pre-tool-speech", choices=["auto", "force", "off"], default="off", help="Whether the agent speaks before a tool call (default: off)")
    p.add_argument("--update", action="store_true", help="PATCH an already-registered agent instead of creating a new one")
    p.add_argument("--refresh-tools", action="store_true", help="With --update, also re-create the client tools")
    p.add_argument("--dry-run", action="store_true", help="Print the payloads without calling the API")
    args = p.parse_args()

    names = BENCHMARKS if args.benchmark == "all" else [args.benchmark]
    for name in names:
        if name not in BENCHMARKS:
            sys.exit(f"Unknown benchmark '{name}'")

    api_key = os.getenv("ELEVENLABS_API_KEY")
    if not api_key and not args.dry_run:
        sys.exit("ELEVENLABS_API_KEY environment variable is required")

    base = os.getenv("ELEVENLABS_API_BASE", DEFAULT_API_BASE)
    registry = load_registry()
    with _client(api_key or "", base) as client:
        for name in names:
            setup_benchmark(args, name, client, registry)
            if not args.dry_run:
                path = registry_path()
                path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
                print(f"[{name}] registry saved to {path}")


if __name__ == "__main__":
    main()
