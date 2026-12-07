"""Offline end-to-end smoke test for the ElevenAgents pipeline.

Runs the real audio-arena pipeline (paced input, VAD, TurnGate, recording, scripted
tool handling) against a local fake ElevenLabs agent WebSocket server, so the
plumbing can be validated without an API key or network access. It does NOT
validate the live ElevenLabs API; see the README section for the live check.

Requires the benchmark's TTS audio for the selected turns (downloaded from HF).

Usage:
    uv run python tests/e2e_fake_elevenagents.py [benchmark] [turns]
    uv run python tests/e2e_fake_elevenagents.py appointment_bench 0,1,2,3,4
    uv run python tests/e2e_fake_elevenagents.py appointment_bench 3 --rehydrate
"""

import asyncio
import base64
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from websockets.asyncio.server import serve

from audio_arena import cli
from audio_arena.pipelines.elevenagents import ElevenAgentsLLMService

SAMPLE_RATE = 24000
SPEECH_RMS = 300.0
END_OF_SPEECH_SILENCE_SECS = 0.8


def speechlike(seconds: float) -> bytes:
    """Real recorded speech (a benchmark user turn) so Silero VAD / tag alignment behave realistically."""
    import soundfile as sf

    wavs = sorted(Path("benchmarks").glob("*/audio/turn_002.wav"))
    if not wavs:
        raise SystemExit("Need benchmarks/*/audio/turn_002.wav (downloaded from HF) for fake bot speech")
    data, sr = sf.read(str(wavs[0]), dtype="int16")
    assert sr == SAMPLE_RATE, sr
    return data[: int(SAMPLE_RATE * seconds)].tobytes()


class FakeAgent:
    """Minimal scripted ElevenAgents server: greets, then answers each user utterance."""

    def __init__(self, tool_turns: dict[int, dict]):
        self.tool_turns = tool_turns  # utterance index -> {"tool_name", "parameters"}
        self.utterance = 0
        self.received_init: dict = {}
        self.tool_results: list[dict] = []
        self._speech_seen = False
        self._silence_secs = 0.0
        self._tool_event = asyncio.Event()
        self._responding = False
        self.greeted = False

    async def speak(self, ws, text: str, seconds: float = 3.0):
        audio = speechlike(seconds)
        step = SAMPLE_RATE // 4 * 2  # 0.25s chunks
        for i in range(0, len(audio), step):
            await ws.send(json.dumps({"type": "audio", "audio_event": {"audio_base_64": base64.b64encode(audio[i : i + step]).decode(), "event_id": i}}))
            await asyncio.sleep(0.05)
        await ws.send(json.dumps({"type": "agent_response", "agent_response_event": {"agent_response": text}}))
        await ws.send(json.dumps({"type": "agent_response_complete", "agent_response_complete_event": {"event_id": 1}}))

    async def respond(self, ws):
        idx = self.utterance
        self.utterance += 1
        self._responding = True
        try:
            await ws.send(json.dumps({"type": "user_transcript", "user_transcription_event": {"user_transcript": f"(user turn {idx})"}}))
            spec = self.tool_turns.get(idx)
            if spec:
                self._tool_event.clear()
                await ws.send(json.dumps({"type": "client_tool_call", "client_tool_call": {"tool_name": spec["tool_name"], "tool_call_id": f"call_{idx}", "parameters": spec["parameters"]}}))
                await asyncio.wait_for(self._tool_event.wait(), timeout=10)
            await self.speak(ws, f"Fake answer for turn {idx}.")
        finally:
            self._responding = False

    async def handler(self, ws):
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("type") == "conversation_initiation_client_data":
                self.received_init = msg
                await ws.send(json.dumps({"type": "conversation_initiation_metadata", "conversation_initiation_metadata_event": {"conversation_id": "conv_fake", "agent_output_audio_format": "pcm_24000", "user_input_audio_format": "pcm_24000"}}))
            elif msg.get("type") == "user_message":
                self.greeted = True
                asyncio.ensure_future(self.speak(ws, "Hello, how can I help you today?"))
            elif msg.get("type") == "client_tool_result":
                self.tool_results.append(msg)
                self._tool_event.set()
            elif "user_audio_chunk" in msg and not self._responding:
                pcm = np.frombuffer(base64.b64decode(msg["user_audio_chunk"]), dtype=np.int16)
                if len(pcm) == 0:
                    continue
                rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))
                if rms > SPEECH_RMS:
                    self._speech_seen, self._silence_secs = True, 0.0
                elif self._speech_seen:
                    self._silence_secs += len(pcm) / SAMPLE_RATE
                    if self._silence_secs >= END_OF_SPEECH_SILENCE_SECS:
                        self._speech_seen = False
                        asyncio.ensure_future(self.respond(ws))


async def main(benchmark: str, turns: str, tool_turns: dict[int, dict], rehydrate: bool = False):
    agent = FakeAgent(tool_turns)
    async with serve(agent.handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]

        async def fake_signed_url(self):
            return f"ws://127.0.0.1:{port}/"

        ElevenAgentsLLMService._get_signed_url = fake_signed_url

        with tempfile.TemporaryDirectory() as tmp:
            registry = Path(tmp) / "agents.json"
            registry.write_text(json.dumps({benchmark: {"gpt-4.1": {"agent_id": "agent_fake", "config": {"llm": "gpt-4.1"}}}}))
            os.environ["ELEVENAGENTS_REGISTRY"] = str(registry)
            os.environ["ELEVENLABS_API_KEY"] = "fake"
            os.environ.pop("ELEVENLABS_AGENT_ID", None)

            if rehydrate:
                await cli._run_rehydrated(benchmark, "elevenagents-gpt-4.1", None, None, turns, False, 1)
            else:
                await cli._run(benchmark, "elevenagents-gpt-4.1", None, None, turns, False)

    run_root = sorted((Path("runs") / benchmark).glob("*_elevenagents-gpt-4.1_*"))[-1]
    prompt = agent.received_init.get("conversation_config_override", {}).get("agent", {}).get("prompt", {}).get("prompt", "")
    print("override contains golden history:", "CONVERSATION HISTORY (GOLDEN)" in prompt, f"({len(prompt)} chars)")
    print("\n=== run dir:", run_root)
    print("init override has prompt:", bool(agent.received_init.get("conversation_config_override")))
    print("tool results sent:", [(r["tool_call_id"], r["is_error"]) for r in agent.tool_results])
    for line in (run_root / "transcript.jsonl").read_text().splitlines():
        row = json.loads(line)
        print(f"turn {row['turn']}: assistant={row.get('assistant_text')!r} tools={[t.get('name') for t in row.get('tool_calls', [])] if isinstance(row.get('tool_calls'), list) else row.get('tool_calls')}")
    meta_path = next(run_root.rglob("elevenagents_agent.json"))
    print("agent metadata:", meta_path.read_text())
    print("conversation.wav exists:", any(run_root.rglob("conversation.wav")))
    print("greeting trigger sent:", agent.greeted)


if __name__ == "__main__":
    bench = sys.argv[1] if len(sys.argv) > 1 else "appointment_bench"
    turn_arg = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "0,1,2,3,4"
    rehydrate = "--rehydrate" in sys.argv
    # In rehydrate mode a fresh conversation answers only the target turn, i.e. utterance 0.
    tool_idx = 0 if rehydrate else 3
    asyncio.run(main(bench, turn_arg, {tool_idx: {"tool_name": "check_availability", "parameters": {"date": "2025-01-13"}}}, rehydrate))
