import asyncio
import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import (
    FunctionCallResultFrame,
    InputAudioRawFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)

from audio_arena.cli import MODEL_ALIASES, infer_pipeline, resolve_model_alias
from audio_arena.pipelines.elevenagents import (
    ElevenAgentsLLMService,
    ElevenAgentsPipeline,
    parse_elevenagents_model,
    parse_pcm_sample_rate,
    resolve_agent_id,
)
from audio_arena.pipelines.elevenagents_config import (
    AGENT_AUDIO_FORMAT,
    CLIENT_EVENTS,
    agent_config_snapshot,
    build_agent_config,
    build_client_tool_config,
)


class FakeSocket:
    def __init__(self):
        self.sent = []

    async def send(self, payload):
        self.sent.append(json.loads(payload))

    async def close(self):
        pass


def make_service(**kwargs):
    service = ElevenAgentsLLMService(
        api_key="k",
        agent_id="agent_1",
        complete_drain_secs=0.01,
        idle_fallback_secs=0.05,
        **kwargs,
    )
    service.frames = []

    async def capture(frame, direction=None):
        service.frames.append(frame)

    service.push_frame = capture
    service._socket = FakeSocket()
    service.stop_ttfb_metrics = mock.AsyncMock()
    return service


def audio_b64(n=480):
    return base64.b64encode(b"\x01\x00" * n).decode()


class ModelNamingTests(unittest.TestCase):
    def test_parse_model(self):
        self.assertEqual(parse_elevenagents_model("elevenagents"), "gpt-4.1")
        self.assertEqual(parse_elevenagents_model("elevenagents-claude-sonnet-4-5"), "claude-sonnet-4-5")
        self.assertEqual(parse_elevenagents_model("elevenagents:gemini-2.5-flash"), "gemini-2.5-flash")
        with self.assertRaises(ValueError):
            parse_elevenagents_model("gpt-4o")

    def test_cli_registration(self):
        self.assertEqual(infer_pipeline("elevenagents-gpt-4.1"), "elevenagents")
        self.assertEqual(infer_pipeline("elevenagents-gpt-realtime"), "elevenagents")
        actual, service, pipeline = resolve_model_alias("elevenagents", None, None)
        self.assertEqual((actual, service, pipeline), ("elevenagents-gpt-4.1", None, "elevenagents"))
        # Existing routing is unchanged.
        self.assertEqual(infer_pipeline("gpt-realtime"), "realtime")
        self.assertEqual(infer_pipeline("gpt-4o"), "text")
        self.assertIn("elevenagents", MODEL_ALIASES)
        self.assertIs(ElevenAgentsPipeline.requires_service, False)

    def test_pcm_rate(self):
        self.assertEqual(parse_pcm_sample_rate("pcm_24000"), 24000)
        self.assertEqual(parse_pcm_sample_rate(None), 16000)
        with self.assertRaises(ValueError):
            parse_pcm_sample_rate("ulaw_8000")

    def test_resolve_agent_id(self):
        registry = {"appointment_bench": {"gpt-4.1": {"agent_id": "agent_abc"}}, "grocery_bench": {"gpt-4.1": "agent_old"}}
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ELEVENLABS_AGENT_ID", None)
            self.assertEqual(resolve_agent_id("appointment_bench", "gpt-4.1", registry=registry), "agent_abc")
            self.assertEqual(resolve_agent_id("grocery_bench", "gpt-4.1", registry=registry), "agent_old")
            with self.assertRaises(EnvironmentError):
                resolve_agent_id("event_bench", "gpt-4.1", registry=registry)
        with mock.patch.dict(os.environ, {"ELEVENLABS_AGENT_ID": "agent_env"}):
            self.assertEqual(resolve_agent_id("event_bench", "x", registry={}), "agent_env")


class ConfigBuilderTests(unittest.TestCase):
    def test_client_tool_with_params(self):
        schema = FunctionSchema(
            name="check",
            description="Check things.",
            properties={"date": {"type": "string"}, "tags": {"type": "array", "items": {"type": "object"}}},
            required=["date"],
        )
        config, warnings = build_client_tool_config(schema)
        self.assertEqual(config["type"], "client")
        self.assertTrue(config["expects_response"])
        self.assertEqual(config["pre_tool_speech"], "off")
        self.assertEqual(config["parameters"]["required"], ["date"])
        # Missing descriptions are filled in; original schema is untouched.
        self.assertEqual(config["parameters"]["properties"]["date"]["description"], "date")
        self.assertNotIn("description", schema.properties["date"])
        self.assertEqual(len(warnings), 1)

    def test_client_tool_without_params(self):
        schema = FunctionSchema(name="end_session", description="End.", properties={}, required=[])
        config, warnings = build_client_tool_config(schema)
        self.assertNotIn("parameters", config)
        self.assertEqual(warnings, [])

    def test_agent_config(self):
        body = build_agent_config(
            name="n", system_instruction="SYS", llm="gpt-4.1", tool_ids=["t1", "t2"]
        )
        cc = body["conversation_config"]
        self.assertEqual(cc["asr"]["user_input_audio_format"], AGENT_AUDIO_FORMAT)
        self.assertEqual(cc["tts"]["agent_output_audio_format"], AGENT_AUDIO_FORMAT)
        self.assertEqual(cc["agent"]["prompt"]["tool_ids"], ["t1", "t2"])
        self.assertEqual(cc["agent"]["first_message"], "")
        self.assertIn("agent_response_complete", cc["conversation"]["client_events"])
        self.assertGreaterEqual(cc["conversation"]["max_duration_seconds"], 7200)
        self.assertTrue(
            body["platform_settings"]["overrides"]["conversation_config_override"]["agent"]["prompt"]["prompt"]
        )
        snap = agent_config_snapshot(body)
        self.assertEqual(snap["llm"], "gpt-4.1")
        self.assertEqual(snap["tool_count"], 2)
        self.assertNotIn("SYS", json.dumps(snap))
        self.assertEqual(set(CLIENT_EVENTS) & {"audio", "client_tool_call"}, {"audio", "client_tool_call"})


class ServiceProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_initiation_message_includes_prompt_override(self):
        service = make_service(prompt_override="PROMPT")
        msg = service.build_initiation_message()
        self.assertEqual(msg["type"], "conversation_initiation_client_data")
        self.assertEqual(msg["conversation_config_override"]["agent"]["prompt"]["prompt"], "PROMPT")
        self.assertNotIn("conversation_config_override", make_service().build_initiation_message())

    async def test_metadata_sets_formats_and_greets(self):
        service = make_service(greet_on_start=True)
        await service._handle_event(
            {
                "type": "conversation_initiation_metadata",
                "conversation_initiation_metadata_event": {
                    "conversation_id": "conv_1",
                    "agent_output_audio_format": "pcm_24000",
                    "user_input_audio_format": "pcm_24000",
                },
            }
        )
        self.assertTrue(service._ready.is_set())
        self.assertEqual(service.conversation_id, "conv_1")
        self.assertEqual(service._output_sample_rate, 24000)
        self.assertEqual(service._socket.sent[0]["type"], "user_message")
        self.assertEqual(service._socket.sent[0]["text"], "Greet the user briefly.")

    async def test_no_greeting_in_rehydration_mode(self):
        service = make_service(greet_on_start=False)
        await service._handle_event(
            {"type": "conversation_initiation_metadata", "conversation_initiation_metadata_event": {}}
        )
        self.assertEqual(service._socket.sent, [])

    async def test_ping_gets_pong(self):
        service = make_service()
        await service._handle_event({"type": "ping", "ping_event": {"event_id": 7, "ping_ms": 10}})
        self.assertEqual(service._socket.sent, [{"type": "pong", "event_id": 7}])

    async def test_user_audio_is_sent_as_chunk_without_type(self):
        service = make_service()
        service._ready.set()
        service._input_sample_rate = 24000
        pcm = b"\x02\x00" * 240
        await service._send_user_audio(InputAudioRawFrame(audio=pcm, sample_rate=24000, num_channels=1))
        self.assertEqual(service._socket.sent, [{"user_audio_chunk": base64.b64encode(pcm).decode()}])

    async def test_user_audio_dropped_before_ready(self):
        service = make_service()
        await service._send_user_audio(InputAudioRawFrame(audio=b"\x00\x00" * 10, sample_rate=24000, num_channels=1))
        self.assertEqual(service._socket.sent, [])

    async def test_response_frame_sequence_audio_text_complete(self):
        service = make_service()
        service._output_sample_rate = 24000
        await service._handle_event({"type": "audio", "audio_event": {"audio_base_64": audio_b64()}})
        await service._handle_event({"type": "agent_response", "agent_response_event": {"agent_response": "Hello there."}})
        await service._handle_event({"type": "audio", "audio_event": {"audio_base_64": audio_b64()}})
        await service._handle_event({"type": "agent_response_complete", "agent_response_complete_event": {"event_id": 1}})
        await asyncio.sleep(0.1)

        kinds = [type(f) for f in service.frames]
        self.assertEqual(
            kinds,
            [
                LLMFullResponseStartFrame,
                TTSStartedFrame,
                TTSAudioRawFrame,
                TTSTextFrame,
                TTSAudioRawFrame,
                TTSStoppedFrame,
                LLMFullResponseEndFrame,
            ],
        )
        self.assertEqual(service.frames[2].sample_rate, 24000)
        self.assertEqual(service.frames[3].text, "Hello there. ")

    async def test_idle_fallback_closes_response_without_complete_event(self):
        service = make_service()
        await service._handle_event({"type": "audio", "audio_event": {"audio_base_64": audio_b64()}})
        await service._handle_event({"type": "agent_response", "agent_response_event": {"agent_response": "Hi."}})
        await asyncio.sleep(0.2)
        self.assertIsInstance(service.frames[-2], TTSStoppedFrame)
        self.assertIsInstance(service.frames[-1], LLMFullResponseEndFrame)

    async def test_new_audio_after_close_starts_new_response(self):
        service = make_service()
        for _ in range(2):
            await service._handle_event({"type": "audio", "audio_event": {"audio_base_64": audio_b64()}})
            await service._handle_event({"type": "agent_response", "agent_response_event": {"agent_response": "A."}})
            await service._handle_event({"type": "agent_response_complete", "agent_response_complete_event": {}})
            await asyncio.sleep(0.1)
        self.assertEqual(sum(isinstance(f, LLMFullResponseStartFrame) for f in service.frames), 2)
        self.assertEqual(sum(isinstance(f, TTSStoppedFrame) for f in service.frames), 2)

    async def test_user_transcript_becomes_transcription_frame(self):
        service = make_service()
        await service._handle_event(
            {"type": "user_transcript", "user_transcription_event": {"user_transcript": "hello"}}
        )
        self.assertIsInstance(service.frames[0], TranscriptionFrame)
        self.assertEqual(service.frames[0].text, "hello")

    async def test_tool_call_runs_function_and_returns_result(self):
        service = make_service()
        service.run_function_calls = mock.AsyncMock()
        await service._handle_event(
            {
                "type": "client_tool_call",
                "client_tool_call": {
                    "tool_name": "check_availability",
                    "tool_call_id": "call_1",
                    "parameters": {"date": "2025-01-14"},
                },
            }
        )
        (calls,) = service.run_function_calls.call_args.args
        self.assertEqual(calls[0].function_name, "check_availability")
        self.assertEqual(calls[0].tool_call_id, "call_1")
        self.assertEqual(calls[0].arguments, {"date": "2025-01-14"})

        # Result delivery is driven by the function-call result broadcast.
        with mock.patch(
            "pipecat.processors.frame_processor.FrameProcessor.broadcast_frame",
            new=mock.AsyncMock(),
        ) as base_broadcast:
            await service.broadcast_frame(
                FunctionCallResultFrame,
                function_name="check_availability",
                tool_call_id="call_1",
                arguments={},
                result={"slots": ["09:00"]},
            )
            base_broadcast.assert_awaited_once()
        sent = service._socket.sent[-1]
        self.assertEqual(sent["type"], "client_tool_result")
        self.assertEqual(sent["tool_call_id"], "call_1")
        self.assertEqual(json.loads(sent["result"]), {"slots": ["09:00"]})
        self.assertFalse(sent["is_error"])

    async def test_tool_result_ignored_for_unknown_call_and_none_is_error(self):
        service = make_service()
        await service._send_tool_result("unknown", {"x": 1})
        self.assertEqual(service._socket.sent, [])
        service._pending_tool_calls.add("c2")
        await service._send_tool_result("c2", None)
        self.assertTrue(service._socket.sent[0]["is_error"])

    async def test_response_stays_open_while_tool_call_pending(self):
        service = make_service()
        await service._handle_event({"type": "audio", "audio_event": {"audio_base_64": audio_b64()}})
        service.run_function_calls = mock.AsyncMock()
        await service._handle_event(
            {"type": "client_tool_call", "client_tool_call": {"tool_name": "t", "tool_call_id": "c1", "parameters": {}}}
        )
        await asyncio.sleep(0.15)
        self.assertFalse(any(isinstance(f, TTSStoppedFrame) for f in service.frames))
        await service._send_tool_result("c1", {"ok": True})
        await asyncio.sleep(0.15)
        self.assertTrue(any(isinstance(f, TTSStoppedFrame) for f in service.frames))


class PipelineMetadataTests(unittest.TestCase):
    def test_create_llm_requires_api_key(self):
        benchmark = mock.Mock(system_instruction="SYS")
        benchmark.name = "appointment_bench"
        pipeline = ElevenAgentsPipeline(benchmark)
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(EnvironmentError):
                pipeline._create_llm(None, "elevenagents")

    def test_create_llm_builds_service_with_prompt_and_history(self):
        benchmark = mock.Mock(system_instruction="SYS")
        benchmark.name = "appointment_bench"
        pipeline = ElevenAgentsPipeline(benchmark)
        pipeline._rehydration_turns = [
            {"input": "hi", "golden_text": "hello", "required_function_call": None}
        ]
        with tempfile.TemporaryDirectory() as tmp:
            pipeline.recorder = mock.Mock(run_dir=Path(tmp))
            env = {"ELEVENLABS_API_KEY": "k", "ELEVENLABS_AGENT_ID": "agent_env"}
            with mock.patch.dict(os.environ, env, clear=True):
                service = pipeline._create_llm(None, "elevenagents-gpt-4.1")
            self.assertIsInstance(service, ElevenAgentsLLMService)
            self.assertEqual(service._agent_id, "agent_env")
            self.assertTrue(service._prompt_override.startswith("SYS"))
            self.assertIn("CONVERSATION HISTORY (GOLDEN)", service._prompt_override)
            self.assertFalse(service._greet_on_start)
            meta = json.loads((Path(tmp) / "elevenagents_agent.json").read_text())
            self.assertEqual(meta["llm"], "gpt-4.1")
            self.assertEqual(meta["agent_id"], "agent_env")


if __name__ == "__main__":
    unittest.main()
