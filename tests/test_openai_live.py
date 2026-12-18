import asyncio
import base64
import json
import math
import os
import struct
import unittest
from unittest.mock import AsyncMock, patch

from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    InputAudioRawFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext

from audio_arena.cli import (
    MODEL_ALIASES,
    get_disable_vad_status_messages,
    get_pipeline_class,
    infer_pipeline,
    resolve_model_alias,
)
from audio_arena.pipelines.openai_live import (
    OPENAI_LIVE_DEFAULT_DELEGATION_MODEL,
    OPENAI_LIVE_DEFAULT_URL,
    OPENAI_LIVE_INPUT_CHUNK_BYTES,
    OPENAI_LIVE_SAMPLE_RATE,
    OpenAILiveLLMService,
    OpenAILivePipeline,
    build_delegation_policy,
    convert_tools_schema_to_responses,
    resolve_openai_live_connection,
    resolve_openai_live_speech_eagerness,
)


def make_sine_pcm16(*, sample_rate=24000, duration_secs=0.05, amplitude=12000) -> bytes:
    n = int(sample_rate * duration_secs)
    samples = [
        int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)) for i in range(n)
    ]
    return struct.pack(f"<{n}h", *samples)


class DummyBenchmark:
    def __init__(self):
        self.system_instruction = "You are a helpful dental assistant."
        self.tools_schema = ToolsSchema(
            standard_tools=[
                FunctionSchema(
                    name="check_availability",
                    description="Check available slots",
                    properties={"date": {"type": "string"}},
                    required=["date"],
                )
            ]
        )
        self.turns = [{"input": "Can I book a cleaning?", "golden_text": "Sure!"}]


class FakeWebSocket:
    def __init__(self, messages=None, close_code=1000):
        self._messages = list(messages or [])
        self.sent: list[dict] = []
        self.close_code = close_code
        self.closed = False

    async def send(self, payload: str):
        self.sent.append(json.loads(payload))

    async def close(self):
        self.closed = True

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._messages:
            raise StopAsyncIteration
        return json.dumps(self._messages.pop(0))


def make_service(**kwargs) -> OpenAILiveLLMService:
    service = OpenAILiveLLMService(
        api_key="test-openai-key",
        model=kwargs.pop("model", "gpt-live-1.2"),
        system_instruction=kwargs.pop("system_instruction", "Be concise."),
        tools_payload=kwargs.pop("tools_payload", []),
        silence_passthrough_secs=0.02,
        turn_settle_secs=0.03,
        post_tool_fallback_secs=kwargs.pop("post_tool_fallback_secs", 0.05),
        backchannel_wait_secs=0.05,
        **kwargs,
    )
    service.set_context(LLMContext([{"role": "system", "content": "Be concise."}]))
    service.pushed_frames = []
    service.pushed_errors = []
    service.recorded_usage = []

    async def capture_frame(frame, direction=None):
        service.pushed_frames.append(frame)

    async def capture_error(error_msg="", exception=None, fatal=False):
        service.pushed_errors.append(error_msg)

    async def capture_usage(tokens):
        service.recorded_usage.append(tokens)

    service.push_frame = capture_frame
    service.push_error = capture_error
    service.start_llm_usage_metrics = capture_usage
    service.start_ttfb_metrics = AsyncMock()
    service.stop_ttfb_metrics = AsyncMock()
    service.start_processing_metrics = AsyncMock()
    service.stop_processing_metrics = AsyncMock()
    return service


def response_event(delegation_id: str, event: dict) -> dict:
    return {"type": "response.event", "delegation_id": delegation_id, "event": event}


class OpenAILiveCliAndConfigTests(unittest.TestCase):
    def test_aliases_and_pipeline_inference(self):
        for alias in ("gpt-live-1.2", "gpt-live-1.1"):
            with self.subTest(alias=alias):
                self.assertIn(alias, MODEL_ALIASES)
                self.assertEqual(resolve_model_alias(alias), (alias, None, "openai-live"))
                self.assertEqual(infer_pipeline(alias), "openai-live")
        self.assertEqual(infer_pipeline("gpt-realtime"), "realtime")
        self.assertIs(get_pipeline_class("openai-live"), OpenAILivePipeline)

    def test_disable_vad_is_ignored(self):
        msgs = get_disable_vad_status_messages(
            disable_vad=True,
            rehydrate=False,
            pipeline_type="openai-live",
            service=None,
            model="gpt-live-1.2",
        )
        self.assertEqual(len(msgs), 1)
        self.assertIn("Ignored", msgs[0])

    def test_env_resolution(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
                resolve_openai_live_connection("gpt-live-1.2")
            self.assertIsNone(resolve_openai_live_speech_eagerness())
        with patch.dict(os.environ, {"OPENAI_LIVE_SPEECH_EAGERNESS": "High"}, clear=True):
            self.assertEqual(resolve_openai_live_speech_eagerness(), "high")
        with (
            patch.dict(os.environ, {"OPENAI_LIVE_SPEECH_EAGERNESS": "max"}, clear=True),
            self.assertRaises(ValueError),
        ):
            resolve_openai_live_speech_eagerness()

    def test_tools_and_delegation_policy(self):
        tools = convert_tools_schema_to_responses(DummyBenchmark().tools_schema)
        self.assertEqual(
            tools,
            [
                {
                    "type": "function",
                    "name": "check_availability",
                    "description": "Check available slots",
                    "parameters": {
                        "type": "object",
                        "properties": {"date": {"type": "string"}},
                        "required": ["date"],
                    },
                }
            ],
        )
        policy = build_delegation_policy(tools)
        self.assertIn("Delegation policy:", policy)
        self.assertIn("- check_availability: Check available slots", policy)
        self.assertEqual(build_delegation_policy([]), "")

    def test_pipeline_builds_session_start_payload(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "k"}, clear=True):
            pipeline = OpenAILivePipeline(DummyBenchmark())
            pipeline.model_name = "gpt-live-1.2"
            pipeline._disable_vad = True
            self.assertFalse(pipeline._uses_manual_vad())
            llm = pipeline._create_llm(None, "gpt-live-1.2")

        self.assertEqual(llm.base_url, OPENAI_LIVE_DEFAULT_URL)
        payload = llm.build_session_start_payload()
        self.assertEqual(payload["type"], "session.start")
        session = payload["session"]
        self.assertEqual(session["model"], "gpt-live-1.2")
        self.assertTrue(session["instructions"].startswith("You are a helpful dental assistant."))
        self.assertIn("Delegation policy:", session["instructions"])
        self.assertEqual(
            session["audio"], {"format": {"type": "audio/pcm", "rate": OPENAI_LIVE_SAMPLE_RATE}}
        )
        self.assertNotIn("speech_eagerness", session)
        delegation = session["delegation"]
        self.assertEqual(delegation["type"], "responses")
        responses = delegation["responses"]
        self.assertEqual(responses["model"], OPENAI_LIVE_DEFAULT_DELEGATION_MODEL)
        self.assertEqual(responses["instructions"], "You are a helpful dental assistant.")
        self.assertEqual(responses["tool_choice"], "auto")
        self.assertEqual([t["name"] for t in responses["tools"]], ["check_availability"])
        self.assertNotIn("reasoning", responses)

    def test_connection_prefers_openai_then_the_gateway(self):
        igw = {
            "INTELLIGENCE_GATEWAY_URL": "https://gateway.example",
            "INTELLIGENCE_GATEWAY_API_KEY": "igw-key",
        }
        with patch.dict(os.environ, {"OPENAI_API_KEY": "k", **igw}, clear=True):
            self.assertEqual(
                resolve_openai_live_connection("gpt-live-1.2"),
                (OPENAI_LIVE_DEFAULT_URL, "k", "direct"),
            )
        with patch.dict(os.environ, igw, clear=True):
            self.assertEqual(
                resolve_openai_live_connection("gpt-live-1.2"),
                (
                    "wss://gateway.example/v1/realtime?model=gpt-live-1.2",
                    "igw-key",
                    "intelligence-gateway",
                ),
            )
            pipeline = OpenAILivePipeline(DummyBenchmark())
            pipeline.model_name = "gpt-live-1.2"
            llm = pipeline._create_llm(None, "gpt-live-1.2")
            self.assertEqual(llm.base_url, "wss://gateway.example/v1/realtime?model=gpt-live-1.2")
        with patch.dict(
            os.environ, {"OPENAI_LIVE_URL": "wss://proxy.example/live", **igw}, clear=True
        ):
            self.assertEqual(
                resolve_openai_live_connection("gpt-live-1.2"),
                ("wss://proxy.example/live", "igw-key", "custom"),
            )
        with (
            patch.dict(os.environ, {"OPENAI_LIVE_URL": "wss://proxy.example/live"}, clear=True),
            self.assertRaisesRegex(RuntimeError, "OPENAI_LIVE_URL"),
        ):
            resolve_openai_live_connection("gpt-live-1.2")

    def test_pipeline_env_overrides(self):
        env = {
            "OPENAI_API_KEY": "k",
            "OPENAI_LIVE_DELEGATION_MODEL": "gpt-5.5",
            "OPENAI_LIVE_DELEGATION_REASONING_EFFORT": "low",
            "OPENAI_LIVE_VOICE": "marin",
            "OPENAI_LIVE_SPEECH_EAGERNESS": "low",
        }
        with patch.dict(os.environ, env, clear=True):
            pipeline = OpenAILivePipeline(DummyBenchmark())
            pipeline.model_name = "gpt-live-1.2"
            session = pipeline._create_llm(None, "gpt-live-1.2").build_session_start_payload()[
                "session"
            ]
        self.assertEqual(session["audio"]["output"], {"voice": "marin"})
        self.assertEqual(session["speech_eagerness"], "low")
        self.assertEqual(session["delegation"]["responses"]["model"], "gpt-5.5")
        self.assertEqual(session["delegation"]["responses"]["reasoning"], {"effort": "low"})


class OpenAILiveProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_session_started_and_input_audio_chunking(self):
        service = make_service()
        ws = FakeWebSocket([{"type": "session.started", "session": {"id": "live_1"}}])
        service._websocket = ws
        service._should_reconnect = False
        await service._receive_task_handler()
        self.assertTrue(await service.wait_for_session_ready(timeout=0.1))

        service._websocket = ws
        pcm_16k = make_sine_pcm16(sample_rate=16000, duration_secs=0.25)
        await service._handle_input_audio(
            InputAudioRawFrame(audio=pcm_16k, sample_rate=16000, num_channels=1)
        )
        appends = [m for m in ws.sent if m["type"] == "session.input_audio.append"]
        self.assertEqual(len(appends), 2)
        for message in appends:
            self.assertEqual(len(base64.b64decode(message["audio"])), OPENAI_LIVE_INPUT_CHUNK_BYTES)

    async def test_output_audio_and_transcript_end_turn_after_settle(self):
        service = make_service()
        service.begin_turn(0.0)
        audible = base64.b64encode(make_sine_pcm16()).decode("ascii")
        silence = base64.b64encode(bytes(4800)).decode("ascii")

        await service._handle_output_audio_delta({"delta": audible})
        await service._handle_output_transcript_delta({"delta": "Sure, "})
        await service._handle_output_audio_delta({"delta": silence})
        await asyncio.sleep(0.05)
        await service._handle_output_audio_delta({"delta": silence})
        await asyncio.sleep(0.15)

        frame_types = [type(f) for f in service.pushed_frames]
        self.assertEqual(frame_types[0], LLMFullResponseStartFrame)
        self.assertIn(TTSStartedFrame, frame_types)
        self.assertIn(TTSAudioRawFrame, frame_types)
        self.assertIn(TTSTextFrame, frame_types)
        self.assertEqual(frame_types[-2:], [TTSStoppedFrame, LLMFullResponseEndFrame])
        self.assertEqual(frame_types.count(LLMFullResponseEndFrame), 1)

    async def test_delegated_function_call_round_trip(self):
        executed = []
        service = make_service(get_last_tool_result=lambda: {"slots": ["09:00"]})
        ws = FakeWebSocket()
        service._websocket = ws

        async def fake_run_calls(calls):
            executed.extend(calls)

        service.run_function_calls = fake_run_calls
        await service._handle_delegation_created(
            {"delegation": {"id": "del_1", "target": "responses", "response_id": "resp_1"}}
        )
        self.assertTrue(service._backend_busy())

        await service._handle_response_event(
            response_event("del_1", {"type": "response.created", "response": {"id": "resp_1"}})
        )
        await service._handle_response_event(
            response_event(
                "del_1",
                {
                    "type": "response.output_item.done",
                    # As OpenAI documents it: output_index and item, no response ID.
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "check_availability",
                        "arguments": '{"date": "2025-01-16"}',
                    },
                },
            )
        )
        await service._handle_response_event(
            response_event(
                "del_1",
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_1",
                        "status": "completed",
                        "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
                    },
                },
            )
        )

        self.assertEqual(executed[0].function_name, "check_availability")
        self.assertEqual(executed[0].arguments, {"date": "2025-01-16"})
        self.assertEqual(
            ws.sent,
            [
                {
                    "type": "response.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": "call_1",
                        "output": json.dumps({"slots": ["09:00"]}),
                    },
                },
                {"type": "response.create"},
            ],
        )
        self.assertEqual(service.recorded_usage[0].total_tokens, 120)
        self.assertIn("del_1", service._active_delegations)

        await service._handle_response_event(
            response_event("del_1", {"type": "response.created", "response": {"id": "resp_2"}})
        )
        await service._handle_response_event(
            response_event(
                "del_1",
                {"type": "response.completed", "response": {"id": "resp_2", "status": "completed"}},
            )
        )
        self.assertFalse(service._backend_busy())
        self.assertTrue(service._awaiting_post_tool_response)
        self.assertEqual(ws.sent[-1], {"type": "response.create"})
        self.assertEqual(len(ws.sent), 2)

    async def test_turn_not_flushed_while_delegation_runs(self):
        service = make_service(post_tool_fallback_secs=0.05)
        service.begin_turn(0.0)
        await service._handle_output_transcript_delta({"delta": "Let me check."})
        await service._handle_delegation_created(
            {"delegation": {"id": "del_1", "target": "responses"}}
        )
        service._schedule_turn_flush(0.01, reason="test")
        await asyncio.sleep(0.1)
        self.assertNotIn(LLMFullResponseEndFrame, [type(f) for f in service.pushed_frames])

        await service._handle_response_event(
            response_event(
                "del_1",
                {"type": "response.completed", "response": {"id": "r", "status": "completed"}},
            )
        )
        await service._handle_output_transcript_delta({"delta": " You're booked."})
        self.assertFalse(service._awaiting_post_tool_response)
        service._maybe_schedule_settle_flush(reason="test_settle")
        await asyncio.sleep(0.15)
        self.assertEqual(
            [type(f) for f in service.pushed_frames].count(LLMFullResponseEndFrame), 1
        )

    async def test_fatal_and_retryable_errors(self):
        service = make_service()
        service._api_session_ready = True
        ws = FakeWebSocket(
            [{"type": "error", "error": {"code": "responses_validation_failed", "message": "bad"}}]
        )
        service._websocket = ws
        await service._receive_task_handler()
        self.assertTrue(service._fatal_error)
        self.assertIn("responses_validation_failed", service.pushed_errors[0])

        service = make_service()
        service._api_session_ready = True
        service._websocket = FakeWebSocket()
        keep = await service._handle_error_event(
            {"error": {"code": "rate_limit_exceeded", "message": "slow down"}}
        )
        self.assertFalse(keep)
        self.assertTrue(service._should_reconnect)
        self.assertFalse(service._fatal_error)

    async def test_expired_session_reconnects_fresh(self):
        service = make_service()
        service._websocket = FakeWebSocket([{"type": "session.closed", "reason": "expired"}])
        reconnecting = []
        service._on_reconnecting = lambda: reconnecting.append(True)

        async def fake_connect(*, emit_error=True):
            service._websocket = FakeWebSocket()
            service._api_session_ready = True
            service._session_ready_event.set()
            return True

        service._connect = fake_connect
        service.set_system_instruction("Be concise.\n--- CONVERSATION HISTORY ---")
        await service._receive_task_handler()
        self.assertEqual(reconnecting, [True])
        self.assertIn("CONVERSATION HISTORY", service._system_instruction)


if __name__ == "__main__":
    unittest.main()
