import asyncio
import base64
import json
import os
import struct
import unittest
from unittest.mock import AsyncMock, patch

import websockets
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    InputAudioRawFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.services.openai.realtime import events as rt_events

from audio_arena.cli import (
    MODEL_ALIASES,
    PIPELINE_CLASSES,
    get_disable_vad_status_messages,
    get_pipeline_class,
    infer_pipeline,
    resolve_model_alias,
)
from audio_arena.pipelines.bland_oatmeal import (
    BLAND_MAX_AUDIO_CHUNK_BYTES,
    BLAND_MAX_INSTRUCTION_CHARS,
    BLAND_OATMEAL_DEFAULT_BASE_URL,
    BLAND_OATMEAL_WIRE_MODEL,
    BLAND_SAMPLE_RATE,
    BlandOatmealLLMService,
    BlandOatmealPipeline,
    _prepare_bland_pcm16,
    build_igw_realtime_url,
    fit_instructions_with_history,
    resolve_bland_connection_config,
)
from benchmarks.conversation_bench.system import (
    system_instruction as conversation_system_instruction,
)


class DummyBenchmark:
    def __init__(self, instruction: str = "You are a helpful caller.", with_tools: bool = True):
        self.system_instruction = instruction
        self.tools_schema = (
            ToolsSchema(
                standard_tools=[
                    FunctionSchema(
                        name="book_appointment",
                        description="Book an appointment",
                        properties={"date": {"type": "string"}},
                        required=["date"],
                    )
                ]
            )
            if with_tools
            else None
        )
        self.turns = [{"input": "Hello there", "golden_text": "Hi!"}]


class FakeWebSocket:
    def __init__(self, messages=None, close_code=1000, close_reason=""):
        self._messages = list(messages or [])
        self.sent: list[dict] = []
        self.close_code = close_code
        self.close_reason = close_reason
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


def make_service(**kwargs) -> BlandOatmealLLMService:
    session_props = kwargs.pop(
        "session_properties",
        rt_events.SessionProperties(
            instructions="You are Dana Reyes calling to reschedule.",
            output_modalities=["audio"],
        ),
    )
    service = BlandOatmealLLMService(
        api_key=kwargs.pop("api_key", "test-bland-key"),
        model=kwargs.pop("model", "bland-oatmeal-1"),
        session_properties=session_props,
        **kwargs,
    )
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


class BlandOatmealCliAndConfigTests(unittest.TestCase):
    def test_aliases_and_pipeline_inference(self):
        for alias in ("bland-oatmeal-1", "oatmeal-1", "oatmeal"):
            with self.subTest(alias=alias):
                self.assertIn(alias, MODEL_ALIASES)
                model, service, pipeline = resolve_model_alias(alias)
                self.assertEqual(model, "bland-oatmeal-1")
                self.assertIsNone(service)
                self.assertEqual(pipeline, "bland-oatmeal")
                self.assertEqual(infer_pipeline(alias), "bland-oatmeal")

        self.assertIn("bland-oatmeal", PIPELINE_CLASSES)
        self.assertIs(get_pipeline_class("bland-oatmeal"), BlandOatmealPipeline)

    def test_disable_vad_is_ignored_for_bland_oatmeal(self):
        messages = get_disable_vad_status_messages(
            disable_vad=True,
            rehydrate=False,
            pipeline_type="bland-oatmeal",
            service=None,
            model="bland-oatmeal-1",
        )
        self.assertEqual(len(messages), 1)
        self.assertIn("Ignored", messages[0])

    def test_create_llm_requires_bland_api_key(self):
        pipeline = BlandOatmealPipeline(DummyBenchmark())
        with (
            patch.dict(os.environ, {}, clear=True),
            self.assertRaisesRegex(EnvironmentError, "BLAND_API_KEY"),
        ):
            pipeline._create_llm(None, "bland-oatmeal-1")

    def test_create_llm_defaults_and_env_overrides(self):
        pipeline = BlandOatmealPipeline(DummyBenchmark())
        # Direct Bland connection remains default even when IGW vars are also set.
        with patch.dict(
            os.environ,
            {
                "BLAND_API_KEY": "sk-bland-test",
                "INTELLIGENCE_GATEWAY_URL": "https://igw.example.com",
                "INTELLIGENCE_GATEWAY_API_KEY": "igk_unused",
            },
            clear=True,
        ):
            llm = pipeline._create_llm(None, "bland-oatmeal-1")
        self.assertIsInstance(llm, BlandOatmealLLMService)
        self.assertEqual(llm.base_url, BLAND_OATMEAL_DEFAULT_BASE_URL)
        self.assertEqual(llm.api_key, "sk-bland-test")
        self.assertNotIn("?model=", llm.base_url)
        self.assertEqual(llm._interruption, 0.0)

        with patch.dict(
            os.environ,
            {
                "BLAND_API_KEY": "sk-bland-test",
                "BLAND_OATMEAL_BASE_URL": "wss://igw.example.com/v1/oatmeal",
                "BLAND_OATMEAL_INTERRUPTION": "0.25",
            },
            clear=True,
        ):
            llm_override = pipeline._create_llm(None, "bland-oatmeal-1")
        self.assertEqual(llm_override.base_url, "wss://igw.example.com/v1/oatmeal")
        self.assertEqual(llm_override.api_key, "sk-bland-test")
        self.assertEqual(llm_override._interruption, 0.25)

    def test_custom_base_url_falls_back_to_igw_api_key(self):
        pipeline = BlandOatmealPipeline(DummyBenchmark())
        with patch.dict(
            os.environ,
            {
                "BLAND_OATMEAL_BASE_URL": "wss://igw.example.com/v1/realtime?model=bland-oatmeal-1&provider=bland",
                "INTELLIGENCE_GATEWAY_API_KEY": "igk_test_key",
            },
            clear=True,
        ):
            llm = pipeline._create_llm(None, "bland-oatmeal-1")
        self.assertEqual(
            llm.base_url,
            "wss://igw.example.com/v1/realtime?model=bland-oatmeal-1&provider=bland",
        )
        self.assertEqual(llm.api_key, "igk_test_key")

        with (
            patch.dict(
                os.environ,
                {"BLAND_OATMEAL_BASE_URL": "wss://igw.example.com/v1/realtime?model=bland-oatmeal-1"},
                clear=True,
            ),
            self.assertRaisesRegex(OSError, "INTELLIGENCE_GATEWAY_API_KEY"),
        ):
            pipeline._create_llm(None, "bland-oatmeal-1")

    def test_igw_realtime_url_construction_and_routing(self):
        cases = [
            ("https://igw.example.com", "wss://igw.example.com/v1/realtime?model=bland-oatmeal-1"),
            ("https://igw.example.com/", "wss://igw.example.com/v1/realtime?model=bland-oatmeal-1"),
            ("http://localhost:8000", "ws://localhost:8000/v1/realtime?model=bland-oatmeal-1"),
            ("wss://igw.example.com/v1", "wss://igw.example.com/v1/realtime?model=bland-oatmeal-1"),
            ("ws://127.0.0.1:9000/v1/realtime", "ws://127.0.0.1:9000/v1/realtime?model=bland-oatmeal-1"),
            (
                "https://igw.example.com/proxy?provider=bland",
                "wss://igw.example.com/proxy/v1/realtime?model=bland-oatmeal-1&provider=bland",
            ),
        ]
        for raw_url, expected in cases:
            with self.subTest(raw_url=raw_url):
                self.assertEqual(build_igw_realtime_url(raw_url, model="oatmeal-1"), expected)

        with self.assertRaises(ValueError):
            build_igw_realtime_url("ftp://igw.example.com")

        pipeline = BlandOatmealPipeline(DummyBenchmark())
        with patch.dict(
            os.environ,
            {
                "INTELLIGENCE_GATEWAY_URL": "https://igw.example.com",
                "INTELLIGENCE_GATEWAY_API_KEY": "igk_live_token",
            },
            clear=True,
        ):
            url, key, mode = resolve_bland_connection_config("bland-oatmeal-1")
            llm = pipeline._create_llm(None, "bland-oatmeal-1")

        self.assertEqual(url, "wss://igw.example.com/v1/realtime?model=bland-oatmeal-1")
        self.assertEqual(key, "igk_live_token")
        self.assertEqual(mode, "intelligence-gateway")
        self.assertEqual(llm.base_url, "wss://igw.example.com/v1/realtime?model=bland-oatmeal-1")
        self.assertEqual(llm.api_key, "igk_live_token")

        with (
            patch.dict(
                os.environ,
                {"INTELLIGENCE_GATEWAY_URL": "https://igw.example.com"},
                clear=True,
            ),
            self.assertRaisesRegex(OSError, "INTELLIGENCE_GATEWAY_API_KEY"),
        ):
            resolve_bland_connection_config("bland-oatmeal-1")

    def test_invalid_interruption_env_raises(self):
        pipeline = BlandOatmealPipeline(DummyBenchmark())
        for bad in ("1.5", "-0.1", "not-a-number"):
            with (
                self.subTest(bad=bad),
                patch.dict(
                    os.environ,
                    {"BLAND_API_KEY": "k", "BLAND_OATMEAL_INTERRUPTION": bad},
                    clear=True,
                ),
                self.assertRaises(ValueError),
            ):
                pipeline._create_llm(None, "bland-oatmeal-1")

    def test_conversation_bench_prompt_capped_to_20k_chars(self):
        self.assertGreater(len(conversation_system_instruction), BLAND_MAX_INSTRUCTION_CHARS)
        benchmark = DummyBenchmark(instruction=conversation_system_instruction)
        pipeline = BlandOatmealPipeline(benchmark)
        with patch.dict(os.environ, {"BLAND_API_KEY": "k"}, clear=True):
            llm = pipeline._create_llm(None, "bland-oatmeal-1")
        payload = llm._build_session_update_payload()
        self.assertEqual(len(payload["session"]["instructions"]), BLAND_MAX_INSTRUCTION_CHARS)

    def test_history_budgeting_preserves_tool_and_recent_turns_within_20k(self):
        history = [
            {
                "user": f"Turn {i} request",
                "assistant": f"Turn {i} reply",
                **({"tool_calls": [{"name": "book", "args": {"id": i}}]} if i == 1 else {}),
            }
            for i in range(40)
        ]
        fitted = fit_instructions_with_history(
            "X" * 30_000,
            history,
            max_chars=BLAND_MAX_INSTRUCTION_CHARS,
        )
        self.assertLessEqual(len(fitted), BLAND_MAX_INSTRUCTION_CHARS)
        self.assertIn("[Tool call: book", fitted)
        self.assertIn("Turn 39 request", fitted)
        self.assertLess(fitted.index("Turn 1 request"), fitted.index("Turn 39 request"))


class BlandOatmealAudioHelperTests(unittest.TestCase):
    def test_resample_16khz_and_48khz_to_24khz_whole_samples(self):
        pcm_16k = struct.pack("<160h", *[1000] * 160)  # 10 ms at 16 kHz
        out_from_16k = _prepare_bland_pcm16(pcm_16k, sample_rate=16000, num_channels=1)
        self.assertEqual(len(out_from_16k) % 2, 0)
        self.assertEqual(len(out_from_16k) // 2, 240)  # 10 ms at 24 kHz

        pcm_48k = struct.pack("<480h", *[2000] * 480)  # 10 ms at 48 kHz
        out_from_48k = _prepare_bland_pcm16(pcm_48k, sample_rate=48000, num_channels=1)
        self.assertEqual(len(out_from_48k) % 2, 0)
        self.assertEqual(len(out_from_48k) // 2, 240)

    def test_stereo_downmix_and_odd_byte_trimming(self):
        stereo = struct.pack("<4h", 1000, 3000, -1000, -3000)
        mono = _prepare_bland_pcm16(stereo, sample_rate=BLAND_SAMPLE_RATE, num_channels=2)
        self.assertEqual(struct.unpack("<2h", mono), (2000, -2000))

        odd_bytes = struct.pack("<2h", 100, 200) + b"\x01"
        aligned = _prepare_bland_pcm16(odd_bytes, sample_rate=BLAND_SAMPLE_RATE, num_channels=1)
        self.assertEqual(len(aligned), 4)


class BlandOatmealProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_session_update_schema_omits_tools_and_sends_once(self):
        service = make_service(interruption=0.2)
        ws = FakeWebSocket()
        service._websocket = ws

        await service._update_settings()
        await service._update_settings()  # Duplicate call must be ignored

        self.assertEqual(len(ws.sent), 1)
        msg = ws.sent[0]
        self.assertEqual(msg["type"], "session.update")
        session = msg["session"]
        self.assertEqual(session["model"], BLAND_OATMEAL_WIRE_MODEL)
        self.assertEqual(session["output_modalities"], ["audio"])
        self.assertEqual(session["audio"]["input"]["format"], {"type": "audio/pcm", "rate": 24000})
        self.assertEqual(
            session["audio"]["output"],
            {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "default"},
        )
        self.assertEqual(session["bland"], {"interruption": 0.2})
        self.assertNotIn("tools", session)
        self.assertNotIn("tool_choice", session)
        self.assertNotIn("turn_detection", session["audio"]["input"])

    async def test_audio_gated_until_session_updated_and_chunked_under_limit(self):
        service = make_service()
        ws = FakeWebSocket()
        service._websocket = ws

        frame_small = InputAudioRawFrame(
            audio=b"\x01\x00" * 480,
            sample_rate=BLAND_SAMPLE_RATE,
            num_channels=1,
        )
        # Before session.updated, audio must not be sent.
        await service._send_user_audio(frame_small)
        self.assertEqual(ws.sent, [])

        # Once session is ready, audio is sent and oversized frames are split.
        service._api_session_ready = True
        big_pcm = b"\x02\x00" * (BLAND_MAX_AUDIO_CHUNK_BYTES // 2 + 100)
        frame_big = InputAudioRawFrame(
            audio=big_pcm,
            sample_rate=BLAND_SAMPLE_RATE,
            num_channels=1,
        )
        await service._send_user_audio(frame_big)
        self.assertEqual(len(ws.sent), 2)
        self.assertTrue(all(m["type"] == "input_audio_buffer.append" for m in ws.sent))
        reconstructed = b"".join(base64.b64decode(m["audio"]) for m in ws.sent)
        self.assertEqual(reconstructed, big_pcm)

    async def test_unsupported_client_events_are_dropped(self):
        service = make_service()
        ws = FakeWebSocket()
        service._websocket = ws

        await service.send_client_event(rt_events.ResponseCreateEvent())
        await service.send_client_event(rt_events.InputAudioBufferCommitEvent())
        await service.send_client_event(
            rt_events.ConversationItemCreateEvent(
                item=rt_events.ConversationItem(
                    type="message",
                    role="user",
                    content=[rt_events.ItemContent(type="input_text", text="hi")],
                )
            )
        )
        await service._create_response()
        await service._handle_user_stopped_speaking(None)

        self.assertEqual(ws.sent, [])

    async def test_receive_loop_handles_full_caller_turn_and_usage(self):
        audio_chunk = b"\x10\x00" * 240
        events = [
            {"type": "session.created", "session": {"id": "sess_1", "expires_at": 1765356000}},
            {
                "type": "session.updated",
                "session": {
                    "model": "oatmeal",
                    "audio": {"output": {"voice": "default"}},
                    "bland": {"interruption": 0.0},
                },
            },
            {"type": "input_audio_buffer.speech_started", "audio_start_ms": 100, "item_id": "item_u1"},
            {"type": "input_audio_buffer.speech_stopped", "audio_end_ms": 900},
            {"type": "input_audio_buffer.committed", "item_id": "item_u1"},
            {"type": "response.created", "response": {"id": "resp_1"}},
            {
                "type": "response.output_audio.delta",
                "response_id": "resp_1",
                "item_id": "item_a1",
                "content_index": 0,
                "delta": base64.b64encode(audio_chunk).decode("ascii"),
            },
            {
                "type": "response.output_audio_transcript.delta",
                "response_id": "resp_1",
                "item_id": "item_a1",
                "delta": "Hi, I need to move my appointment.",
            },
            {"type": "response.output_audio.done", "response_id": "resp_1", "item_id": "item_a1"},
            {
                "type": "response.output_audio_transcript.done",
                "response_id": "resp_1",
                "item_id": "item_a1",
                "transcript": "Hi, I need to move my appointment.",
            },
            {
                "type": "response.done",
                "response": {
                    "id": "resp_1",
                    "object": "realtime.response",
                    "status": "completed",
                    "status_details": None,
                    "output": [],
                    "usage": {"total_tokens": 98, "input_tokens": 42, "output_tokens": 56},
                },
            },
        ]
        service = make_service()
        ws = FakeWebSocket(messages=events, close_code=1000)
        service._websocket = ws

        await service._receive_task_handler()

        self.assertTrue(service._api_session_ready)
        self.assertEqual(len(ws.sent), 1)
        self.assertEqual(ws.sent[0]["type"], "session.update")

        frame_types = [type(f) for f in service.pushed_frames]
        self.assertIn(LLMFullResponseStartFrame, frame_types)
        self.assertIn(TTSStartedFrame, frame_types)
        self.assertIn(TTSAudioRawFrame, frame_types)
        self.assertIn(TTSTextFrame, frame_types)
        self.assertEqual(frame_types.count(TTSStoppedFrame), 1)
        self.assertIn(LLMFullResponseEndFrame, frame_types)
        self.assertNotIn(InterruptionFrame, frame_types)

        tts_texts = [f.text for f in service.pushed_frames if isinstance(f, TTSTextFrame)]
        self.assertEqual(tts_texts, ["Hi, I need to move my appointment."])

        self.assertEqual(len(service.recorded_usage), 1)
        self.assertEqual(service.recorded_usage[0].prompt_tokens, 42)
        self.assertEqual(service.recorded_usage[0].completion_tokens, 56)
        self.assertEqual(service.recorded_usage[0].total_tokens, 98)
        service.start_ttfb_metrics.assert_awaited_once()
        service.stop_ttfb_metrics.assert_awaited_once()

    async def test_transcript_done_fallback_when_no_deltas_received(self):
        events = [
            {"type": "response.created", "response": {"id": "resp_2"}},
            {
                "type": "response.output_audio_transcript.done",
                "response_id": "resp_2",
                "transcript": "Thursday afternoon works.",
            },
            {
                "type": "response.done",
                "response": {"id": "resp_2", "status": "completed", "output": []},
            },
        ]
        service = make_service()
        service._websocket = FakeWebSocket(messages=events, close_code=1000)

        await service._receive_task_handler()

        tts_texts = [f.text for f in service.pushed_frames if isinstance(f, TTSTextFrame)]
        self.assertEqual(tts_texts, ["Thursday afternoon works."])

    async def test_session_expired_reconnects_even_on_close_1000(self):
        events = [
            {
                "type": "error",
                "error": {
                    "type": "session_error",
                    "code": "session_expired",
                    "message": "Session reached 10 minutes.",
                },
            }
        ]
        service = make_service()
        service._websocket = FakeWebSocket(messages=events, close_code=1000)
        service._reconnect_on_disconnect = AsyncMock()

        await service._receive_task_handler()

        service._reconnect_on_disconnect.assert_awaited_once()
        self.assertEqual(service.pushed_errors, [])

    async def test_non_fatal_event_error_keeps_session_open(self):
        events = [
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "code": "unsupported_event",
                    "message": "response.create is not supported.",
                },
            },
            {
                "type": "session.updated",
                "session": {"model": "oatmeal", "audio": {"output": {"voice": "default"}}},
            },
        ]
        service = make_service()
        service._websocket = FakeWebSocket(messages=events, close_code=1000)
        service._reconnect_on_disconnect = AsyncMock()

        await service._receive_task_handler()

        self.assertTrue(service._api_session_ready)
        self.assertEqual(service.pushed_errors, [])
        service._reconnect_on_disconnect.assert_not_awaited()

    async def test_fatal_auth_error_does_not_reconnect(self):
        events = [
            {
                "type": "error",
                "error": {
                    "type": "authentication_error",
                    "code": "auth_failed",
                    "message": "Invalid or restricted API key.",
                },
            }
        ]
        service = make_service()
        service._websocket = FakeWebSocket(messages=events, close_code=1008, close_reason="AUTH_FAILED")
        service._reconnect_on_disconnect = AsyncMock()

        await service._receive_task_handler()

        service._reconnect_on_disconnect.assert_not_awaited()
        self.assertEqual(len(service.pushed_errors), 1)
        self.assertIn("auth_failed", service.pushed_errors[0])

    async def test_rate_limited_close_1008_triggers_reconnect_with_backoff(self):
        service = make_service()
        service._websocket = FakeWebSocket(
            messages=[],
            close_code=1008,
            close_reason="RATE_LIMITED: message rate exceeded",
        )
        service._reconnect_on_disconnect = AsyncMock()

        await service._handle_ws_close()

        self.assertEqual(service._reconnect_backoff_secs, 5.0)
        service._reconnect_on_disconnect.assert_awaited_once()

    async def test_loopback_websocket_handshake_and_audio_roundtrip(self):
        received_headers = {}
        received_path = []
        client_messages = []
        audio_reply = b"\x05\x00" * 240

        async def fake_bland_server(ws):
            received_headers["authorization"] = ws.request.headers.get("Authorization")
            received_path.append(ws.request.path)
            await ws.send(
                json.dumps(
                    {
                        "type": "session.created",
                        "event_id": "evt_1",
                        "session": {"id": "sess_local", "expires_at": 1765356000},
                    }
                )
            )
            async for raw in ws:
                msg = json.loads(raw)
                client_messages.append(msg)
                if msg["type"] == "session.update":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "session.updated",
                                "event_id": "evt_2",
                                "session": {
                                    "model": "oatmeal",
                                    "output_modalities": ["audio"],
                                    "instructions": msg["session"]["instructions"],
                                    "audio": {
                                        "input": {"format": {"type": "audio/pcm", "rate": 24000}},
                                        "output": {
                                            "format": {"type": "audio/pcm", "rate": 24000},
                                            "voice": "default",
                                        },
                                    },
                                    "tools": [],
                                    "tool_choice": "none",
                                    "bland": msg["session"]["bland"],
                                },
                            }
                        )
                    )
                elif msg["type"] == "input_audio_buffer.append":
                    await ws.send(
                        json.dumps({"type": "response.created", "response": {"id": "resp_local"}})
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio.delta",
                                "response_id": "resp_local",
                                "item_id": "item_local",
                                "content_index": 0,
                                "delta": base64.b64encode(audio_reply).decode("ascii"),
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "response_id": "resp_local",
                                "item_id": "item_local",
                                "delta": "Hello from Oatmeal.",
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio.done",
                                "response_id": "resp_local",
                                "item_id": "item_local",
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.done",
                                "response": {
                                    "id": "resp_local",
                                    "status": "completed",
                                    "output": [],
                                    "usage": {"total_tokens": 12, "input_tokens": 4, "output_tokens": 8},
                                },
                            }
                        )
                    )
                    break

        async with websockets.serve(fake_bland_server, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            service = make_service(
                api_key="bland-live-secret",
                base_url=f"ws://127.0.0.1:{port}/v1/oatmeal",
            )
            service.create_task = lambda coro: asyncio.create_task(coro)
            service.cancel_task = AsyncMock()
            service.stop_all_metrics = AsyncMock()

            await service._connect()
            ready = await service.wait_for_session_ready(timeout=5.0)
            self.assertTrue(ready)

            await service._send_user_audio(
                InputAudioRawFrame(
                    audio=b"\x01\x00" * 480,
                    sample_rate=24000,
                    num_channels=1,
                )
            )
            await asyncio.wait_for(service._receive_task, timeout=5.0)
            await service._disconnect()

        self.assertEqual(received_headers["authorization"], "Bearer bland-live-secret")
        self.assertEqual(received_path, ["/v1/oatmeal"])
        self.assertEqual([m["type"] for m in client_messages], ["session.update", "input_audio_buffer.append"])
        self.assertEqual(
            [f.text for f in service.pushed_frames if isinstance(f, TTSTextFrame)],
            ["Hello from Oatmeal."],
        )
        audio_frames = [f for f in service.pushed_frames if isinstance(f, TTSAudioRawFrame)]
        self.assertEqual(len(audio_frames), 1)
        self.assertEqual(audio_frames[0].audio, audio_reply)
        self.assertEqual(audio_frames[0].sample_rate, 24000)


if __name__ == "__main__":
    unittest.main()
