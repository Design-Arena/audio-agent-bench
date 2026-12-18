import asyncio
import base64
import json
import math
import os
import struct
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import websockets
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
    UserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from audio_arena.cli import (
    MODEL_ALIASES,
    PIPELINE_CLASSES,
    finalize_rehydrated_run_artifacts,
    get_disable_vad_status_messages,
    get_pipeline_class,
    infer_pipeline,
    resolve_model_alias,
)
from audio_arena.pipelines import meta_realtime
from audio_arena.pipelines.gemini_live_interactions import GeminiLiveInteractionsTurnGate
from audio_arena.pipelines.meta_realtime import (
    META_INPUT_CHUNK_BYTES,
    META_ITEM_TOKEN_BUDGET,
    META_PRESEEDED_HISTORY_TOKEN_BUDGET,
    META_REALTIME_DEFAULT_DELEGATION_MODEL,
    META_REALTIME_DEFAULT_URL,
    META_REALTIME_VOICE_MODEL,
    META_SAMPLE_RATE,
    TURN_DETECTION_MANUAL,
    TURN_DETECTION_NATIVE_VAD,
    MetaRealtimeLLMService,
    MetaRealtimePipeline,
    build_tool_output_text,
    client_event,
    estimate_tokens,
    history_entry_to_preseeded_items,
    plan_session_history,
    resolve_meta_api_key,
    resolve_meta_delegation_model,
    resolve_meta_realtime_url,
    resolve_meta_reasoning_effort,
    resolve_meta_turn_detection,
    resolve_meta_voice,
)
from audio_arena.pipelines.realtime import TurnGate

TOOLS = [
    {
        "type": "function",
        "name": "lookup_weather",
        "description": "Look up the weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }
]


def make_sine_pcm16(
    *, sample_rate: int = 24000, duration_secs: float = 0.02, freq_hz: float = 440.0
) -> bytes:
    n = int(sample_rate * duration_secs)
    return struct.pack(
        f"<{n}h",
        *(int(12000 * math.sin(2 * math.pi * freq_hz * i / sample_rate)) for i in range(n)),
    )


def server_event(event_type: str, **fields) -> dict:
    return {
        "event_id": f"evt-{event_type}",
        "type": event_type,
        "message": {"type": event_type, **fields},
    }


SESSION_CREATED = server_event(
    "session.created",
    session={
        "audio": {"output": {"voice": "jade"}},
        "delegation": {"type": "RESPONSES", "responses": {"model": "muse-ember-1.1"}},
    },
)


class FakeWebSocket:
    """Scripted server side of the socket.

    Events given up front are delivered in order. With ``hold_open`` the
    socket then stays open until ``feed()`` / ``end()`` are called.
    """

    def __init__(self, messages=None, *, close_code=1000, close_reason="", hold_open=False):
        self._queue: asyncio.Queue = asyncio.Queue()
        for message in messages or []:
            self._queue.put_nowait(json.dumps(message))
        self.sent: list[dict] = []
        self.close_code = close_code if not hold_open else None
        self.close_reason = close_reason
        self.closed = False
        if not hold_open:
            self._queue.put_nowait(None)

    def feed(self, event: dict) -> None:
        self._queue.put_nowait(json.dumps(event))

    def end(self, code: int | None = 1000, reason: str = "") -> None:
        self.close_code = code
        self.close_reason = reason
        self._queue.put_nowait(None)

    async def send(self, payload: str):
        self.sent.append(json.loads(payload))

    async def close(self):
        self.closed = True
        self._queue.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        return item

    def sent_types(self) -> list[str]:
        return [event.get("type", "<handshake>") for event in self.sent]

    def sent_of(self, event_type: str) -> list[dict]:
        return [event for event in self.sent if event.get("type") == event_type]


def make_service(**kwargs) -> MetaRealtimeLLMService:
    service = MetaRealtimeLLMService(
        api_key=kwargs.pop("api_key", "LLM_123_secret"),
        system_instruction=kwargs.pop("system_instruction", "Be concise."),
        tools_payload=kwargs.pop("tools_payload", TOOLS),
        handshake_timeout_secs=kwargs.pop("handshake_timeout_secs", 0.5),
        response_settle_secs=kwargs.pop("response_settle_secs", 0.02),
        response_stall_timeout_secs=kwargs.pop("response_stall_timeout_secs", 5.0),
        delegation_stall_timeout_secs=kwargs.pop("delegation_stall_timeout_secs", 5.0),
        post_delegation_reply_timeout_secs=kwargs.pop("post_delegation_reply_timeout_secs", 5.0),
        speech_grace_secs=kwargs.pop("speech_grace_secs", 0.05),
        reconnect_base_backoff_secs=kwargs.pop("reconnect_base_backoff_secs", 0.01),
        **kwargs,
    )
    service.set_context(LLMContext([{"role": "system", "content": "Be concise."}]))
    service.pushed_frames = []
    service.pushed_errors = []
    service.recorded_usage = []

    async def capture_frame(frame, direction=None):
        service.pushed_frames.append(frame)

    async def capture_error(error_msg="", exception=None, fatal=False):
        service.pushed_errors.append((error_msg, fatal))

    async def capture_usage(tokens):
        service.recorded_usage.append(tokens)

    service.push_frame = capture_frame
    service.push_error = capture_error
    service.start_llm_usage_metrics = capture_usage
    service.start_ttfb_metrics = AsyncMock()
    service.stop_ttfb_metrics = AsyncMock()
    service.start_processing_metrics = AsyncMock()
    service.stop_processing_metrics = AsyncMock()
    service.create_task = lambda coro, **kw: asyncio.create_task(coro)

    async def cancel_task(task, timeout=None):
        task.cancel()

    service.cancel_task = cancel_task
    return service


def make_ready_service(**kwargs) -> tuple[MetaRealtimeLLMService, FakeWebSocket]:
    """A service whose session is already open on a fake socket."""
    service = make_service(**kwargs)
    ws = FakeWebSocket(hold_open=True)
    service._websocket = ws
    service._session_ready = True
    service._session_ready_event.set()
    return service, ws


async def dispatch(service, event_type: str, **fields) -> None:
    await service._dispatch_event(event_type, fields, session_ready=True)


def frame_types(service) -> list[type]:
    return [type(frame) for frame in service.pushed_frames]


def turn_ended(service) -> bool:
    # Either frame makes the transcript processor flush, which ends the turn.
    return any(
        isinstance(frame, (TTSStoppedFrame, LLMFullResponseEndFrame))
        for frame in service.pushed_frames
    )


class DummyBenchmark:
    system_instruction = "You are the front desk for a clinic."
    tools_schema = ToolsSchema(
        standard_tools=[
            FunctionSchema(
                name="lookup_weather",
                description="Look up the weather for a city.",
                properties={"city": {"type": "string"}},
                required=["city"],
            )
        ]
    )
    turns = [{"input": "What's the weather in Paris?"}]


# ---------------------------------------------------------------------------
# CLI registration and environment resolution
# ---------------------------------------------------------------------------


class MetaRealtimeCliAndConfigTests(unittest.TestCase):
    def test_model_alias_selects_the_pipeline(self):
        for alias in ("muse-realtime-voice-1.0", "muse-realtime-voice"):
            self.assertIn(alias, MODEL_ALIASES)
            model, service, pipeline = resolve_model_alias(alias)
            self.assertEqual(model, META_REALTIME_VOICE_MODEL)
            self.assertIsNone(service)
            self.assertEqual(pipeline, "meta-realtime")

    def test_pipeline_inference_wins_over_generic_realtime(self):
        self.assertEqual(infer_pipeline("muse-realtime-voice-1.0"), "meta-realtime")
        self.assertEqual(infer_pipeline("Muse-Realtime-Voice-1.1"), "meta-realtime")
        # Neighbouring families keep their pipelines.
        self.assertEqual(infer_pipeline("gpt-realtime"), "realtime")
        self.assertEqual(infer_pipeline("grok-realtime"), "grok-realtime")

    def test_pipeline_class_is_registered_and_needs_no_service(self):
        self.assertIn("meta-realtime", PIPELINE_CLASSES)
        self.assertIs(get_pipeline_class("meta-realtime"), MetaRealtimePipeline)
        self.assertFalse(MetaRealtimePipeline.requires_service)

    def test_disable_vad_message(self):
        messages = get_disable_vad_status_messages(
            disable_vad=True,
            rehydrate=False,
            pipeline_type="meta-realtime",
            service=None,
            model=META_REALTIME_VOICE_MODEL,
        )
        self.assertTrue(messages)
        self.assertIn("manual endpointing", messages[0])
        self.assertEqual(
            get_disable_vad_status_messages(
                disable_vad=False,
                rehydrate=False,
                pipeline_type="meta-realtime",
                service=None,
                model=META_REALTIME_VOICE_MODEL,
            ),
            [],
        )

    def test_api_key_resolution(self):
        with patch.dict(os.environ, {"META_API_KEY": "meta-key", "MODEL_API_KEY": "model-key"}, clear=True):
            self.assertEqual(resolve_meta_api_key(), "meta-key")
        with patch.dict(os.environ, {"MODEL_API_KEY": "model-key"}, clear=True):
            self.assertEqual(resolve_meta_api_key(), "model-key")
        with patch.dict(os.environ, {"META_API_KEY": "Bearer LLM_1_abc"}, clear=True):
            self.assertEqual(resolve_meta_api_key(), "LLM_1_abc")
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(OSError) as ctx:
                resolve_meta_api_key()
            self.assertIn("META_API_KEY", str(ctx.exception))

    def test_url_voice_and_delegation_model_resolution(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_meta_realtime_url(), META_REALTIME_DEFAULT_URL)
            self.assertEqual(META_REALTIME_DEFAULT_URL, "wss://api.meta.ai/v1/voice/realtime")
            self.assertIsNone(resolve_meta_voice())
            self.assertEqual(resolve_meta_delegation_model(), "muse-ember-1.1")
            self.assertEqual(META_REALTIME_DEFAULT_DELEGATION_MODEL, "muse-ember-1.1")
            self.assertIsNone(resolve_meta_reasoning_effort())
        env = {
            "META_REALTIME_URL": "wss://gateway.test/v1/voice/realtime",
            "META_REALTIME_VOICE": "opal",
            "META_REALTIME_DELEGATION_MODEL": "muse-spark-1.3",
            "META_REALTIME_DELEGATION_REASONING_EFFORT": "XHigh",
        }
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(resolve_meta_realtime_url(), "wss://gateway.test/v1/voice/realtime")
            self.assertEqual(resolve_meta_voice(), "opal")
            self.assertEqual(resolve_meta_delegation_model(), "muse-spark-1.3")
            self.assertEqual(resolve_meta_reasoning_effort(), "xhigh")

    def test_reasoning_effort_rejects_unknown_values(self):
        for effort in ("low", "medium", "high", "xhigh", "max"):
            with patch.dict(os.environ, {"META_REALTIME_DELEGATION_REASONING_EFFORT": effort}, clear=True):
                self.assertEqual(resolve_meta_reasoning_effort(), effort)
        with patch.dict(os.environ, {"META_REALTIME_DELEGATION_REASONING_EFFORT": "minimal"}, clear=True):
            with self.assertRaises(ValueError):
                resolve_meta_reasoning_effort()

    def test_turn_detection_resolution(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_meta_turn_detection(), (TURN_DETECTION_MANUAL, None))
            self.assertEqual(resolve_meta_turn_detection(disable_vad=True), (TURN_DETECTION_MANUAL, None))
        with patch.dict(os.environ, {"META_REALTIME_TURN_DETECTION": "native_vad"}, clear=True):
            self.assertEqual(resolve_meta_turn_detection(), (TURN_DETECTION_NATIVE_VAD, None))
            # --disable-vad always means manual endpointing.
            self.assertEqual(resolve_meta_turn_detection(disable_vad=True), (TURN_DETECTION_MANUAL, None))
        env = {"META_REALTIME_TURN_DETECTION": "native-vad", "META_REALTIME_ENDPOINTING_DELAY_MS": "800"}
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(resolve_meta_turn_detection(), (TURN_DETECTION_NATIVE_VAD, 800))
        for delay in (200, 400, 600, 800, 1000):
            env = {"META_REALTIME_TURN_DETECTION": "native_vad", "META_REALTIME_ENDPOINTING_DELAY_MS": str(delay)}
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(resolve_meta_turn_detection()[1], delay)
        # Meta's guide lists 200-1000 only.
        for bad in ("1500", "500", "fast"):
            env = {"META_REALTIME_TURN_DETECTION": "native_vad", "META_REALTIME_ENDPOINTING_DELAY_MS": bad}
            with patch.dict(os.environ, env, clear=True):
                with self.assertRaises(ValueError):
                    resolve_meta_turn_detection()
        with patch.dict(os.environ, {"META_REALTIME_TURN_DETECTION": "semantic"}, clear=True):
            with self.assertRaises(ValueError):
                resolve_meta_turn_detection()

    def test_pipeline_builds_service_from_benchmark_and_env(self):
        env = {
            "MODEL_API_KEY": "Bearer LLM_9_fallback",
            "META_REALTIME_DELEGATION_MODEL": "muse-spark-1.3",
            "META_REALTIME_DELEGATION_REASONING_EFFORT": "low",
            "META_REALTIME_VOICE": "opal",
        }
        with patch.dict(os.environ, env, clear=True):
            pipeline = MetaRealtimePipeline(DummyBenchmark())
            llm = pipeline._create_llm(None, META_REALTIME_VOICE_MODEL)
        self.assertIsInstance(llm, MetaRealtimeLLMService)
        self.assertEqual(llm.delegation_model, "muse-spark-1.3")
        self.assertTrue(llm.manual_endpointing)
        payload = llm.build_handshake_payload()
        self.assertEqual(payload["authorization"], {"access_token": "LLM_9_fallback"})
        responses = payload["session"]["delegation"]["responses"]
        self.assertEqual(responses["model"], "muse-spark-1.3")
        self.assertEqual(responses["reasoning"], {"effort": "low"})
        self.assertEqual(responses["instructions"], DummyBenchmark.system_instruction)
        self.assertEqual(
            responses["tools"],
            [
                {
                    "type": "function",
                    "name": "lookup_weather",
                    "description": "Look up the weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                }
            ],
        )
        self.assertEqual(payload["session"]["audio"]["output"]["voice"], "opal")

    def test_pipeline_without_key_fails_before_connecting(self):
        with patch.dict(os.environ, {}, clear=True):
            pipeline = MetaRealtimePipeline(DummyBenchmark())
            with self.assertRaises(OSError):
                pipeline._create_llm(None, META_REALTIME_VOICE_MODEL)


# ---------------------------------------------------------------------------
# Handshake
# ---------------------------------------------------------------------------


class MetaRealtimeHandshakeTests(unittest.IsolatedAsyncioTestCase):
    async def test_handshake_payload_defaults(self):
        service = make_service(api_key="Bearer LLM_123_secret", system_instruction="Front desk.")
        payload = service.build_handshake_payload()

        self.assertEqual(set(payload), {"model", "authorization", "session"})
        self.assertEqual(payload["model"], "muse-realtime-voice-1.0")
        # The bare key: no "Bearer " prefix.
        self.assertEqual(payload["authorization"], {"access_token": "LLM_123_secret"})

        session = payload["session"]
        self.assertEqual(session["instructions"], "Front desk.")
        audio = session["audio"]
        self.assertEqual(audio["input"]["format"], {"type": "audio/pcm", "rate": 24000})
        self.assertEqual(audio["output"]["format"], {"type": "audio/pcm", "rate": 24000})
        self.assertEqual(
            audio["input"]["turn_detection"],
            {"create_response": True, "vad_settings": {"type": "manual_endpointing"}},
        )
        # Unset voice: leave the field out so the server default applies.
        self.assertNotIn("voice", audio["output"])

        delegation = session["delegation"]
        self.assertEqual(delegation["type"], "RESPONSES")
        responses = delegation["responses"]
        self.assertEqual(responses["model"], "muse-ember-1.1")
        self.assertEqual(responses["instructions"], "Front desk.")
        self.assertEqual(responses["tools"], TOOLS)
        self.assertNotIn("reasoning", responses)
        self.assertNotIn("preseeded_history", session)
        self.assertNotIn("delegation_instructions", session)

    async def test_handshake_payload_options(self):
        history = [{"role": "user", "text": "Hi"}, {"role": "assistant", "text": "Hello!"}]
        service = make_service(
            voice="opal",
            turn_detection=TURN_DETECTION_NATIVE_VAD,
            endpointing_delay_ms=600,
            reasoning_effort="high",
            delegation_model="muse-spark-1.3",
            preseeded_history=history,
        )
        session = service.build_handshake_payload()["session"]
        self.assertEqual(session["audio"]["output"]["voice"], "opal")
        self.assertEqual(
            session["audio"]["input"]["turn_detection"],
            {
                "create_response": True,
                "vad_settings": {"type": "native_vad", "endpointing_delay_ms": 600},
            },
        )
        self.assertEqual(session["delegation"]["responses"]["model"], "muse-spark-1.3")
        self.assertEqual(session["delegation"]["responses"]["reasoning"], {"effort": "high"})
        self.assertEqual(session["preseeded_history"], history)

    async def test_constructor_rejects_unsupported_endpointing_delay(self):
        with self.assertRaises(ValueError):
            make_service(turn_detection=TURN_DETECTION_NATIVE_VAD, endpointing_delay_ms=1500)

    async def test_open_session_sends_handshake_first_without_auth_header(self):
        service = make_service()
        ws = FakeWebSocket([SESSION_CREATED], hold_open=True)
        connect = AsyncMock(return_value=ws)
        with patch.object(meta_realtime.websockets, "connect", connect):
            opened = await service._open_session()
        try:
            self.assertTrue(opened)
            self.assertTrue(await service.wait_for_session_ready(timeout=0.1))
            # The key travels in the handshake, never in a header.
            args, kwargs = connect.call_args
            self.assertNotIn("additional_headers", kwargs)
            self.assertNotIn("extra_headers", kwargs)
            self.assertIsNone(kwargs.get("max_size"))
            url = args[0]
            self.assertTrue(url.startswith("wss://api.meta.ai/v1/voice/realtime?session_id="))
            self.assertIn(service.session_tag, url)
            self.assertNotIn("LLM_123_secret", url)

            self.assertEqual(ws.sent[0], service.build_handshake_payload())
            self.assertNotIn("type", ws.sent[0])
            self.assertNotIn("session.update", ws.sent_types())
            self.assertEqual(service.get_run_settings()["voice_reported_by_server"], "jade")
            self.assertEqual(
                service.get_run_settings()["delegation"]["model_reported_by_server"],
                "muse-ember-1.1",
            )
        finally:
            await service._disconnect()

    async def test_audio_is_not_sent_before_session_created(self):
        service = make_service()
        ws = FakeWebSocket(hold_open=True)
        service._websocket = ws
        await service._handle_input_audio(
            InputAudioRawFrame(audio=make_sine_pcm16(duration_secs=0.1), sample_rate=24000, num_channels=1)
        )
        self.assertEqual(ws.sent, [])


# ---------------------------------------------------------------------------
# Client events: envelope, audio pacing and commit
# ---------------------------------------------------------------------------


class MetaRealtimeInputTests(unittest.IsolatedAsyncioTestCase):
    def assert_envelope(self, event: dict) -> None:
        self.assertEqual(set(event), {"event_id", "type", "message"})
        self.assertTrue(event["event_id"])
        self.assertEqual(event["message"]["type"], event["type"])

    async def test_client_event_envelope(self):
        event = client_event("input_audio_buffer.append", audio="AAAA")
        self.assert_envelope(event)
        self.assertEqual(event["message"], {"type": "input_audio_buffer.append", "audio": "AAAA"})
        self.assertNotEqual(event["event_id"], client_event("input_audio_buffer.commit")["event_id"])

    async def test_every_client_event_uses_the_envelope(self):
        service, ws = make_ready_service()
        service.run_function_calls = AsyncMock()
        service.register_function(None, AsyncMock())

        async def resolve_tool(calls):
            for call in calls:
                service._pending_tool_futures[call.tool_call_id].set_result({"ok": True})

        service.run_function_calls = resolve_tool

        service.begin_turn(time.monotonic())
        await service._handle_input_audio(
            InputAudioRawFrame(audio=make_sine_pcm16(duration_secs=0.1), sample_rate=24000, num_channels=1)
        )
        await dispatch(service, "input_audio_buffer.speech_started")
        await service._handle_user_stopped_speaking()
        await dispatch(
            service, "delegation.tool_call", delegation_id="dlg_1", call_id="call_1",
            name="lookup_weather", arguments='{"city": "Paris"}',
        )
        await dispatch(service, "delegation.response.done", delegation_id="dlg_1", status="completed")
        service._cancel_flush_task()

        self.assertEqual(
            sorted(set(ws.sent_types())),
            [
                "delegation.item.create",
                "delegation.response.create",
                "input_audio_buffer.append",
                "input_audio_buffer.commit",
            ],
        )
        for event in ws.sent:
            self.assert_envelope(event)
        event_ids = [event["event_id"] for event in ws.sent]
        self.assertEqual(len(event_ids), len(set(event_ids)))

    async def test_audio_is_resampled_to_24k_and_sent_in_40ms_chunks(self):
        service, ws = make_ready_service()
        # Five 20 ms frames at 16 kHz, as the paced input transport delivers them.
        for _ in range(5):
            await service._handle_input_audio(
                InputAudioRawFrame(
                    audio=make_sine_pcm16(sample_rate=16000, duration_secs=0.02),
                    sample_rate=16000,
                    num_channels=1,
                )
            )
        appends = ws.sent_of("input_audio_buffer.append")
        self.assertEqual(len(appends), 2)
        for event in appends:
            pcm = base64.b64decode(event["message"]["audio"])
            self.assertEqual(len(pcm), META_INPUT_CHUNK_BYTES)
            self.assertEqual(len(pcm), META_SAMPLE_RATE * 2 * 40 // 1000)
        # The fifth frame (20 ms) waits in the buffer for the next one.
        self.assertEqual(len(service._input_pcm_buf), META_INPUT_CHUNK_BYTES // 2)

    async def test_stereo_input_is_downmixed(self):
        service, ws = make_ready_service()
        mono = make_sine_pcm16(duration_secs=0.04)
        stereo = b"".join(mono[i : i + 2] * 2 for i in range(0, len(mono), 2))
        await service._handle_input_audio(
            InputAudioRawFrame(audio=stereo, sample_rate=24000, num_channels=2)
        )
        appends = ws.sent_of("input_audio_buffer.append")
        self.assertEqual(len(appends), 1)
        self.assertEqual(base64.b64decode(appends[0]["message"]["audio"]), mono)

    async def test_audio_is_never_sent_faster_than_real_time(self):
        service, ws = make_ready_service()
        started = time.monotonic()
        # 0.6 s of audio handed over all at once.
        await service._handle_input_audio(
            InputAudioRawFrame(audio=make_sine_pcm16(duration_secs=0.6), sample_rate=24000, num_channels=1)
        )
        elapsed = time.monotonic() - started
        self.assertEqual(len(ws.sent_of("input_audio_buffer.append")), 15)
        # Only a 0.25 s lead over real time is allowed.
        self.assertGreaterEqual(elapsed, 0.25)
        self.assertLess(elapsed, 0.6)

    async def test_paced_audio_is_not_delayed(self):
        service, ws = make_ready_service()
        started = time.monotonic()
        for _ in range(5):
            await service._handle_input_audio(
                InputAudioRawFrame(audio=make_sine_pcm16(duration_secs=0.04), sample_rate=24000, num_channels=1)
            )
            await asyncio.sleep(0.04)
        self.assertEqual(len(ws.sent_of("input_audio_buffer.append")), 5)
        self.assertLess(time.monotonic() - started, 0.35)

    async def test_keepalive_sends_silence_when_no_audio_flows(self):
        service, ws = make_ready_service()
        service._ensure_keepalive()
        try:
            await asyncio.sleep(0.85)
        finally:
            await service._disconnect()
        appends = ws.sent_of("input_audio_buffer.append")
        self.assertGreaterEqual(len(appends), 1)
        pcm = base64.b64decode(appends[0]["message"]["audio"])
        self.assertEqual(len(pcm), META_SAMPLE_RATE * 2 // 10)
        self.assertFalse(any(pcm))

    async def test_commit_follows_the_turn_audio(self):
        service, ws = make_ready_service()
        service.begin_turn(time.monotonic())
        # 100 ms of speech: two full chunks plus a 20 ms remainder.
        await service._handle_input_audio(
            InputAudioRawFrame(audio=make_sine_pcm16(duration_secs=0.1), sample_rate=24000, num_channels=1)
        )
        await dispatch(service, "input_audio_buffer.speech_started")
        await service.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)

        types = ws.sent_types()
        self.assertEqual(
            types,
            [
                "input_audio_buffer.append",
                "input_audio_buffer.append",
                "input_audio_buffer.append",
                "input_audio_buffer.commit",
            ],
        )
        # The remainder is flushed before the commit, so no speech is cut off.
        total = sum(len(base64.b64decode(e["message"]["audio"])) for e in ws.sent[:3])
        self.assertEqual(total, int(META_SAMPLE_RATE * 0.1) * 2)
        self.assertEqual(ws.sent[-1]["message"], {"type": "input_audio_buffer.commit"})
        service.start_ttfb_metrics.assert_awaited()

    async def test_one_commit_per_turn(self):
        service, ws = make_ready_service()
        service.begin_turn(time.monotonic())
        await service._handle_input_audio(
            InputAudioRawFrame(audio=make_sine_pcm16(duration_secs=0.04), sample_rate=24000, num_channels=1)
        )
        await dispatch(service, "input_audio_buffer.speech_started")
        await service._handle_user_stopped_speaking()
        # A second stop mark (for example from the local VAD) has nothing to commit.
        await service._handle_user_stopped_speaking()
        await dispatch(service, "input_audio_buffer.speech_started")
        await service._handle_user_stopped_speaking()
        self.assertEqual(len(ws.sent_of("input_audio_buffer.commit")), 1)

    async def test_no_commit_without_speech(self):
        service, ws = make_ready_service(speech_grace_secs=0.03)
        service.begin_turn(time.monotonic())
        await service._handle_input_audio(
            InputAudioRawFrame(audio=bytes(1920), sample_rate=24000, num_channels=1)
        )
        await service._handle_user_stopped_speaking()
        await asyncio.sleep(0.08)
        # An empty commit can end the session, so none is sent.
        self.assertEqual(ws.sent_of("input_audio_buffer.commit"), [])
        self.assertFalse(service._commit_pending)

    async def test_commit_waits_for_late_speech_started(self):
        service, ws = make_ready_service(speech_grace_secs=0.5)
        service.begin_turn(time.monotonic())
        await service._handle_input_audio(
            InputAudioRawFrame(audio=make_sine_pcm16(duration_secs=0.04), sample_rate=24000, num_channels=1)
        )
        await service._handle_user_stopped_speaking()
        self.assertEqual(ws.sent_of("input_audio_buffer.commit"), [])
        await dispatch(service, "input_audio_buffer.speech_started")
        self.assertEqual(len(ws.sent_of("input_audio_buffer.commit")), 1)
        await asyncio.sleep(0)
        self.assertFalse(service._commit_pending)

    async def test_stop_mark_before_the_turn_audio_ended_is_ignored(self):
        service, ws = make_ready_service()
        service.begin_turn(time.monotonic() + 5.0)
        await dispatch(service, "input_audio_buffer.speech_started")
        await service._handle_user_stopped_speaking()
        self.assertEqual(ws.sent_of("input_audio_buffer.commit"), [])
        self.assertTrue(service._turn_open)

    async def test_native_vad_never_commits(self):
        service, ws = make_ready_service(turn_detection=TURN_DETECTION_NATIVE_VAD)
        service.begin_turn(time.monotonic())
        await dispatch(service, "input_audio_buffer.speech_started")
        await service._handle_user_stopped_speaking()
        self.assertEqual(ws.sent_of("input_audio_buffer.commit"), [])
        # The server ends the turn; time-to-first-byte starts there.
        await dispatch(service, "input_audio_buffer.speech_stopped")
        service.start_ttfb_metrics.assert_awaited()


# ---------------------------------------------------------------------------
# Output audio and transcript
# ---------------------------------------------------------------------------


class MetaRealtimeOutputTests(unittest.IsolatedAsyncioTestCase):
    async def test_reply_audio_and_transcript_become_frames(self):
        service, _ = make_ready_service()
        service.begin_turn(time.monotonic())
        pcm = make_sine_pcm16(duration_secs=0.04)

        await dispatch(service, "response.created", response_id="resp_1")
        await dispatch(service, "response.output_audio.delta", delta=base64.b64encode(pcm).decode())
        await dispatch(service, "response.output_audio_transcript.delta", delta="It's sunny")
        await dispatch(service, "response.output_audio_transcript.delta", delta=" in Paris.")
        await dispatch(service, "response.output_audio_transcript.done", transcript="It's sunny in Paris.")
        await dispatch(service, "response.output_audio.done")

        self.assertEqual(frame_types(service)[:3], [LLMFullResponseStartFrame, TTSStartedFrame, TTSAudioRawFrame])
        audio = service.pushed_frames[2]
        self.assertEqual(audio.audio, pcm)
        self.assertEqual(audio.sample_rate, 24000)
        self.assertEqual(audio.num_channels, 1)
        text = "".join(f.text for f in service.pushed_frames if isinstance(f, TTSTextFrame))
        # The .done transcript repeats the deltas and is not added twice.
        self.assertEqual(text, "It's sunny in Paris.")
        service.stop_ttfb_metrics.assert_awaited()
        # The reply is still open until response.done.
        self.assertFalse(turn_ended(service))

        await dispatch(
            service,
            "response.done",
            response={
                "id": "resp_1",
                "status": "completed",
                "usage": {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
            },
        )
        self.assertFalse(turn_ended(service))
        await asyncio.sleep(0.08)
        self.assertEqual(frame_types(service)[-2:], [TTSStoppedFrame, LLMFullResponseEndFrame])

        self.assertEqual(len(service.recorded_usage), 1)
        usage = service.recorded_usage[0]
        self.assertEqual((usage.prompt_tokens, usage.completion_tokens, usage.total_tokens), (120, 30, 150))
        self.assertEqual(service.usage_totals["voice"]["total_tokens"], 150)
        self.assertEqual(service.usage_totals["voice"]["responses"], 1)

    async def test_done_transcript_is_used_when_no_deltas_arrived(self):
        service, _ = make_ready_service()
        service.begin_turn(time.monotonic())
        await dispatch(service, "response.created")
        await dispatch(service, "response.output_audio_transcript.done", transcript="All set.")
        text = "".join(f.text for f in service.pushed_frames if isinstance(f, TTSTextFrame))
        self.assertEqual(text, "All set.")
        service._cancel_flush_task()

    async def test_non_completed_reply_still_ends_the_turn(self):
        for status in ("cancelled", "incomplete", "failed"):
            service, _ = make_ready_service()
            service.begin_turn(time.monotonic())
            await dispatch(service, "response.output_audio_transcript.delta", delta="Partial")
            await dispatch(
                service,
                "response.done",
                response={"status": status, "status_details": {"type": status, "reason": "test"}},
            )
            await asyncio.sleep(0.08)
            self.assertTrue(turn_ended(service), status)
            self.assertEqual(service.pushed_errors, [])

    async def test_reply_that_never_finishes_is_ended_by_the_stall_timer(self):
        service, _ = make_ready_service(response_stall_timeout_secs=0.05)
        service.begin_turn(time.monotonic())
        await dispatch(service, "response.output_audio_transcript.delta", delta="Hello")
        await asyncio.sleep(0.02)
        self.assertFalse(turn_ended(service))
        await asyncio.sleep(0.1)
        self.assertTrue(turn_ended(service))

    async def test_turn_does_not_end_while_user_audio_is_still_playing(self):
        # With server VAD the model can reply at a mid-utterance pause.
        service, _ = make_ready_service(turn_detection=TURN_DETECTION_NATIVE_VAD)
        service.begin_turn(time.monotonic() + 0.2)
        await dispatch(service, "response.output_audio_transcript.delta", delta="Mm-hm.")
        await dispatch(service, "response.done", response={"status": "completed"})
        await asyncio.sleep(0.1)
        self.assertFalse(turn_ended(service))
        await asyncio.sleep(0.25)
        self.assertTrue(turn_ended(service))

    async def test_unknown_events_are_ignored(self):
        service, ws = make_ready_service()
        for event_type in (
            "input_audio_buffer.committed",
            "conversation.item.added",
            "conversation.item.done",
            "response.output_item.added",
            "response.content_part.added",
            "response.content_part.done",
            "response.output_item.done",
            "delegation.item.created",
            "something.new",
        ):
            await dispatch(service, event_type)
        self.assertEqual(service.pushed_frames, [])
        self.assertEqual(service.pushed_errors, [])
        self.assertEqual(ws.sent, [])

    async def test_user_transcript_events_do_not_produce_frames(self):
        service, _ = make_ready_service()
        await dispatch(service, "conversation.item.input_audio_transcription.delta", delta="What's the ")
        await dispatch(service, "conversation.item.input_audio_transcription.delta", delta="weather?")
        await dispatch(
            service, "conversation.item.input_audio_transcription.completed", transcript="What's the weather?"
        )
        self.assertEqual(service.pushed_frames, [])


# ---------------------------------------------------------------------------
# Server-side delegation (tools)
# ---------------------------------------------------------------------------


def install_tool_results(service, results: dict[str, object]) -> list:
    """Replace Pipecat's tool runner with one that answers from *results*."""
    seen = []

    async def run_function_calls(calls):
        for call in calls:
            seen.append((call.tool_call_id, call.function_name, call.arguments))
            service._pending_tool_futures[call.tool_call_id].set_result(results[call.tool_call_id])

    service.register_function(None, AsyncMock())
    service.run_function_calls = run_function_calls
    return seen


class MetaRealtimeDelegationTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_tool_calls_round_trip_in_order(self):
        service, ws = make_ready_service()
        seen = install_tool_results(
            service,
            {"call_a": {"temperature_c": 21}, "call_b": {"temperature_c": 12, "note": "café ☕"}},
        )
        service.begin_turn(time.monotonic())

        await dispatch(service, "conversation.delegation.created", delegation_id="dlg_1")
        await dispatch(
            service, "delegation.tool_call", delegation_id="dlg_1", call_id="call_a",
            name="lookup_weather", arguments='{"city": "Paris"}',
        )
        # No continue until the step is over.
        self.assertEqual(ws.sent_types(), ["delegation.item.create"])
        await dispatch(
            service, "delegation.tool_call", delegation_id="dlg_1", call_id="call_b",
            name="lookup_weather", arguments='{"city": "Oslo"}',
        )
        await dispatch(service, "delegation.item.created")
        await dispatch(service, "delegation.item.created")
        await dispatch(
            service, "delegation.response.done", delegation_id="dlg_1", status="completed",
            usage={"input_tokens": 900, "output_tokens": 40, "total_tokens": 940},
        )

        self.assertEqual(
            seen,
            [
                ("call_a", "lookup_weather", {"city": "Paris"}),
                ("call_b", "lookup_weather", {"city": "Oslo"}),
            ],
        )
        self.assertEqual(
            ws.sent_types(),
            ["delegation.item.create", "delegation.item.create", "delegation.response.create"],
        )
        first, second, cont = ws.sent
        self.assertEqual(
            first["message"],
            {
                "type": "delegation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": "call_a",
                    "output": {"type": "text", "value": '{"temperature_c": 21}'},
                },
            },
        )
        self.assertEqual(second["message"]["item"]["call_id"], "call_b")
        output = second["message"]["item"]["output"]
        # Wrapped as text, never a bare string or object.
        self.assertEqual(set(output), {"type", "value"})
        self.assertEqual(output["type"], "text")
        self.assertIsInstance(output["value"], str)
        self.assertEqual(json.loads(output["value"]), {"temperature_c": 12, "note": "café ☕"})
        # delegation.response.create needs no ID.
        self.assertEqual(cont["message"], {"type": "delegation.response.create"})

        # Final step: the backend answers; no further continue is sent.
        await dispatch(
            service, "delegation.response.done", delegation_id="dlg_1", status="completed",
            output_text="Paris is 21 degrees and Oslo is 12.",
            usage={"input_tokens": 1000, "output_tokens": 20, "total_tokens": 1020},
        )
        self.assertEqual(len(ws.sent), 3)
        self.assertEqual(service.usage_totals["delegation"]["total_tokens"], 1960)
        self.assertEqual(service.usage_totals["delegation"]["steps"], 2)
        # Backend tokens are a different model's: they stay out of the turn usage.
        self.assertEqual(service.recorded_usage, [])
        service._cancel_flush_task()

    async def test_multi_step_delegation_continues_after_each_tool_step(self):
        service, ws = make_ready_service()
        install_tool_results(service, {"c1": {"ok": 1}, "c2": {"ok": 2}})
        service.begin_turn(time.monotonic())
        for call_id in ("c1", "c2"):
            await dispatch(
                service, "delegation.tool_call", delegation_id="dlg_1", call_id=call_id,
                name="lookup_weather", arguments="{}",
            )
            await dispatch(service, "delegation.response.done", delegation_id="dlg_1", status="completed")
        self.assertEqual(
            ws.sent_types(),
            [
                "delegation.item.create",
                "delegation.response.create",
                "delegation.item.create",
                "delegation.response.create",
            ],
        )
        service._cancel_flush_task()

    async def test_tool_call_runs_through_pipecat_handler(self):
        service, ws = make_ready_service()
        handled = []

        async def catchall(params):
            handled.append((params.function_name, params.arguments, params.tool_call_id))
            await asyncio.sleep(0.02)
            await params.result_callback({"forecast": "sunny"})

        service.register_function(None, catchall)
        service.begin_turn(time.monotonic())
        await dispatch(
            service, "delegation.tool_call", delegation_id="dlg_1", call_id="call_live",
            name="lookup_weather", arguments='{"city": "Paris"}',
        )
        self.assertEqual(handled, [("lookup_weather", {"city": "Paris"}, "call_live")])
        item = ws.sent_of("delegation.item.create")[0]["message"]["item"]
        self.assertEqual(item["call_id"], "call_live")
        self.assertEqual(json.loads(item["output"]["value"]), {"forecast": "sunny"})
        self.assertEqual(service._pending_tool_futures, {})
        service._cancel_flush_task()

    async def test_tool_timeout_returns_an_explicit_error_result(self):
        service, ws = make_ready_service(tool_result_timeout_secs=0.03)
        service.register_function(None, AsyncMock())
        service.run_function_calls = AsyncMock()
        service.begin_turn(time.monotonic())
        await dispatch(
            service, "delegation.tool_call", delegation_id="dlg_1", call_id="call_slow",
            name="lookup_weather", arguments="{}",
        )
        value = json.loads(ws.sent_of("delegation.item.create")[0]["message"]["item"]["output"]["value"])
        self.assertEqual(value["error_code"], "TOOL_TIMEOUT")
        service._cancel_flush_task()

    async def test_turn_ends_only_after_the_post_delegation_reply(self):
        service, ws = make_ready_service()
        install_tool_results(service, {"call_a": {"temperature_c": 21}})
        service.begin_turn(time.monotonic())
        pcm = base64.b64encode(make_sine_pcm16(duration_secs=0.04)).decode()

        # First reply: the voice model says it will check, and delegates.
        await dispatch(service, "response.created", response_id="resp_1")
        await dispatch(service, "response.output_audio.delta", delta=pcm)
        await dispatch(service, "response.output_audio_transcript.delta", delta="Let me check.")
        await dispatch(service, "conversation.delegation.created", delegation_id="dlg_1")
        await dispatch(service, "response.done", response={"id": "resp_1", "status": "completed"})
        await asyncio.sleep(0.08)
        self.assertFalse(turn_ended(service))

        await dispatch(
            service, "delegation.tool_call", delegation_id="dlg_1", call_id="call_a",
            name="lookup_weather", arguments='{"city": "Paris"}',
        )
        await dispatch(service, "delegation.response.done", delegation_id="dlg_1", status="completed")
        await asyncio.sleep(0.08)
        self.assertFalse(turn_ended(service))

        await dispatch(
            service, "delegation.response.done", delegation_id="dlg_1", status="completed",
            output_text="It is 21 degrees in Paris.",
        )
        await asyncio.sleep(0.08)
        self.assertFalse(turn_ended(service))

        # Second reply: the voice model speaks the backend's answer.
        await dispatch(service, "response.created", response_id="resp_2")
        await dispatch(service, "response.output_audio.delta", delta=pcm)
        await dispatch(service, "response.output_audio_transcript.delta", delta="It's 21 degrees in Paris.")
        self.assertFalse(turn_ended(service))
        await dispatch(service, "response.done", response={"id": "resp_2", "status": "completed"})
        await asyncio.sleep(0.08)

        self.assertTrue(turn_ended(service))
        types = frame_types(service)
        # One response for the whole turn: both replies sit between one start and one end.
        self.assertEqual(types.count(LLMFullResponseStartFrame), 1)
        self.assertEqual(types.count(TTSStartedFrame), 1)
        self.assertEqual(types.count(TTSStoppedFrame), 1)
        self.assertEqual(types.count(LLMFullResponseEndFrame), 1)
        self.assertEqual(types[-2:], [TTSStoppedFrame, LLMFullResponseEndFrame])
        text = "".join(f.text for f in service.pushed_frames if isinstance(f, TTSTextFrame))
        self.assertEqual(text, "Let me check. It's 21 degrees in Paris.")

    async def test_late_first_reply_done_does_not_end_the_turn(self):
        service, _ = make_ready_service()
        install_tool_results(service, {"call_a": {"ok": True}})
        service.begin_turn(time.monotonic())
        await dispatch(service, "response.output_audio_transcript.delta", delta="One moment.")
        await dispatch(
            service, "delegation.tool_call", delegation_id="dlg_1", call_id="call_a",
            name="lookup_weather", arguments="{}",
        )
        await dispatch(service, "delegation.response.done", delegation_id="dlg_1", status="completed")
        await dispatch(
            service, "delegation.response.done", delegation_id="dlg_1", status="completed",
            output_text="Done.",
        )
        # The first reply's response.done arrives only now, after the delegation ended.
        await dispatch(service, "response.done", response={"status": "completed"})
        await asyncio.sleep(0.08)
        self.assertFalse(turn_ended(service))

        await dispatch(service, "response.output_audio_transcript.delta", delta="You're booked.")
        await dispatch(service, "response.done", response={"status": "completed"})
        await asyncio.sleep(0.08)
        self.assertTrue(turn_ended(service))

    async def test_delegation_notice_after_first_reply_done_keeps_the_turn_open(self):
        service, _ = make_ready_service(response_settle_secs=0.1)
        service.begin_turn(time.monotonic())
        await dispatch(service, "response.output_audio_transcript.delta", delta="Let me look.")
        await dispatch(service, "response.done", response={"status": "completed"})
        # The delegation is announced within the settle window.
        await asyncio.sleep(0.02)
        await dispatch(service, "conversation.delegation.created", delegation_id="dlg_1")
        await asyncio.sleep(0.2)
        self.assertFalse(turn_ended(service))
        service._cancel_flush_task()

    async def test_stalled_delegation_ends_the_turn_on_the_fallback_timer(self):
        service, _ = make_ready_service(delegation_stall_timeout_secs=0.06)
        install_tool_results(service, {"call_a": {"ok": True}})
        service.begin_turn(time.monotonic())
        await dispatch(service, "response.output_audio_transcript.delta", delta="Let me check.")
        await dispatch(service, "response.done", response={"status": "completed"})
        await dispatch(
            service, "delegation.tool_call", delegation_id="dlg_1", call_id="call_a",
            name="lookup_weather", arguments="{}",
        )
        await dispatch(service, "delegation.response.done", delegation_id="dlg_1", status="completed")
        await asyncio.sleep(0.02)
        self.assertFalse(turn_ended(service))
        # The backend never answers.
        await asyncio.sleep(0.12)
        self.assertTrue(turn_ended(service))
        self.assertFalse(service._delegation_open)

    async def test_missing_reply_after_delegation_ends_the_turn_on_the_fallback_timer(self):
        service, _ = make_ready_service(post_delegation_reply_timeout_secs=0.06)
        service.begin_turn(time.monotonic())
        await dispatch(service, "response.output_audio_transcript.delta", delta="Let me check.")
        await dispatch(service, "conversation.delegation.created", delegation_id="dlg_1")
        await dispatch(service, "response.done", response={"status": "completed"})
        await dispatch(
            service, "delegation.response.done", delegation_id="dlg_1", status="completed",
            output_text="It is sunny.",
        )
        await asyncio.sleep(0.02)
        self.assertFalse(turn_ended(service))
        await asyncio.sleep(0.12)
        self.assertTrue(turn_ended(service))

    async def test_failed_delegation_waits_for_the_spoken_outcome(self):
        for status in ("failed", "cancelled"):
            service, ws = make_ready_service()
            service.begin_turn(time.monotonic())
            await dispatch(service, "conversation.delegation.created", delegation_id="dlg_1")
            await dispatch(
                service, "delegation.response.done", delegation_id="dlg_1", status=status,
                error={"message": "backend unavailable"},
            )
            self.assertEqual(ws.sent, [])
            self.assertFalse(service._delegation_open)
            await dispatch(service, "response.output_audio_transcript.delta", delta="Sorry, that failed.")
            await dispatch(service, "response.done", response={"status": "completed"})
            await asyncio.sleep(0.08)
            self.assertTrue(turn_ended(service), status)

    async def test_superseded_delegation_stays_open(self):
        service, ws = make_ready_service()
        service.begin_turn(time.monotonic())
        await dispatch(service, "conversation.delegation.created", delegation_id="dlg_1")
        await dispatch(service, "delegation.response.done", delegation_id="dlg_1", status="superseded")
        self.assertTrue(service._delegation_open)
        self.assertEqual(ws.sent, [])
        service._cancel_flush_task()

    async def test_oversized_tool_output_is_sent_truncated_but_valid(self):
        service, ws = make_ready_service()
        big = {"slots": [{"id": i, "label": f"slot number {i} " + "x" * 40} for i in range(400)]}
        install_tool_results(service, {"call_big": big})
        service.begin_turn(time.monotonic())
        await dispatch(
            service, "delegation.tool_call", delegation_id="dlg_1", call_id="call_big",
            name="lookup_weather", arguments="{}",
        )
        value = ws.sent_of("delegation.item.create")[0]["message"]["item"]["output"]["value"]
        parsed = json.loads(value)
        self.assertTrue(parsed["truncated"])
        self.assertLessEqual(estimate_tokens(value, chars_per_token=3.0), META_ITEM_TOKEN_BUDGET)
        service._cancel_flush_task()


class ToolOutputTextTests(unittest.TestCase):
    def test_small_result_is_plain_json(self):
        text, truncated = build_tool_output_text({"status": "success", "id": 7})
        self.assertEqual(text, '{"status": "success", "id": 7}')
        self.assertFalse(truncated)

    def test_empty_result_becomes_success(self):
        self.assertEqual(build_tool_output_text(None), ('{"status": "success"}', False))
        self.assertEqual(build_tool_output_text("plain text"), ("plain text", False))

    def test_result_just_over_budget_is_compacted_not_truncated(self):
        result = {"values": list(range(60))}
        loose = json.dumps(result)
        tight = json.dumps(result, separators=(",", ":"))
        budget = (len(tight) + 2) // 3
        self.assertGreater(len(loose), budget * 3)
        text, truncated = build_tool_output_text(result, max_tokens=budget)
        self.assertEqual(text, tight)
        self.assertFalse(truncated)

    def test_oversized_result_is_truncated_into_valid_json(self):
        result = {"rows": ["row-%04d" % i for i in range(2000)]}
        text, truncated = build_tool_output_text(result)
        self.assertTrue(truncated)
        parsed = json.loads(text)
        self.assertTrue(parsed["truncated"])
        self.assertTrue(parsed["partial_output"].startswith('{"rows":["row-0000"'))
        self.assertLessEqual(estimate_tokens(text, chars_per_token=3.0), META_ITEM_TOKEN_BUDGET)
        # Well under the documented 1,024-token limit even at 4 characters per token.
        self.assertLess(estimate_tokens(text), 1024)

    def test_oversized_non_ascii_result_stays_within_budget(self):
        result = {"text": "日本語のテキスト" * 800}
        text, truncated = build_tool_output_text(result)
        self.assertTrue(truncated)
        json.loads(text)
        self.assertLessEqual(estimate_tokens(text, chars_per_token=3.0), META_ITEM_TOKEN_BUDGET)

    def test_token_estimate(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("abcdefgh"), 2)
        self.assertEqual(estimate_tokens("abcdefghi"), 3)
        self.assertEqual(estimate_tokens("日本"), 2)


# ---------------------------------------------------------------------------
# Errors and closes
# ---------------------------------------------------------------------------


class MetaRealtimeErrorTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejected_event_is_not_fatal(self):
        service, ws = make_ready_service()
        service.begin_turn(time.monotonic())
        await dispatch(
            service,
            "error",
            error={
                "type": "invalid_request_error",
                "message": "Unknown event.",
                "event_id": "evt_whatever",
            },
        )
        self.assertEqual(service.pushed_errors, [])
        self.assertFalse(service.has_fatal_error)
        self.assertIs(service._websocket, ws)
        # The session stays open: later events still work.
        await dispatch(service, "response.output_audio_transcript.delta", delta="Still here.")
        await dispatch(service, "response.done", response={"status": "completed"})
        await asyncio.sleep(0.08)
        self.assertTrue(turn_ended(service))

    async def test_rejected_commit_is_logged_not_fatal(self):
        service, ws = make_ready_service()
        service.begin_turn(time.monotonic())
        await dispatch(service, "input_audio_buffer.speech_started")
        await service._handle_user_stopped_speaking()
        commit_id = ws.sent_of("input_audio_buffer.commit")[0]["event_id"]
        await dispatch(
            service, "error",
            error={"type": "invalid_request_error", "message": "Nothing to commit.", "event_id": commit_id},
        )
        self.assertEqual(service.pushed_errors, [])
        self.assertFalse(service.has_fatal_error)

    async def test_invalid_key_refuses_the_handshake_fatally(self):
        service = make_service(max_reconnect_attempts=3)
        ws = FakeWebSocket(
            [
                server_event(
                    "error",
                    error={
                        "type": "invalid_request_error",
                        "message": "Invalid API key",
                        "param": "authorization.access_token",
                    },
                )
            ],
            close_code=1008,
            close_reason="invalid handshake",
        )
        connect = AsyncMock(return_value=ws)
        service._on_reconnecting = unittest.mock.Mock()
        with patch.object(meta_realtime.websockets, "connect", connect), patch(
            "pipecat.services.llm_service.LLMService.start", new=AsyncMock()
        ):
            await service.start(SimpleNamespace())

        self.assertTrue(service.has_fatal_error)
        self.assertEqual(len(service.pushed_errors), 1)
        message, fatal = service.pushed_errors[0]
        self.assertTrue(fatal)
        self.assertIn("refused the handshake", message)
        self.assertIn("META_API_KEY", message)
        self.assertNotIn("LLM_123_secret", message)
        # A refusal is not retried.
        self.assertEqual(connect.await_count, 1)
        service._on_reconnecting.assert_not_called()
        self.assertFalse(await service.wait_for_session_ready(timeout=0.01))

    async def test_handshake_refusal_names_the_delegation_model(self):
        service = make_service(delegation_model="muse-spark-1.3")
        ws = FakeWebSocket(
            [
                server_event(
                    "error",
                    error={
                        "type": "invalid_request_error",
                        "message": "The key cannot use this model",
                        "param": "session.delegation.responses.model",
                    },
                )
            ],
            close_code=1008,
        )
        with patch.object(meta_realtime.websockets, "connect", AsyncMock(return_value=ws)):
            self.assertFalse(await service._open_session())
        self.assertTrue(service.has_fatal_error)
        self.assertIn("muse-spark-1.3", service.pushed_errors[0][0])
        self.assertIn("META_REALTIME_DELEGATION_MODEL", service.pushed_errors[0][0])

    async def test_1008_close_before_session_created_is_fatal_without_an_error_event(self):
        service = make_service()
        ws = FakeWebSocket([], close_code=1008, close_reason="handshake too late")
        with patch.object(meta_realtime.websockets, "connect", AsyncMock(return_value=ws)):
            self.assertFalse(await service._open_session())
        self.assertTrue(service.has_fatal_error)
        self.assertEqual(len(service.pushed_errors), 1)
        self.assertTrue(service.pushed_errors[0][1])
        self.assertIn("handshake too late", service.pushed_errors[0][0])

    async def test_server_error_on_first_connect_is_retried(self):
        service = make_service()
        failed = FakeWebSocket([], close_code=1011, close_reason="could not open")
        good = FakeWebSocket([SESSION_CREATED], hold_open=True)
        connect = AsyncMock(side_effect=[failed, good])
        service._on_reconnecting = unittest.mock.Mock()
        service._on_reconnected = unittest.mock.Mock()
        with patch.object(meta_realtime.websockets, "connect", connect), patch(
            "pipecat.services.llm_service.LLMService.start", new=AsyncMock()
        ):
            await service.start(SimpleNamespace())
        try:
            self.assertEqual(connect.await_count, 2)
            self.assertTrue(service._session_ready)
            self.assertFalse(service.has_fatal_error)
            self.assertEqual(service.pushed_errors, [])
            # No turn is in flight yet, so the pipeline is not asked to retry one.
            service._on_reconnecting.assert_not_called()
            service._on_reconnected.assert_not_called()
        finally:
            await service._disconnect()

    async def test_no_session_created_times_out(self):
        service = make_service(handshake_timeout_secs=0.05)
        ws = FakeWebSocket(hold_open=True)
        with patch.object(meta_realtime.websockets, "connect", AsyncMock(return_value=ws)):
            self.assertFalse(await service._open_session())
        self.assertTrue(ws.closed)
        self.assertFalse(service.has_fatal_error)
        await service._disconnect()

    async def test_safety_violation_releases_a_held_turn(self):
        service, _ = make_ready_service()
        service.begin_turn(time.monotonic())
        await dispatch(service, "response.output_audio_transcript.delta", delta="Let me check.")
        await dispatch(service, "conversation.delegation.created", delegation_id="dlg_1")
        await dispatch(service, "response.done", response={"status": "completed"})
        await asyncio.sleep(0.05)
        self.assertFalse(turn_ended(service))
        await dispatch(service, "safety_violation", violation_type="RESPONSE")
        await asyncio.sleep(0.08)
        self.assertTrue(turn_ended(service))
        self.assertEqual(service.pushed_errors, [])
        self.assertFalse(service.has_fatal_error)

    async def test_safety_violation_on_the_prompt_does_not_break_the_session(self):
        service, ws = make_ready_service()
        service.begin_turn(time.monotonic())
        await dispatch(service, "safety_violation", violation_type="PROMPT")
        await asyncio.sleep(0.08)
        # Nothing was said, so there is nothing to flush and nothing fatal.
        self.assertEqual(service.pushed_frames, [])
        self.assertEqual(service.pushed_errors, [])
        self.assertIs(service._websocket, ws)

    async def test_rejected_tool_output_is_replaced_by_a_short_error(self):
        service, ws = make_ready_service()
        install_tool_results(service, {"call_a": {"ok": True}})
        service.begin_turn(time.monotonic())
        await dispatch(
            service, "delegation.tool_call", delegation_id="dlg_1", call_id="call_a",
            name="lookup_weather", arguments="{}",
        )
        await dispatch(service, "delegation.response.done", delegation_id="dlg_1", status="completed")
        rejected_id = ws.sent_of("delegation.item.create")[0]["event_id"]
        error = {
            "type": "invalid_request_error",
            "message": "Item text exceeds 1024 tokens.",
            "event_id": rejected_id,
        }
        await dispatch(service, "error", error=error)

        self.assertEqual(
            ws.sent_types(),
            [
                "delegation.item.create",
                "delegation.response.create",
                "delegation.item.create",
                "delegation.response.create",
            ],
        )
        retry = ws.sent[2]["message"]["item"]
        self.assertEqual(retry["call_id"], "call_a")
        self.assertEqual(json.loads(retry["output"]["value"])["status"], "error")
        self.assertEqual(service.pushed_errors, [])

        # A second rejection for the same call is not retried again.
        error["event_id"] = ws.sent[2]["event_id"]
        await dispatch(service, "error", error=error)
        self.assertEqual(len(ws.sent), 4)
        service._cancel_flush_task()

    async def test_close_codes_choose_the_reconnect_backoff(self):
        cases = [
            (1008, 0.01),  # session limit / too much data: new session now
            (1011, 0.02),  # server error: back off
            (1013, 5.0),  # rate limit: wait
            (None, 0.01),  # dropped without a close frame
            (1000, 0.01),
        ]
        for code, expected in cases:
            service, ws = make_ready_service()
            service._reconnect = AsyncMock()
            ws.close_code = code
            await service._handle_ws_close(ws, session_ready=True)
            service._reconnect.assert_awaited_once()
            self.assertAlmostEqual(service._reconnect.await_args.kwargs["backoff"], expected, msg=str(code))
            self.assertEqual(service.pushed_errors, [])

    async def test_rate_limit_error_delays_the_next_session(self):
        service, ws = make_ready_service()
        service._reconnect = AsyncMock()
        await dispatch(
            service, "error",
            error={"type": "rate_limit_error", "code": "rate_limit_exceeded", "message": "Slow down."},
        )
        self.assertEqual(service.pushed_errors, [])
        ws.close_code = 1013
        await service._handle_ws_close(ws, session_ready=True)
        self.assertGreaterEqual(service._reconnect.await_args.kwargs["backoff"], 5.0)


# ---------------------------------------------------------------------------
# Reconnect and history
# ---------------------------------------------------------------------------


class MetaRealtimeReconnectTests(unittest.IsolatedAsyncioTestCase):
    async def test_reconnect_opens_a_new_session_with_preseeded_history(self):
        calls = []
        history = [
            {"role": "user", "text": "Book me for Tuesday."},
            {"role": "developer", "text": '[Tool call: book({"day": "Tuesday"})]'},
            {"role": "assistant", "text": "You're booked for Tuesday."},
        ]
        service = make_service()

        def on_reconnecting():
            calls.append("reconnecting")
            service.set_session_history("Be concise.", history)

        service._on_reconnecting = on_reconnecting
        service._on_reconnected = lambda: calls.append("reconnected")

        first = FakeWebSocket([SESSION_CREATED], hold_open=True)
        second = FakeWebSocket([SESSION_CREATED], hold_open=True)
        connect = AsyncMock(side_effect=[first, second])
        with patch.object(meta_realtime.websockets, "connect", connect):
            self.assertTrue(await service._open_session())
            self.assertNotIn("preseeded_history", first.sent[0]["session"])
            service.begin_turn(time.monotonic())
            await service._dispatch_event(
                "response.output_audio_transcript.delta", {"delta": "Half an ans"}, session_ready=True
            )

            # The server ends the session (for example at the 60-minute limit).
            first.end(1008, "session limit")
            for _ in range(100):
                if calls == ["reconnecting", "reconnected"]:
                    break
                await asyncio.sleep(0.01)
        try:
            self.assertEqual(calls, ["reconnecting", "reconnected"])
            self.assertEqual(connect.await_count, 2)
            # A new handshake, not a resume: same config plus the conversation so far.
            handshake = second.sent[0]
            self.assertEqual(handshake["model"], "muse-realtime-voice-1.0")
            self.assertEqual(handshake["authorization"], {"access_token": "LLM_123_secret"})
            self.assertEqual(handshake["session"]["preseeded_history"], history)
            self.assertEqual(handshake["session"]["delegation"]["responses"]["tools"], TOOLS)
            self.assertIs(service._websocket, second)
            self.assertTrue(service._session_ready)
            self.assertEqual(service.get_session_usage()["sessions_opened"], 2)
            # Partial state from the dead session is gone.
            self.assertFalse(service._response_active)
            self.assertFalse(service._delegation_open)
            self.assertEqual(service.pushed_errors, [])
        finally:
            await service._disconnect()

    async def test_reconnect_gives_up_after_max_attempts(self):
        service = make_service(max_reconnect_attempts=3)
        first = FakeWebSocket([SESSION_CREATED], hold_open=True)
        connect = AsyncMock(side_effect=[first, OSError("down"), OSError("down"), OSError("down")])
        with patch.object(meta_realtime.websockets, "connect", connect):
            self.assertTrue(await service._open_session())
            first.end(1011, "server error")
            for _ in range(300):
                if service.pushed_errors:
                    break
                await asyncio.sleep(0.01)
        self.assertEqual(connect.await_count, 4)
        self.assertTrue(service.has_fatal_error)
        self.assertEqual(len(service.pushed_errors), 1)
        message, fatal = service.pushed_errors[0]
        self.assertTrue(fatal)
        self.assertIn("could not open a session", message)
        await service._disconnect()

    async def test_disconnect_closes_the_socket_and_stops_reconnecting(self):
        service = make_service()
        ws = FakeWebSocket([SESSION_CREATED], hold_open=True)
        connect = AsyncMock(return_value=ws)
        with patch.object(meta_realtime.websockets, "connect", connect):
            self.assertTrue(await service._open_session())
            await asyncio.sleep(0.12)
            await service._disconnect()
            await asyncio.sleep(0.05)
        self.assertTrue(ws.closed)
        self.assertEqual(connect.await_count, 1)
        self.assertIsNone(service._websocket)
        self.assertGreater(service.get_session_usage()["session_seconds"], 0)

    async def test_pipeline_hands_recorded_turns_to_the_next_session(self):
        with patch.dict(os.environ, {"META_API_KEY": "LLM_1_k"}, clear=True):
            pipeline = MetaRealtimePipeline(DummyBenchmark())
            pipeline.llm = pipeline._create_llm(None, META_REALTIME_VOICE_MODEL)
        self.assertNotIn("preseeded_history", pipeline.llm.build_handshake_payload()["session"])

        pipeline._conversation_history = [
            {
                "user": "Book me for Tuesday.",
                "assistant": "You're booked for Tuesday.",
                "tool_calls": [{"name": "book", "args": '{"day":"Tuesday"}'}],
            },
            {"user": "Thanks!", "assistant": "You're welcome."},
        ]
        pipeline._update_instructions_with_history()
        session = pipeline.llm.build_handshake_payload()["session"]
        self.assertEqual(session["instructions"], DummyBenchmark.system_instruction)
        self.assertEqual(
            session["preseeded_history"],
            [
                {"role": "user", "text": "Book me for Tuesday."},
                {"role": "developer", "text": '[Tool call: book({"day":"Tuesday"})]'},
                {"role": "assistant", "text": "You're booked for Tuesday."},
                {"role": "user", "text": "Thanks!"},
                {"role": "assistant", "text": "You're welcome."},
            ],
        )

    async def test_rehydration_turns_are_preseeded(self):
        golden = [
            {
                "input": "I'd like to see Dr. Lee.",
                "golden_text": "Dr. Lee is free at 3 pm.",
                "required_function_call": {"name": "find_slot", "args": {"doctor": "Lee"}},
                "function_call_response": {"slot": "15:00"},
            },
            {"input": "Great.", "golden_text": "Shall I book it?"},
        ]
        with patch.dict(os.environ, {"META_API_KEY": "LLM_1_k"}, clear=True):
            pipeline = MetaRealtimePipeline(DummyBenchmark())
            pipeline._rehydration_turns = golden
            llm = pipeline._create_llm(None, META_REALTIME_VOICE_MODEL)
        session = llm.build_handshake_payload()["session"]
        # The instructions stay the benchmark's own.
        self.assertEqual(session["instructions"], DummyBenchmark.system_instruction)
        self.assertEqual(session["delegation"]["responses"]["instructions"], DummyBenchmark.system_instruction)
        self.assertEqual(
            session["preseeded_history"],
            [
                {"role": "user", "text": "I'd like to see Dr. Lee."},
                {
                    "role": "developer",
                    "text": '[Tool call: find_slot({"doctor": "Lee"})]\n[Tool result: {"slot": "15:00"}]',
                },
                {"role": "assistant", "text": "Dr. Lee is free at 3 pm."},
                {"role": "user", "text": "Great."},
                {"role": "assistant", "text": "Shall I book it?"},
            ],
        )


class HistoryPlanningTests(unittest.TestCase):
    def test_no_history(self):
        self.assertEqual(plan_session_history("Base.", []), ("Base.", []))

    def test_entry_items_skip_empty_text(self):
        self.assertEqual(
            history_entry_to_preseeded_items({"user": "Hi", "assistant": ""}),
            [{"role": "user", "text": "Hi"}],
        )
        for item in history_entry_to_preseeded_items(
            {"user": "u", "assistant": "a", "tool_calls": [{"name": "t", "args": {}}]}
        ):
            self.assertIn(item["role"], ("user", "assistant", "developer"))

    def test_long_item_is_clipped_to_the_item_limit(self):
        items = history_entry_to_preseeded_items({"user": "word " * 2000, "assistant": "ok"})
        self.assertLessEqual(estimate_tokens(items[0]["text"]), META_ITEM_TOKEN_BUDGET)
        self.assertTrue(items[0]["text"].endswith("[truncated]"))

    def test_history_over_the_preseeded_limit_spills_older_turns_into_instructions(self):
        entries = [
            {"user": f"Question {i}: " + "detail " * 60, "assistant": f"Answer {i}: " + "reply " * 60}
            for i in range(60)
        ]
        base = "You are the front desk."
        instructions, preseeded = plan_session_history(base, entries)

        preseeded_tokens = sum(estimate_tokens(item["text"]) for item in preseeded)
        self.assertLessEqual(preseeded_tokens, META_PRESEEDED_HISTORY_TOKEN_BUDGET)
        self.assertLess(preseeded_tokens, 8192)
        # The newest turns are the ones preseeded, in order.
        self.assertTrue(preseeded[-1]["text"].startswith("Answer 59:"))
        self.assertTrue(preseeded[-2]["text"].startswith("Question 59:"))
        first_preseeded = int(preseeded[0]["text"].split(":")[0].split()[1])
        self.assertGreater(first_preseeded, 0)
        # Older turns go into the instructions, which keep the base prompt intact.
        self.assertTrue(instructions.startswith(base))
        self.assertIn("CONVERSATION HISTORY", instructions)
        self.assertIn(f"Question {first_preseeded - 1}:", instructions)
        self.assertNotIn(f"Question {first_preseeded}:", instructions)
        self.assertLessEqual(estimate_tokens(instructions), 16384)

    def test_older_turns_are_dropped_when_instructions_are_full(self):
        entries = [
            {"user": f"Question {i}: " + "detail " * 60, "assistant": f"Answer {i}: " + "reply " * 60}
            for i in range(60)
        ]
        base = "x" * (16384 * 4)  # already at the instruction limit
        instructions, preseeded = plan_session_history(base, entries)
        self.assertEqual(instructions, base)
        self.assertTrue(preseeded)
        self.assertTrue(preseeded[-1]["text"].startswith("Answer 59:"))


# ---------------------------------------------------------------------------
# Pipeline wiring and run metadata
# ---------------------------------------------------------------------------


class MetaRealtimePipelineTests(unittest.IsolatedAsyncioTestCase):
    def make_pipeline(self, env=None):
        with patch.dict(os.environ, {"META_API_KEY": "LLM_1_k", **(env or {})}, clear=True):
            pipeline = MetaRealtimePipeline(DummyBenchmark())
            pipeline.model_name = META_REALTIME_VOICE_MODEL
            pipeline.llm = pipeline._create_llm(None, META_REALTIME_VOICE_MODEL)
        return pipeline

    async def test_setup_registers_tools_and_context(self):
        pipeline = self.make_pipeline()
        pipeline._setup_context()
        pipeline._setup_llm()
        self.assertIs(pipeline.llm._context, pipeline.context)
        self.assertTrue(pipeline.llm.has_function("anything") or None in pipeline.llm._functions)

    async def test_turn_hook_begins_the_service_turn(self):
        pipeline = self.make_pipeline()
        pipeline.current_turn_audio_path = "/tmp/turn.wav"
        pipeline._get_audio_duration = lambda path: 2.5
        before = time.monotonic()
        pipeline._reset_openai_manual_turn_state()
        self.assertTrue(pipeline.llm._turn_open)
        self.assertAlmostEqual(pipeline.llm._turn_user_audio_end_time, before + 2.5, delta=0.2)

    async def test_turn_gate_handles_a_flush_after_bot_stopped(self):
        # The pipeline switches the wired TurnGate to this variant in place.
        ended = []

        async def on_turn_ready(text):
            ended.append(text)

        gate = TurnGate(on_turn_ready=on_turn_ready, audio_drain_delay=0.01)
        gate.__class__ = GeminiLiveInteractionsTurnGate
        gate.set_pending_transcript("Late transcript.")
        await asyncio.sleep(0.05)
        self.assertEqual(ended, ["Late transcript."])

    async def test_run_metadata_records_the_backend_model(self):
        pipeline = self.make_pipeline(
            {
                "META_REALTIME_DELEGATION_MODEL": "muse-spark-1.3",
                "META_REALTIME_DELEGATION_REASONING_EFFORT": "medium",
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "runtime.json").write_text(json.dumps({"model_name": "muse-realtime-voice-1.0", "turns": 3}))
            pipeline.recorder = SimpleNamespace(run_dir=run_dir)
            pipeline._write_run_metadata()
            runtime = json.loads((run_dir / "runtime.json").read_text())
        self.assertEqual(runtime["turns"], 3)
        settings = runtime["model_settings"]
        self.assertEqual(settings["model"], "muse-realtime-voice-1.0")
        self.assertEqual(settings["delegation"]["model"], "muse-spark-1.3")
        self.assertEqual(settings["delegation"]["reasoning_effort"], "medium")
        self.assertEqual(settings["turn_detection"], "manual_endpointing")
        self.assertIn("session_seconds", runtime["session_usage"])
        self.assertNotIn("LLM_1_k", json.dumps(runtime))

    async def test_rehydrated_parent_runtime_carries_model_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            turn_dir = run_dir / "turn_runs" / "turn_000"
            turn_dir.mkdir(parents=True)
            (turn_dir / "transcript.jsonl").write_text(json.dumps({"turn": 0}) + "\n")
            (turn_dir / "runtime.json").write_text(
                json.dumps({"model_settings": {"delegation": {"model": "muse-ember-1.1"}}})
            )
            finalize_rehydrated_run_artifacts(
                run_dir=run_dir,
                model=META_REALTIME_VOICE_MODEL,
                target_indices=[0],
                turn_results={0: {"success": True, "turn_run_dir": str(turn_dir), "error": None}},
                parallel=1,
                disable_vad=False,
                real_audio_speaker=None,
            )
            runtime = json.loads((run_dir / "runtime.json").read_text())
        self.assertEqual(runtime["model_settings"], {"delegation": {"model": "muse-ember-1.1"}})
        self.assertEqual(runtime["mode"], "rehydrated")


# ---------------------------------------------------------------------------
# End to end against a local WebSocket server speaking the protocol
# ---------------------------------------------------------------------------


class MetaRealtimeLoopbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_end_to_end_tool_turn(self):
        received: list[dict] = []
        server_errors: list[str] = []
        pcm_b64 = base64.b64encode(make_sine_pcm16(duration_secs=0.04)).decode()

        async def send(ws, event_type, **fields):
            await ws.send(json.dumps(server_event(event_type, **fields)))

        async def fake_meta_server(ws):
            try:
                handshake = json.loads(await ws.recv())
                received.append(handshake)
                if "authorization" in ws.request.headers:
                    server_errors.append("unexpected Authorization header")
                if handshake.get("authorization", {}).get("access_token") != "LLM_123_secret":
                    server_errors.append("bad token")
                await ws.send(json.dumps(SESSION_CREATED))

                speech_reported = False
                outputs = 0
                async for raw in ws:
                    event = json.loads(raw)
                    received.append(event)
                    if event["type"] != event["message"]["type"]:
                        server_errors.append(f"bad envelope: {event}")
                    kind = event["type"]
                    if kind == "input_audio_buffer.append":
                        if not speech_reported and any(base64.b64decode(event["message"]["audio"])):
                            speech_reported = True
                            await send(ws, "input_audio_buffer.speech_started")
                    elif kind == "input_audio_buffer.commit":
                        if not speech_reported:
                            server_errors.append("commit before speech")
                        await send(ws, "input_audio_buffer.committed")
                        await send(ws, "response.created", response_id="resp_1")
                        await send(ws, "response.output_audio.delta", delta=pcm_b64)
                        await send(ws, "response.output_audio_transcript.delta", delta="Let me check.")
                        await send(ws, "conversation.delegation.created", delegation_id="dlg_1")
                        await send(
                            ws, "response.done",
                            response={"status": "completed", "usage": {"input_tokens": 50, "output_tokens": 10, "total_tokens": 60}},
                        )
                        for call_id, city in (("call_a", "Paris"), ("call_b", "Oslo")):
                            await send(
                                ws, "delegation.tool_call", delegation_id="dlg_1", call_id=call_id,
                                name="lookup_weather", arguments=json.dumps({"city": city}),
                            )
                        await send(ws, "delegation.response.done", delegation_id="dlg_1", status="completed")
                    elif kind == "delegation.item.create":
                        outputs += 1
                        await send(ws, "delegation.item.created")
                    elif kind == "delegation.response.create":
                        if outputs != 2:
                            server_errors.append(f"continue after {outputs} outputs")
                        await send(
                            ws, "delegation.response.done", delegation_id="dlg_1", status="completed",
                            output_text="Paris 21, Oslo 12.",
                            usage={"input_tokens": 700, "output_tokens": 15, "total_tokens": 715},
                        )
                        await send(ws, "response.created", response_id="resp_2")
                        await send(ws, "response.output_audio.delta", delta=pcm_b64)
                        await send(
                            ws, "response.output_audio_transcript.delta",
                            delta="Paris is 21 degrees and Oslo is 12.",
                        )
                        await send(
                            ws, "response.done",
                            response={"status": "completed", "usage": {"input_tokens": 80, "output_tokens": 20, "total_tokens": 100}},
                        )
            except websockets.ConnectionClosed:
                pass

        async with websockets.serve(fake_meta_server, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            service = make_service(base_url=f"ws://127.0.0.1:{port}/v1/voice/realtime")
            results = {"Paris": {"temperature_c": 21}, "Oslo": {"temperature_c": 12}}

            async def catchall(params):
                await params.result_callback(results[params.arguments["city"]])

            service.register_function(None, catchall)

            self.assertTrue(await service._open_session())
            service.begin_turn(time.monotonic() + 0.2)
            for _ in range(5):
                await service.process_frame(
                    InputAudioRawFrame(audio=make_sine_pcm16(duration_secs=0.04), sample_rate=24000, num_channels=1),
                    FrameDirection.DOWNSTREAM,
                )
                await asyncio.sleep(0.04)
            for _ in range(50):
                if service._speech_since_commit:
                    break
                await asyncio.sleep(0.01)
            await service.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)

            for _ in range(300):
                if turn_ended(service):
                    break
                await asyncio.sleep(0.01)
            await service._disconnect()

        self.assertEqual(server_errors, [])
        self.assertEqual(service.pushed_errors, [])
        self.assertTrue(turn_ended(service))

        # Wire order: handshake, audio, commit, both outputs in call order, continue.
        self.assertNotIn("type", received[0])
        self.assertEqual(received[0]["session"]["delegation"]["responses"]["tools"], TOOLS)
        kinds = [event["type"] for event in received[1:] if event["type"] != "input_audio_buffer.append"]
        self.assertEqual(
            kinds,
            [
                "input_audio_buffer.commit",
                "delegation.item.create",
                "delegation.item.create",
                "delegation.response.create",
            ],
        )
        commit_index = next(i for i, e in enumerate(received) if e.get("type") == "input_audio_buffer.commit")
        self.assertTrue(
            all(e["type"] == "input_audio_buffer.append" for e in received[1:commit_index])
        )
        self.assertGreaterEqual(commit_index - 1, 5)
        items = [e["message"]["item"] for e in received if e.get("type") == "delegation.item.create"]
        self.assertEqual([item["call_id"] for item in items], ["call_a", "call_b"])
        self.assertEqual(json.loads(items[0]["output"]["value"]), {"temperature_c": 21})
        self.assertEqual(json.loads(items[1]["output"]["value"]), {"temperature_c": 12})

        types = [t for t in frame_types(service) if t not in (InputAudioRawFrame, UserStoppedSpeakingFrame)]
        self.assertEqual(types[0], LLMFullResponseStartFrame)
        self.assertEqual(types[-2:], [TTSStoppedFrame, LLMFullResponseEndFrame])
        self.assertEqual(types.count(TTSStoppedFrame), 1)
        self.assertEqual(types.count(TTSAudioRawFrame), 2)
        text = "".join(f.text for f in service.pushed_frames if isinstance(f, TTSTextFrame))
        self.assertEqual(text, "Let me check. Paris is 21 degrees and Oslo is 12.")

        # Turn usage is the voice model's two replies; the backend is tracked apart.
        last = service.recorded_usage[-1]
        self.assertEqual(last.total_tokens, 160)
        self.assertEqual(service.usage_totals["voice"]["total_tokens"], 160)
        self.assertEqual(service.usage_totals["delegation"]["total_tokens"], 715)


if __name__ == "__main__":
    unittest.main()
