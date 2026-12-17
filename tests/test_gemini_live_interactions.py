import asyncio
import base64
import json
import math
import os
import struct
import time
import unittest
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

from audio_arena.cli import (
    MODEL_ALIASES,
    PIPELINE_CLASSES,
    get_disable_vad_status_messages,
    get_pipeline_class,
    infer_pipeline,
    resolve_model_alias,
)
from audio_arena.pipelines.gemini_live_interactions import (
    GEMINI_DEFAULT_LANGUAGE,
    GEMINI_DEFAULT_VOICE,
    GEMINI_INPUT_SAMPLE_RATE,
    GEMINI_LIVE_1_MODEL,
    GEMINI_LIVE_DUPLEX_1_MODEL,
    GEMINI_LIVE_INTERACTIONS_DEFAULT_URL,
    GEMINI_OUTPUT_SAMPLE_RATE,
    GeminiLiveInteractionsLLMService,
    GeminiLiveInteractionsPipeline,
    GeminiLiveInteractionsTurnGate,
    convert_tools_schema_to_interactions,
    is_audible_pcm16,
    is_duplex_model,
    is_tiny_zero_pcm_chunk,
    prepare_gemini_input_pcm16,
    resolve_gemini_live_api_key,
    resolve_gemini_live_thinking_level,
)
from audio_arena.processors.audio_buffer import WallClockAlignedAudioBufferProcessor


def make_sine_pcm16(
    *,
    sample_rate: int = 24000,
    duration_secs: float = 0.05,
    freq_hz: float = 440.0,
    amplitude: int = 12000,
) -> bytes:
    n = int(sample_rate * duration_secs)
    samples = [
        int(amplitude * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
        for i in range(n)
    ]
    return struct.pack(f"<{n}h", *samples)


class DummyBenchmark:
    def __init__(self, instruction: str = "You are a helpful dental assistant.", with_tools: bool = True):
        self.system_instruction = instruction
        self.tools_schema = (
            ToolsSchema(
                standard_tools=[
                    FunctionSchema(
                        name="check_availability",
                        description="Check available slots",
                        properties={"date": {"type": "string"}},
                        required=["date"],
                    )
                ]
            )
            if with_tools
            else None
        )
        self.turns = [{"input": "Can I book a cleaning?", "golden_text": "Sure!"}]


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


def make_service(**kwargs) -> GeminiLiveInteractionsLLMService:
    service = GeminiLiveInteractionsLLMService(
        api_key=kwargs.pop("api_key", "test-google-key"),
        model=kwargs.pop("model", GEMINI_LIVE_1_MODEL),
        system_instruction=kwargs.pop("system_instruction", "Be concise."),
        tools_payload=kwargs.pop("tools_payload", []),
        live1_idle_flush_delay_secs=kwargs.pop("live1_idle_flush_delay_secs", 0.02),
        live1_audio_stop_fallback_secs=kwargs.pop("live1_audio_stop_fallback_secs", 0.05),
        duplex_silence_passthrough_secs=kwargs.pop("duplex_silence_passthrough_secs", 0.02),
        duplex_turn_settle_secs=kwargs.pop("duplex_turn_settle_secs", 0.03),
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


class GeminiLiveInteractionsCliAndConfigTests(unittest.TestCase):
    def test_aliases_and_pipeline_inference(self):
        cases = [
            ("gemini-live-1", GEMINI_LIVE_1_MODEL),
            ("gemini-live-duplex-1", GEMINI_LIVE_DUPLEX_1_MODEL),
            ("gemini-duplex-1", GEMINI_LIVE_DUPLEX_1_MODEL),
        ]
        for alias, expected_model in cases:
            with self.subTest(alias=alias):
                self.assertIn(alias, MODEL_ALIASES)
                model, service, pipeline = resolve_model_alias(alias)
                self.assertEqual(model, expected_model)
                self.assertIsNone(service)
                self.assertEqual(pipeline, "gemini-live-interactions")
                self.assertEqual(infer_pipeline(alias), "gemini-live-interactions")

        # Existing Gemini Live models still infer the realtime pipeline.
        self.assertEqual(infer_pipeline("gemini-3.1-flash-live-preview"), "realtime")
        self.assertEqual(
            infer_pipeline("gemini-2.5-flash-native-audio-preview-12-2025"), "realtime"
        )
        self.assertIn("gemini-live-interactions", PIPELINE_CLASSES)
        self.assertIs(
            get_pipeline_class("gemini-live-interactions"),
            GeminiLiveInteractionsPipeline,
        )

    def test_disable_vad_status_messages(self):
        live1_msgs = get_disable_vad_status_messages(
            disable_vad=True,
            rehydrate=False,
            pipeline_type="gemini-live-interactions",
            service=None,
            model=GEMINI_LIVE_1_MODEL,
        )
        self.assertTrue(any("manual VAD" in m for m in live1_msgs))

        duplex_msgs = get_disable_vad_status_messages(
            disable_vad=True,
            rehydrate=False,
            pipeline_type="gemini-live-interactions",
            service=None,
            model=GEMINI_LIVE_DUPLEX_1_MODEL,
        )
        self.assertEqual(len(duplex_msgs), 1)
        self.assertIn("Ignored", duplex_msgs[0])

    def test_api_key_resolution(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            self.assertRaisesRegex(OSError, "GOOGLE_API_KEY"),
        ):
            resolve_gemini_live_api_key()

        with patch.dict(os.environ, {"GEMINI_API_KEY": "gem-only"}, clear=True):
            self.assertEqual(resolve_gemini_live_api_key(), "gem-only")

        with patch.dict(
            os.environ,
            {"GOOGLE_API_KEY": "google-primary", "GEMINI_API_KEY": "gem-fallback"},
            clear=True,
        ):
            self.assertEqual(resolve_gemini_live_api_key(), "google-primary")

    def test_thinking_level_validation(self):
        self.assertTrue(is_duplex_model(GEMINI_LIVE_DUPLEX_1_MODEL))
        self.assertFalse(is_duplex_model(GEMINI_LIVE_1_MODEL))

        self.assertIsNone(resolve_gemini_live_thinking_level(GEMINI_LIVE_1_MODEL, ""))
        self.assertEqual(
            resolve_gemini_live_thinking_level(GEMINI_LIVE_1_MODEL, "MINIMAL"), "minimal"
        )
        self.assertEqual(
            resolve_gemini_live_thinking_level(GEMINI_LIVE_DUPLEX_1_MODEL, "Medium"),
            "medium",
        )
        with self.assertRaises(ValueError):
            resolve_gemini_live_thinking_level(GEMINI_LIVE_DUPLEX_1_MODEL, "minimal")
        with self.assertRaises(ValueError):
            resolve_gemini_live_thinking_level(GEMINI_LIVE_1_MODEL, "xhigh")

    def test_tools_schema_conversion(self):
        benchmark = DummyBenchmark()
        tools = convert_tools_schema_to_interactions(benchmark.tools_schema)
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

    def test_pipeline_creates_service_with_expected_payloads(self):
        benchmark = DummyBenchmark()
        with patch.dict(
            os.environ,
            {"GOOGLE_API_KEY": "test-key", "GEMINI_LIVE_THINKING_LEVEL": "low"},
            clear=True,
        ):
            live_pipeline = GeminiLiveInteractionsPipeline(benchmark)
            live_pipeline.model_name = GEMINI_LIVE_1_MODEL
            live_llm = live_pipeline._create_llm(None, GEMINI_LIVE_1_MODEL)
            live_payload = live_llm.build_create_interaction_payload()
            self.assertEqual(live_payload["event_type"], "interaction.create")
            self.assertEqual(live_payload["model"], GEMINI_LIVE_1_MODEL)
            self.assertIs(live_payload["store"], False)
            self.assertEqual(live_payload["generation_config"]["thinking_level"], "low")
            self.assertEqual(
                live_payload["generation_config"]["speech_config"],
                [{"voice": GEMINI_DEFAULT_VOICE, "language": GEMINI_DEFAULT_LANGUAGE}],
            )
            self.assertEqual(
                live_payload["generation_config"]["audio_config"],
                {"input_stream": "audio/pcm;rate=16000", "vad_mode": "auto"},
            )
            self.assertEqual(len(live_payload["tools"]), 1)

            duplex_pipeline = GeminiLiveInteractionsPipeline(benchmark)
            duplex_pipeline.model_name = GEMINI_LIVE_DUPLEX_1_MODEL
            duplex_pipeline._disable_vad = True  # Must be ignored for Duplex 1
            duplex_llm = duplex_pipeline._create_llm(None, GEMINI_LIVE_DUPLEX_1_MODEL)
            duplex_payload = duplex_llm.build_create_interaction_payload()
            self.assertEqual(duplex_payload["model"], GEMINI_LIVE_DUPLEX_1_MODEL)
            self.assertNotIn("vad_mode", duplex_payload["generation_config"]["audio_config"])
            self.assertEqual(duplex_llm.base_url, GEMINI_LIVE_INTERACTIONS_DEFAULT_URL)


class GeminiLiveInteractionsAudioHelperTests(unittest.TestCase):
    def test_prepare_pcm16_resamples_and_downmixes(self):
        pcm_24k = make_sine_pcm16(sample_rate=24000, duration_secs=0.1)
        out_16k = prepare_gemini_input_pcm16(pcm_24k, sample_rate=24000, num_channels=1)
        expected_samples = round((len(pcm_24k) // 2) * GEMINI_INPUT_SAMPLE_RATE / 24000)
        self.assertEqual(len(out_16k), expected_samples * 2)

        stereo = struct.pack("<4h", 1000, 3000, -1000, -3000)
        mono = prepare_gemini_input_pcm16(stereo, sample_rate=16000, num_channels=2)
        self.assertEqual(struct.unpack("<2h", mono), (2000, -2000))

        odd = b"\x01\x00\x02\x00\x99"
        aligned = prepare_gemini_input_pcm16(odd, sample_rate=16000, num_channels=1)
        self.assertEqual(aligned, b"\x01\x00\x02\x00")

    def test_tiny_zero_and_audibility_helpers(self):
        self.assertTrue(is_tiny_zero_pcm_chunk(b""))
        self.assertTrue(is_tiny_zero_pcm_chunk(b"\x00\x00"))
        self.assertTrue(is_tiny_zero_pcm_chunk(b"\x00\x00\x00\x00"))
        self.assertFalse(is_tiny_zero_pcm_chunk(b"\x01\x00"))
        self.assertFalse(is_tiny_zero_pcm_chunk(bytes(320)))

        silence = bytes(2400)
        tone = make_sine_pcm16(sample_rate=24000, duration_secs=0.05, amplitude=8000)
        self.assertFalse(is_audible_pcm16(silence))
        self.assertTrue(is_audible_pcm16(tone))


class GeminiLiveInteractionsProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_input_audio_buffering_and_manual_vad(self):
        service = make_service(
            model=GEMINI_LIVE_1_MODEL,
            manual_vad=True,
            input_chunk_bytes=640,
        )
        ws = FakeWebSocket()
        service._websocket = ws
        service._api_session_ready = True
        service.begin_turn(time.monotonic() + 2.0)

        pcm_16k = make_sine_pcm16(sample_rate=16000, duration_secs=0.05)  # 1600 bytes
        await service.process_frame(
            InputAudioRawFrame(audio=pcm_16k, sample_rate=16000, num_channels=1),
            direction=None,
        )
        # First event must be activity_start, followed by 2 full 640-byte chunks (320 buffered).
        self.assertEqual(ws.sent[0], {"event_type": "input.audio.activity_start"})
        self.assertEqual(ws.sent[1]["event_type"], "input.audio.append")
        self.assertEqual(ws.sent[2]["event_type"], "input.audio.append")
        self.assertEqual(len(ws.sent), 3)

        await service.process_frame(UserStoppedSpeakingFrame(), direction=None)
        # Remaining 320 bytes flushed, then activity_end sent.
        self.assertEqual(ws.sent[3]["event_type"], "input.audio.append")
        self.assertEqual(len(base64.b64decode(ws.sent[3]["data"])), 320)
        self.assertEqual(ws.sent[4], {"event_type": "input.audio.activity_end"})

    async def test_duplex_rms_gates_silence_and_filters_transcripts(self):
        service = make_service(model=GEMINI_LIVE_DUPLEX_1_MODEL)
        service.begin_turn(time.monotonic() - 0.1)  # User speech already finished

        silence_b64 = base64.b64encode(bytes(2400)).decode("ascii")
        tone_b64 = base64.b64encode(
            make_sine_pcm16(sample_rate=GEMINI_OUTPUT_SAMPLE_RATE, duration_secs=0.05)
        ).decode("ascii")

        # Initial background silence must not start TTS or emit audio frames.
        await service._handle_output_audio_append(
            {"event_type": "output.audio.append", "data": silence_b64}
        )
        self.assertEqual(service.pushed_frames, [])

        # User transcripts and interim model transcripts must be ignored.
        await service._handle_transcript_event(
            "output.transcript.start",
            {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
        )
        await service._handle_transcript_event(
            "output.transcript.delta",
            {
                "event_type": "output.transcript.delta",
                "transcript_id": "u1",
                "transcription_type": "final",
                "text": "User speech should be ignored",
            },
        )
        await service._handle_transcript_event(
            "output.transcript.start",
            {"event_type": "output.transcript.start", "transcript_id": "m1", "source": "model"},
        )
        await service._handle_transcript_event(
            "output.transcript.delta",
            {
                "event_type": "output.transcript.delta",
                "transcript_id": "m1",
                "transcription_type": "interim",
                "text": "Draft",
            },
        )
        self.assertEqual(service.pushed_frames, [])

        # Audible tone + final model transcript must emit TTS frames.
        await service._handle_output_audio_append(
            {"event_type": "output.audio.append", "data": tone_b64}
        )
        await service._handle_transcript_event(
            "output.transcript.delta",
            {
                "event_type": "output.transcript.delta",
                "transcript_id": "m1",
                "transcription_type": "final",
                "text": "I can help with that.",
            },
        )
        await service._handle_transcript_event(
            "output.transcript.stop",
            {"event_type": "output.transcript.stop", "transcript_id": "m1"},
        )
        await asyncio.sleep(0.08)

        frame_types = [type(f) for f in service.pushed_frames]
        self.assertIn(LLMFullResponseStartFrame, frame_types)
        self.assertIn(TTSStartedFrame, frame_types)
        self.assertIn(TTSAudioRawFrame, frame_types)
        self.assertIn(TTSTextFrame, frame_types)
        self.assertIn(TTSStoppedFrame, frame_types)
        self.assertIn(LLMFullResponseEndFrame, frame_types)

        text_frames = [f.text for f in service.pushed_frames if isinstance(f, TTSTextFrame)]
        self.assertEqual(text_frames, ["I can help with that."])

    async def test_function_call_executes_and_sends_function_result(self):
        executed = []
        service = make_service(
            model=GEMINI_LIVE_1_MODEL,
            get_last_tool_result=lambda: {"slots": ["09:00", "14:00"]},
        )
        ws = FakeWebSocket()
        service._websocket = ws

        async def fake_run_calls(calls):
            executed.extend(calls)

        service.run_function_calls = fake_run_calls

        await service._handle_function_call(
            {
                "event_type": "function_call",
                "call_id": "fc_42",
                "name": "check_availability",
                "arguments": {"date": "2025-01-16"},
            }
        )

        self.assertEqual(len(executed), 1)
        self.assertEqual(executed[0].function_name, "check_availability")
        self.assertEqual(executed[0].tool_call_id, "fc_42")
        self.assertEqual(executed[0].arguments, {"date": "2025-01-16"})
        self.assertEqual(
            ws.sent,
            [
                {
                    "event_type": "function_result",
                    "call_id": "fc_42",
                    "name": "check_availability",
                    "is_error": False,
                    "result": {"slots": ["09:00", "14:00"]},
                }
            ],
        )

    async def test_function_call_waits_for_async_pipecat_handler_result_no_stale_race(self):
        """Verify each tool call sends its own async handler result, never a prior call's."""
        last_result = {"status": "stale_initial"}
        service = make_service(
            model=GEMINI_LIVE_1_MODEL,
            get_last_tool_result=lambda: last_result,
        )
        ws = FakeWebSocket()
        service._websocket = ws
        service.create_task = lambda coro, **kw: asyncio.create_task(coro)

        async def fake_cancel_task(task):
            task.cancel()

        service.cancel_task = fake_cancel_task

        async def async_catchall(params):
            await asyncio.sleep(0.02)
            nonlocal last_result
            if params.function_name == "book_hotel":
                last_result = {"status": "not_available", "reason": "early_call"}
            else:
                last_result = {"status": "sent", "message_id": "MSG-4402"}
            await params.result_callback(last_result)

        service.register_function(None, async_catchall)

        await service._handle_function_call(
            {
                "event_type": "function_call",
                "call_id": "fc_1",
                "name": "book_hotel",
                "arguments": {"hotel": "Manhattan House"},
            }
        )
        await service._handle_function_call(
            {
                "event_type": "function_call",
                "call_id": "fc_2",
                "name": "send_email",
                "arguments": {"to": "alex@example.com"},
            }
        )

        self.assertEqual(
            ws.sent,
            [
                {
                    "event_type": "function_result",
                    "call_id": "fc_1",
                    "name": "book_hotel",
                    "is_error": False,
                    "result": {"status": "not_available", "reason": "early_call"},
                },
                {
                    "event_type": "function_result",
                    "call_id": "fc_2",
                    "name": "send_email",
                    "is_error": False,
                    "result": {"status": "sent", "message_id": "MSG-4402"},
                },
            ],
        )

    async def test_requires_reconnection_reconnects_same_interaction(self):
        service = make_service(model=GEMINI_LIVE_DUPLEX_1_MODEL)
        service._interaction_id = "int_existing_77"
        ws = FakeWebSocket(
            messages=[{"event_type": "interaction.requires_reconnection"}],
            close_code=1000,
        )
        service._websocket = ws
        service._reconnect = AsyncMock()

        await service._receive_task_handler()

        service._reconnect.assert_awaited_once_with(same_interaction=True)

    async def test_reconnect_retries_after_connect_failure_and_recovers(self):
        reconnected = []
        service = make_service(
            model=GEMINI_LIVE_1_MODEL,
            max_reconnect_attempts=3,
            on_reconnected=lambda: reconnected.append(True),
        )
        attempts = {"n": 0}

        async def flaky_connect(*, reconnect_existing=False, emit_error=True):
            attempts["n"] += 1
            if attempts["n"] < 2:
                return False
            service._api_session_ready = True
            service._session_ready_event.set()
            return True

        service._connect = flaky_connect
        with patch("audio_arena.pipelines.gemini_live_interactions.asyncio.sleep", AsyncMock()):
            await service._reconnect(same_interaction=False)

        self.assertEqual(attempts["n"], 2)
        self.assertEqual(service._consecutive_reconnect_failures, 0)
        self.assertEqual(reconnected, [True])
        self.assertEqual(service.pushed_errors, [])

    async def test_reconnect_exhausts_attempts_and_pushes_error(self):
        service = make_service(
            model=GEMINI_LIVE_1_MODEL,
            max_reconnect_attempts=2,
        )
        service._connect = AsyncMock(return_value=False)
        with patch("audio_arena.pipelines.gemini_live_interactions.asyncio.sleep", AsyncMock()):
            await service._reconnect(same_interaction=False)

        self.assertEqual(service._connect.await_count, 2)
        self.assertEqual(service._consecutive_reconnect_failures, 2)
        self.assertEqual(len(service.pushed_errors), 1)
        self.assertIn("2 consecutive attempts", service.pushed_errors[0])

    async def test_fatal_error_pushes_error_and_stops_loop(self):
        service = make_service(model=GEMINI_LIVE_DUPLEX_1_MODEL)
        keep_open = await service._handle_error_event(
            {
                "event_type": "error",
                "error": {"code": "invalid_argument", "message": "minimal thinking unsupported"},
            }
        )
        self.assertFalse(keep_open)
        self.assertTrue(service._fatal_error)
        self.assertEqual(len(service.pushed_errors), 1)

    async def test_turn_gate_handles_late_transcript_when_bot_not_speaking(self):
        received = []

        async def on_ready(text: str):
            received.append(text)

        gate = GeminiLiveInteractionsTurnGate(
            on_turn_ready=on_ready,
            audio_drain_delay=0.01,
        )
        gate._bot_speaking = False
        gate.set_pending_transcript("Booked for Tuesday at 2 PM.")
        await asyncio.sleep(0.05)
        self.assertEqual(received, ["Booked for Tuesday at 2 PM."])

    async def test_can_generate_metrics_and_audio_buffer_no_double_pad(self):
        service = make_service(model=GEMINI_LIVE_1_MODEL)
        self.assertTrue(service.can_generate_metrics())

        buf = WallClockAlignedAudioBufferProcessor(sample_rate=24000, num_channels=2)
        target = bytearray(b"\x01\x02")
        buf._sync_buffer_to_position(target, 100)
        self.assertEqual(bytes(target), b"\x01\x02")

    async def test_duplex_does_not_cutoff_pre_tool_filler_before_post_tool_speech(self):
        service = make_service(
            model=GEMINI_LIVE_DUPLEX_1_MODEL,
            duplex_silence_passthrough_secs=0.01,
            duplex_turn_settle_secs=0.03,
            get_last_tool_result=lambda: {"slots": ["09:00", "15:15"]},
        )
        ws = FakeWebSocket()
        service._websocket = ws
        service.run_function_calls = AsyncMock()
        service.begin_turn(time.monotonic() - 0.1)

        tone_b64 = base64.b64encode(
            make_sine_pcm16(sample_rate=GEMINI_OUTPUT_SAMPLE_RATE, duration_secs=0.05)
        ).decode("ascii")
        silence_b64 = base64.b64encode(bytes(2400)).decode("ascii")

        # 1. Pre-tool filler speech
        await service._handle_output_audio_append(
            {"event_type": "output.audio.append", "data": tone_b64}
        )
        await service._handle_transcript_event(
            "output.transcript.start",
            {"event_type": "output.transcript.start", "transcript_id": "m1", "source": "model"},
        )
        await service._handle_transcript_event(
            "output.transcript.delta",
            {
                "event_type": "output.transcript.delta",
                "transcript_id": "m1",
                "transcription_type": "final",
                "text": "Let me check Monday availability.",
            },
        )
        # 2. Tool call executes & server enters in_progress
        await service._handle_function_call(
            {
                "event_type": "function_call",
                "call_id": "fc_9",
                "name": "check_availability",
                "arguments": {"date": "2025-01-13"},
            }
        )
        await service._handle_status_update(
            {"event_type": "interaction.status_update", "status": "in_progress"}
        )
        # 3. Continuous silence chunks arrive while model digests tool result
        await asyncio.sleep(0.02)
        await service._handle_output_audio_append(
            {"event_type": "output.audio.append", "data": silence_b64}
        )
        await asyncio.sleep(0.06)
        # Must NOT have prematurely flushed on pre-tool silence!
        self.assertFalse(
            any(isinstance(f, TTSStoppedFrame) for f in service.pushed_frames)
        )

        # 4. Post-tool answer arrives and settles
        await service._handle_output_audio_append(
            {"event_type": "output.audio.append", "data": tone_b64}
        )
        await service._handle_transcript_event(
            "output.transcript.delta",
            {
                "event_type": "output.transcript.delta",
                "transcript_id": "m1",
                "transcription_type": "final",
                "text": " Dr. Perry has 9:00 AM and Dr. Barry has 3:15 PM.",
            },
        )
        await service._handle_transcript_event(
            "output.transcript.stop",
            {"event_type": "output.transcript.stop", "transcript_id": "m1"},
        )
        await asyncio.sleep(0.08)

        self.assertTrue(
            any(isinstance(f, TTSStoppedFrame) for f in service.pushed_frames)
        )
        full_text = "".join(
            f.text for f in service.pushed_frames if isinstance(f, TTSTextFrame)
        )
        self.assertIn("Let me check Monday availability.", full_text)
        self.assertIn("Dr. Perry has 9:00 AM", full_text)

    async def test_end_to_end_loopback_websocket_roundtrip(self):
        received_headers = {}
        received_events = []
        tone_b64 = base64.b64encode(
            make_sine_pcm16(sample_rate=GEMINI_OUTPUT_SAMPLE_RATE, duration_secs=0.05)
        ).decode("ascii")

        async def fake_gemini_server(ws):
            received_headers.update(
                {k.lower(): v for k, v in ws.request.headers.items()}
            )
            async for raw in ws:
                msg = json.loads(raw)
                received_events.append(msg)
                etype = msg.get("event_type")
                if etype == "interaction.create":
                    await ws.send(
                        json.dumps(
                            {
                                "event_type": "interaction.created",
                                "interaction_id": "int_live_123",
                            }
                        )
                    )
                elif etype == "input.audio.append":
                    # Trigger a tool call on first audio chunk.
                    if sum(1 for e in received_events if e.get("event_type") == "input.audio.append") == 1:
                        await ws.send(
                            json.dumps(
                                {
                                    "event_type": "interaction.status_update",
                                    "status": "requires_action",
                                }
                            )
                        )
                        await ws.send(
                            json.dumps(
                                {
                                    "event_type": "function_call",
                                    "call_id": "call_1",
                                    "name": "check_availability",
                                    "arguments": {"date": "2025-01-16"},
                                }
                            )
                        )
                elif etype == "function_result":
                    await ws.send(
                        json.dumps(
                            {
                                "event_type": "output.audio.start",
                                "stream_id": "out_0",
                                "mime_type": "audio/pcm;rate=24000",
                            }
                        )
                    )
                    # Leading tiny zero chunk should be filtered out.
                    await ws.send(
                        json.dumps(
                            {
                                "event_type": "output.audio.append",
                                "stream_id": "out_0",
                                "data": base64.b64encode(b"\x00\x00").decode("ascii"),
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "event_type": "output.audio.append",
                                "stream_id": "out_0",
                                "data": tone_b64,
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "event_type": "output.transcript.start",
                                "transcript_id": "tr_1",
                                "source": "model",
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "event_type": "output.transcript.delta",
                                "transcript_id": "tr_1",
                                "transcription_type": "final",
                                "text": "Dr. Perry is open at 9 AM.",
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "event_type": "output.transcript.stop",
                                "transcript_id": "tr_1",
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "event_type": "output.audio.stop",
                                "stream_id": "out_0",
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "event_type": "interaction.status_update",
                                "status": "idle",
                                "usage": {
                                    "total_input_tokens": 100,
                                    "total_output_tokens": 40,
                                    "total_tokens": 140,
                                },
                            }
                        )
                    )
                elif etype == "interaction.complete":
                    try:
                        await ws.send(json.dumps({"event_type": "interaction.completed"}))
                        await ws.close(code=1000)
                    except websockets.exceptions.ConnectionClosed:
                        pass
                    return

        async with websockets.serve(fake_gemini_server, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            service = make_service(
                api_key="live-google-secret",
                model=GEMINI_LIVE_1_MODEL,
                base_url=f"ws://127.0.0.1:{port}/v1beta/interactions/live",
                input_chunk_bytes=640,
                get_last_tool_result=lambda: {"slots": ["09:00"]},
            )
            service.create_task = lambda coro, **kw: asyncio.create_task(coro)
            service.run_function_calls = AsyncMock()

            await service._connect()
            ready = await service.wait_for_session_ready(timeout=5.0)
            self.assertTrue(ready)
            self.assertEqual(service._interaction_id, "int_live_123")

            service.begin_turn(time.monotonic() - 0.1)
            audio_16k = make_sine_pcm16(sample_rate=16000, duration_secs=0.05)
            await service.process_frame(
                InputAudioRawFrame(audio=audio_16k, sample_rate=16000, num_channels=1),
                direction=None,
            )

            for _ in range(50):
                if any(isinstance(f, LLMFullResponseEndFrame) for f in service.pushed_frames):
                    break
                await asyncio.sleep(0.02)

            await service._disconnect()

        self.assertEqual(received_headers.get("x-goog-api-key"), "live-google-secret")
        self.assertEqual(received_events[0]["event_type"], "interaction.create")
        self.assertTrue(
            any(e.get("event_type") == "function_result" for e in received_events)
        )
        self.assertEqual(
            [f.text for f in service.pushed_frames if isinstance(f, TTSTextFrame)],
            ["Dr. Perry is open at 9 AM."],
        )
        audio_frames = [f for f in service.pushed_frames if isinstance(f, TTSAudioRawFrame)]
        self.assertEqual(len(audio_frames), 1)
        self.assertEqual(audio_frames[0].sample_rate, GEMINI_OUTPUT_SAMPLE_RATE)
        self.assertEqual(len(service.recorded_usage), 1)
        self.assertEqual(service.recorded_usage[0].total_tokens, 140)


if __name__ == "__main__":
    unittest.main()
