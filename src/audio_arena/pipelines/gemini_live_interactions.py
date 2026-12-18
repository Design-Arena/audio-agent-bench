"""Gemini Live Interactions pipeline for Gemini Live 1 and Gemini Live Duplex 1.

Endpoint & protocol reference:
    https://aistudio.google.com/docs/live-api/live-interactions
    https://aistudio.google.com/docs/live-api/duplex

Supports Google's Live Interactions WebSocket API (``v1beta``) at
``wss://generativelanguage.googleapis.com/v1beta/interactions/live`` for both:

- ``gemini-live-1``: Turn-based conversational audio-visual model supporting
  auto or manual VAD, configurable ``thinking_level`` (``minimal``/``low``/
  ``medium``/``high``), async tool calling, and ``output.audio.stop`` +
  ``interaction.status_update`` (``idle``) turn completion.
- ``gemini-live-duplex-1``: Full-duplex overlapping audio-visual model
  (Live Interactions API only; ``BidiGenerateContent`` is unsupported)
  requiring continuous 16 kHz mono PCM16 + zero-PCM keepalive, RMS-gated
  continuous 24 kHz output audio, async tool calling, and ``thinking_level``
  in ``low``/``medium``/``high`` (``minimal`` is rejected).

Usage:
    uv run audio-arena run appointment_bench --model gemini-live-1
    uv run audio-arena run appointment_bench --model gemini-live-duplex-1
    uv run audio-arena run appointment_bench --model gemini-live-duplex-1 --rehydrate --parallel 4
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import websockets
from loguru import logger
from pipecat.frames.frames import (
    AggregationType,
    CancelFrame,
    EndFrame,
    Frame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    OutputAudioRawFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallFromLLM, LLMService

from audio_arena.pipelines.realtime import RealtimePipeline, TurnGate
from audio_arena.processors.tool_call_recorder import ToolCallRecorder

GEMINI_LIVE_INTERACTIONS_DEFAULT_URL = (
    "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
)
GEMINI_LIVE_1_MODEL = "gemini-live-1"
GEMINI_LIVE_DUPLEX_1_MODEL = "gemini-live-duplex-1"

GEMINI_INPUT_SAMPLE_RATE = 16000
GEMINI_OUTPUT_SAMPLE_RATE = 24000
GEMINI_CHANNELS = 1
GEMINI_SAMPLE_WIDTH = 2  # 16-bit signed little-endian PCM
# 100 ms of 16 kHz, 16-bit mono PCM (3,200 bytes) — matches Google's
# Live Interactions WebSocket quickstart and Duplex 1 keepalive guidance.
GEMINI_INPUT_CHUNK_BYTES = 3200
GEMINI_DEFAULT_VOICE = "Fola"
GEMINI_DEFAULT_LANGUAGE = "en-US"

VALID_THINKING_LEVELS_LIVE_1 = frozenset({"minimal", "low", "medium", "high"})
VALID_THINKING_LEVELS_DUPLEX_1 = frozenset({"low", "medium", "high"})

# Official verbatim Duplex 1 system-instruction tuning presets (optional opt-in
# via GEMINI_DUPLEX_TUNING; omitted by default to measure raw model behavior).
DUPLEX_BACKCHANNEL_LOW = (
    "Model backchannel frequency: LOW.\n"
    '- Do not emit mid-turn backchannels (e.g., "mm-hmm", "yeah", "right") '
    "while the user is speaking; remain completely silent until the user "
    "finishes their turn (unless explicitly asked to echo or confirm)."
)

_FATAL_ERROR_CODES = frozenset(
    {
        "unauthenticated",
        "permission_denied",
        "invalid_argument",
        "not_found",
        "failed_precondition",
        "quota_exceeded",
        "billing_not_active",
    }
)

_RETRYABLE_ERROR_CODES = frozenset(
    {
        "rate_limit_exceeded",
        "too_many_requests",
        "resource_exhausted",
        "unavailable",
        "internal",
        "deadline_exceeded",
        "session_idle_timeout",
    }
)


def is_duplex_model(model: str) -> bool:
    """Return True when *model* targets Gemini Live Duplex."""
    return "duplex" in model.lower()


def resolve_gemini_live_api_key() -> str:
    """Resolve Google / Gemini API key from environment."""
    api_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise OSError(
            "GOOGLE_API_KEY (or GEMINI_API_KEY) environment variable is required "
            "for Gemini Live Interactions models"
        )
    return api_key


def resolve_gemini_live_base_url() -> str:
    """Resolve the Live Interactions WebSocket URL."""
    override = os.getenv("GEMINI_LIVE_INTERACTIONS_URL", "").strip()
    return override or GEMINI_LIVE_INTERACTIONS_DEFAULT_URL


def resolve_gemini_live_thinking_level(
    model: str,
    raw_level: str | None = None,
) -> str | None:
    """Validate and normalize ``thinking_level`` for Live Interactions (lowercase).

    Returns ``None`` when unset so the server applies its model default
    (``"minimal"`` on ``gemini-live-1``, ``"medium"`` on ``gemini-live-duplex-1``).
    """
    value = (
        raw_level
        if raw_level is not None
        else os.getenv("GEMINI_LIVE_THINKING_LEVEL")
    )
    if value is None or value.strip() == "":
        return None

    normalized = value.strip().lower()
    if is_duplex_model(model):
        if normalized not in VALID_THINKING_LEVELS_DUPLEX_1:
            raise ValueError(
                f"GEMINI_LIVE_THINKING_LEVEL for {model} must be one of "
                f"{sorted(VALID_THINKING_LEVELS_DUPLEX_1)}, got {value!r}"
            )
    elif normalized not in VALID_THINKING_LEVELS_LIVE_1:
        raise ValueError(
            f"GEMINI_LIVE_THINKING_LEVEL for {model} must be one of "
            f"{sorted(VALID_THINKING_LEVELS_LIVE_1)}, got {value!r}"
        )
    return normalized


def convert_tools_schema_to_interactions(tools_schema: Any) -> list[dict[str, Any]]:
    """Convert Pipecat ``ToolsSchema`` (or tool list) to Live Interactions function tools."""
    if not tools_schema:
        return []

    raw_tools = (
        getattr(tools_schema, "standard_tools", None)
        if not isinstance(tools_schema, list)
        else tools_schema
    )
    if not raw_tools:
        return []

    converted: list[dict[str, Any]] = []
    for tool in raw_tools:
        if isinstance(tool, dict):
            if tool.get("type") == "google_search":
                converted.append({"type": "google_search"})
                continue
            fn = tool.get("function", tool)
            name = fn.get("name")
            if not name:
                continue
            params = fn.get("parameters") or {
                "type": "object",
                "properties": dict(fn.get("properties") or {}),
                "required": list(fn.get("required") or []),
            }
            converted.append(
                {
                    "type": "function",
                    "name": name,
                    "description": fn.get("description") or "",
                    "parameters": params,
                }
            )
            continue

        name = getattr(tool, "name", None)
        if not name:
            continue
        description = getattr(tool, "description", "") or ""
        properties = dict(getattr(tool, "properties", None) or {})
        required = list(getattr(tool, "required", None) or [])
        converted.append(
            {
                "type": "function",
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            }
        )

    return converted


def _downmix_pcm16_to_mono(pcm_bytes: bytes, num_channels: int) -> bytes:
    """Downmix interleaved 16-bit PCM audio to mono by averaging channels."""
    if num_channels <= 1 or not pcm_bytes:
        return pcm_bytes
    frame_width = num_channels * GEMINI_SAMPLE_WIDTH
    usable_len = (len(pcm_bytes) // frame_width) * frame_width
    if usable_len == 0:
        return b""
    samples = np.frombuffer(pcm_bytes[:usable_len], dtype=np.int16).reshape(
        -1, num_channels
    )
    mono = np.mean(samples.astype(np.float32), axis=1)
    return np.clip(np.rint(mono), -32768, 32767).astype(np.int16).tobytes()


def _resample_pcm16(pcm_bytes: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Linear-interpolation resample of 16-bit mono PCM."""
    if src_rate == dst_rate or not pcm_bytes:
        return pcm_bytes
    usable_len = len(pcm_bytes) & ~1
    if usable_len == 0:
        return b""
    samples = np.frombuffer(pcm_bytes[:usable_len], dtype=np.int16).astype(np.float64)
    n_src = samples.size
    if n_src == 0:
        return b""
    n_dst = max(1, round(n_src * dst_rate / src_rate))
    if n_src == 1:
        resampled: np.ndarray = np.full(n_dst, samples[0], dtype=np.float64)
    else:
        src_x = np.arange(n_src, dtype=np.float64)
        dst_x = np.linspace(0.0, n_src - 1, num=n_dst, dtype=np.float64)
        resampled = np.interp(dst_x, src_x, samples)
    return np.clip(np.rint(resampled), -32768, 32767).astype(np.int16).tobytes()


def prepare_gemini_input_pcm16(
    pcm_bytes: bytes,
    *,
    sample_rate: int,
    num_channels: int = 1,
    target_rate: int = GEMINI_INPUT_SAMPLE_RATE,
) -> bytes:
    """Normalize raw PCM16 bytes to 16 kHz mono whole-sample PCM16."""
    if not pcm_bytes:
        return b""
    mono = _downmix_pcm16_to_mono(pcm_bytes, num_channels)
    if not mono:
        return b""
    usable_len = len(mono) & ~1
    if usable_len == 0:
        return b""
    mono = mono[:usable_len]
    if sample_rate != target_rate:
        mono = _resample_pcm16(mono, sample_rate, target_rate)
    return mono


def is_tiny_zero_pcm_chunk(pcm_bytes: bytes) -> bool:
    """Return True for empty or <= 4-byte all-zero leading PCM chunks."""
    if not pcm_bytes:
        return True
    return len(pcm_bytes) <= 4 and not any(pcm_bytes)


def is_audible_pcm16(pcm_bytes: bytes, rms_threshold_db: float = -52.0) -> bool:
    """Return True when a 16-bit PCM chunk has RMS energy above *rms_threshold_db*."""
    usable_len = len(pcm_bytes) & ~1
    if usable_len == 0:
        return False
    samples = np.frombuffer(pcm_bytes[:usable_len], dtype=np.int16)
    if samples.size == 0:
        return False
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    if rms < 1.0:
        return False
    db = 20.0 * float(np.log10(rms / 32768.0))
    return db > rms_threshold_db


def _safe_parse_tool_args(raw_args: Any) -> dict[str, Any]:
    """Normalize ``function_call.arguments`` into a dict."""
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"raw": raw_args}
    return {"value": raw_args}


class GeminiLiveInteractionsTurnGate(TurnGate):
    """TurnGate variant that avoids deadlocking if transcript flushes after BotStoppedSpeaking.

    In full-duplex or thinking-enabled Live Interactions runs, the debounced
    ``TTSStoppedFrame`` flush can occasionally arrive right after
    ``NullAudioOutputTransport`` already emitted ``BotStoppedSpeakingFrame``.
    When that happens, schedule ``_delayed_turn_end`` immediately rather than
    waiting forever for another ``BotStoppedSpeakingFrame``.
    """

    def set_pending_transcript(self, text: str):
        super().set_pending_transcript(text)
        if not self._bot_speaking and self._pending_transcript is not None:
            pending = self._pending_transcript
            self._pending_transcript = None
            if self._turn_end_task and not self._turn_end_task.done():
                self._turn_end_task.cancel()
            if self._no_response_check_task and not self._no_response_check_task.done():
                self._no_response_check_task.cancel()
                self._no_response_check_task = None
            logger.info(
                "[GeminiTurnGate] Transcript arrived while bot not speaking; "
                "scheduling delayed turn end"
            )
            self._turn_end_task = asyncio.create_task(self._delayed_turn_end(pending))


class GeminiLiveInteractionsLLMService(LLMService):
    """WebSocket client for Google's Live Interactions API (``v1beta``).

    Supports both ``gemini-live-1`` (turn-based) and ``gemini-live-duplex-1``
    (full-duplex) over ``wss://generativelanguage.googleapis.com/v1beta/interactions/live``.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        system_instruction: str = "",
        tools_payload: list[dict[str, Any]] | None = None,
        base_url: str = GEMINI_LIVE_INTERACTIONS_DEFAULT_URL,
        voice: str = GEMINI_DEFAULT_VOICE,
        language: str = GEMINI_DEFAULT_LANGUAGE,
        thinking_level: str | None = None,
        manual_vad: bool = False,
        input_chunk_bytes: int = GEMINI_INPUT_CHUNK_BYTES,
        duplex_silence_rms_db: float = -52.0,
        duplex_silence_passthrough_secs: float = 0.8,
        duplex_turn_settle_secs: float = 1.6,
        live1_idle_flush_delay_secs: float = 0.25,
        live1_audio_stop_fallback_secs: float = 2.0,
        get_last_tool_result: Callable[[], dict[str, Any]] | None = None,
        on_reconnecting: Callable[[], None] | None = None,
        on_reconnected: Callable[[], None] | None = None,
        max_reconnect_attempts: int = 5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._api_key = api_key
        self._model_name = model
        self._is_duplex = is_duplex_model(model)
        self._system_instruction = system_instruction
        self._tools_payload = list(tools_payload or [])
        self.base_url = base_url
        self._voice = voice
        self._language = language
        self._thinking_level = thinking_level
        self._manual_vad = bool(manual_vad and not self._is_duplex)
        self._input_chunk_bytes = max(320, int(input_chunk_bytes))
        self._duplex_silence_rms_db = duplex_silence_rms_db
        self._duplex_silence_passthrough_secs = duplex_silence_passthrough_secs
        self._duplex_turn_settle_secs = duplex_turn_settle_secs
        self._live1_idle_flush_delay_secs = live1_idle_flush_delay_secs
        self._live1_audio_stop_fallback_secs = live1_audio_stop_fallback_secs
        self._get_last_tool_result = get_last_tool_result
        self._on_reconnecting = on_reconnecting
        self._on_reconnected = on_reconnected
        self._max_reconnect_attempts = max_reconnect_attempts

        self._context: LLMContext | None = None
        self._websocket: Any = None
        self._receive_task: asyncio.Task | None = None
        self._keepalive_task: asyncio.Task | None = None
        self._flush_task: asyncio.Task | None = None
        self._ws_send_lock = asyncio.Lock()

        self._disconnecting = False
        self._fatal_error = False
        self._api_session_ready = False
        self._session_ready_event = asyncio.Event()
        self._interaction_id: str | None = None
        self._interaction_status: str = "idle"
        self._should_reconnect_same_interaction = False
        self._should_reconnect_fresh_session = False
        self._reconnect_backoff_secs = 0.0
        self._consecutive_reconnect_failures = 0

        # Input audio buffering (16 kHz mono PCM16)
        self._input_pcm_buf = bytearray()
        self._last_audio_send_monotonic: float = 0.0
        self._manual_activity_open = False
        self._zero_chunk_b64 = base64.b64encode(bytes(self._input_chunk_bytes)).decode(
            "ascii"
        )

        # Turn / output state
        self._turn_user_audio_end_time: float = 0.0
        self._response_active = False
        self._tts_active = False
        self._saw_audible_audio_in_turn = False
        self._saw_model_transcript_in_turn = False
        self._saw_model_output_after_user_end = False
        self._audio_stream_stopped = False
        self._in_flight_tool_calls = 0
        self._awaiting_post_tool_response = False
        self._last_tool_result_monotonic: float = 0.0
        self._post_tool_fallback_secs: float = 10.0
        self._last_audible_audio_monotonic: float = 0.0
        self._last_model_activity_monotonic: float = 0.0
        self._open_transcripts: dict[str, str] = {}
        self._last_cumulative_tokens: int = 0
        self._pending_tool_futures: dict[str, asyncio.Future[Any]] = {}

    def can_generate_metrics(self) -> bool:
        """Enable Pipecat TTFB, processing, and LLM usage metrics frames."""
        return True

    async def broadcast_frame(self, frame_cls: type[Frame], **kwargs):
        await super().broadcast_frame(frame_cls, **kwargs)
        if frame_cls is FunctionCallResultFrame:
            tracking_id = str(kwargs.get("tool_call_id") or "")
            fut = self._pending_tool_futures.get(tracking_id)
            if fut is not None and not fut.done():
                fut.set_result(kwargs.get("result"))

    def set_context(self, context: LLMContext) -> None:
        """Attach the benchmark LLMContext so tool execution always has context."""
        self._context = context

    def set_system_instruction(self, instruction: str) -> None:
        """Update system instruction (used before fresh reconnects)."""
        self._system_instruction = instruction

    def begin_turn(self, user_audio_end_time: float = 0.0) -> None:
        """Reset per-turn tracking right before a user turn's audio is queued."""
        self._cancel_flush_task()
        self._turn_user_audio_end_time = user_audio_end_time
        self._response_active = False
        self._tts_active = False
        self._saw_audible_audio_in_turn = False
        self._saw_model_transcript_in_turn = False
        self._saw_model_output_after_user_end = False
        self._audio_stream_stopped = False
        self._awaiting_post_tool_response = False
        self._last_tool_result_monotonic = 0.0
        self._last_audible_audio_monotonic = 0.0
        self._last_model_activity_monotonic = 0.0
        self._input_pcm_buf.clear()
        if self._manual_vad:
            self._manual_activity_open = False

    def build_create_interaction_payload(self) -> dict[str, Any]:
        """Build the ``interaction.create`` WebSocket payload."""
        audio_config: dict[str, Any] = {
            "input_stream": f"audio/pcm;rate={GEMINI_INPUT_SAMPLE_RATE}",
        }
        if not self._is_duplex:
            audio_config["vad_mode"] = "manual" if self._manual_vad else "auto"

        generation_config: dict[str, Any] = {
            "speech_config": [{"voice": self._voice, "language": self._language}],
            "audio_config": audio_config,
        }
        if self._thinking_level is not None:
            generation_config["thinking_level"] = self._thinking_level

        payload: dict[str, Any] = {
            "event_type": "interaction.create",
            "model": self._model_name,
            "store": False,
            "system_instruction": self._system_instruction,
            "generation_config": generation_config,
        }
        if self._tools_payload:
            payload["tools"] = self._tools_payload
        return payload

    async def wait_for_session_ready(self, timeout: float = 15.0) -> bool:
        """Wait until ``interaction.created`` or ``interaction.connected`` arrives."""
        if self._api_session_ready:
            return True
        try:
            await asyncio.wait_for(self._session_ready_event.wait(), timeout=timeout)
            return True
        except TimeoutError:
            logger.warning(
                f"[GeminiLiveInteractions] Timed out after {timeout:.1f}s waiting for session ready"
            )
            return False

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self._connect()

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._disconnect()

    async def _ws_send(self, payload: dict[str, Any]) -> None:
        ws = self._websocket
        if ws is None or self._disconnecting:
            return
        async with self._ws_send_lock:
            ws = self._websocket
            if ws is None or self._disconnecting:
                return
            await ws.send(json.dumps(payload))

    async def _connect(
        self,
        *,
        reconnect_existing: bool = False,
        emit_error: bool = True,
    ) -> bool:
        try:
            if self._websocket is not None:
                return True
            self._api_session_ready = False
            self._session_ready_event.clear()
            self._websocket = await websockets.connect(
                uri=self.base_url,
                additional_headers={"x-goog-api-key": self._api_key},
                max_size=16 * 1024 * 1024,
            )
            self._receive_task = self.create_task(self._receive_task_handler())

            if reconnect_existing and self._interaction_id:
                logger.info(
                    f"[GeminiLiveInteractions] Reconnecting to interaction {self._interaction_id}"
                )
                await self._ws_send(
                    {
                        "event_type": "interaction.connect",
                        "id": self._interaction_id,
                    }
                )
            else:
                create_payload = self.build_create_interaction_payload()
                logger.info(
                    f"[GeminiLiveInteractions] Sending interaction.create "
                    f"(model={self._model_name}, "
                    f"instructions={len(self._system_instruction)} chars, "
                    f"tools={len(self._tools_payload)}, "
                    f"thinking_level={self._thinking_level or 'default'}, "
                    f"manual_vad={self._manual_vad})"
                )
                await self._ws_send(create_payload)

            if self._is_duplex:
                self._ensure_duplex_keepalive()
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error(f"[GeminiLiveInteractions] Error connecting: {exc}")
            if emit_error:
                await self.push_error(
                    error_msg=f"Gemini Live Interactions connect error: {exc}",
                    exception=exc,
                )
            self._websocket = None
            return False

    async def _disconnect(self) -> None:
        self._disconnecting = True
        self._cancel_flush_task()
        for fut in self._pending_tool_futures.values():
            if not fut.done():
                fut.cancel()
        self._pending_tool_futures.clear()
        if self._keepalive_task and not self._keepalive_task.done():
            self._keepalive_task.cancel()
            try:
                await self._keepalive_task
            except asyncio.CancelledError:
                pass
            self._keepalive_task = None

        ws = self._websocket
        if ws is not None:
            try:
                async with self._ws_send_lock:
                    await asyncio.wait_for(
                        ws.send(json.dumps({"event_type": "interaction.complete"})),
                        timeout=2.0,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"[GeminiLiveInteractions] Ignoring error sending interaction.complete: {exc}")
            try:
                await ws.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"[GeminiLiveInteractions] Ignoring error closing websocket: {exc}")
            self._websocket = None

        if self._receive_task and not self._receive_task.done():
            self._receive_task.cancel()
            try:
                await self._receive_task
            except asyncio.CancelledError:
                pass
            self._receive_task = None

    def _ensure_duplex_keepalive(self) -> None:
        if self._keepalive_task is None or self._keepalive_task.done():
            self._keepalive_task = self.create_task(self._duplex_keepalive_loop())

    async def _duplex_keepalive_loop(self) -> None:
        """Guarantee continuous <= 200 ms zero-PCM chunks on Duplex 1 WebSocket."""
        try:
            while not self._disconnecting:
                await asyncio.sleep(0.15)
                if not self._api_session_ready or self._websocket is None:
                    continue
                now = time.monotonic()
                if now - self._last_audio_send_monotonic >= 0.25:
                    try:
                        await self._ws_send(
                            {
                                "event_type": "input.audio.append",
                                "data": self._zero_chunk_b64,
                            }
                        )
                        self._last_audio_send_monotonic = time.monotonic()
                    except Exception as exc:  # noqa: BLE001
                        logger.debug(
                            f"[GeminiLiveInteractions] Duplex keepalive send stopped: {exc}"
                        )
                        return
        except asyncio.CancelledError:
            pass

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            self._context = frame.context
        elif isinstance(frame, InputAudioRawFrame):
            await self._handle_input_audio(frame)
        elif isinstance(frame, UserStoppedSpeakingFrame):
            await self._handle_user_stopped_speaking()
        elif isinstance(frame, VADUserStoppedSpeakingFrame) and not self._manual_vad:
            await self.start_ttfb_metrics()
            await self.start_processing_metrics()

        await self.push_frame(frame, direction)

    async def _handle_input_audio(self, frame: InputAudioRawFrame) -> None:
        if not self._api_session_ready or self._disconnecting or self._websocket is None:
            return

        pcm = prepare_gemini_input_pcm16(
            frame.audio,
            sample_rate=frame.sample_rate,
            num_channels=frame.num_channels,
            target_rate=GEMINI_INPUT_SAMPLE_RATE,
        )
        if not pcm:
            return

        if self._manual_vad:
            # In manual VAD mode, only open activity once real audio is queued
            # for a turn (not during idle silence after activity_end).
            if self._turn_user_audio_end_time <= 0:
                return
            if not self._manual_activity_open:
                self._manual_activity_open = True
                logger.info("[GeminiLiveInteractions] Sending input.audio.activity_start")
                await self._ws_send({"event_type": "input.audio.activity_start"})

        self._input_pcm_buf.extend(pcm)
        while len(self._input_pcm_buf) >= self._input_chunk_bytes:
            chunk = bytes(self._input_pcm_buf[: self._input_chunk_bytes])
            del self._input_pcm_buf[: self._input_chunk_bytes]
            await self._ws_send(
                {
                    "event_type": "input.audio.append",
                    "data": base64.b64encode(chunk).decode("ascii"),
                }
            )
            self._last_audio_send_monotonic = time.monotonic()

    async def _flush_input_audio_buf(self) -> None:
        if not self._input_pcm_buf or not self._api_session_ready or self._websocket is None:
            self._input_pcm_buf.clear()
            return
        chunk = bytes(self._input_pcm_buf)
        self._input_pcm_buf.clear()
        await self._ws_send(
            {
                "event_type": "input.audio.append",
                "data": base64.b64encode(chunk).decode("ascii"),
            }
        )
        self._last_audio_send_monotonic = time.monotonic()

    async def _handle_user_stopped_speaking(self) -> None:
        if not self._manual_vad:
            return
        if not self._manual_activity_open:
            return
        await self._flush_input_audio_buf()
        self._manual_activity_open = False
        self._turn_user_audio_end_time = 0.0
        logger.info("[GeminiLiveInteractions] Sending input.audio.activity_end")
        await self.start_ttfb_metrics()
        await self.start_processing_metrics()
        await self._ws_send({"event_type": "input.audio.activity_end"})

    def _cancel_flush_task(self) -> None:
        if self._flush_task and not self._flush_task.done():
            self._flush_task.cancel()
        self._flush_task = None

    def _schedule_turn_flush(self, delay_secs: float, *, reason: str) -> None:
        self._cancel_flush_task()
        self._flush_task = asyncio.create_task(
            self._delayed_finish_response(delay_secs, reason=reason)
        )

    async def _delayed_finish_response(self, delay_secs: float, *, reason: str) -> None:
        try:
            if delay_secs > 0:
                await asyncio.sleep(delay_secs)

            # Never prematurely end a turn while user audio is still playing
            # (prevents Duplex 1 mid-turn backchannels from ending the turn early).
            now = time.monotonic()
            if self._turn_user_audio_end_time > 0 and now < self._turn_user_audio_end_time:
                remaining = self._turn_user_audio_end_time - now
                logger.debug(
                    f"[GeminiLiveInteractions] Deferring turn flush ({reason}) by "
                    f"{remaining:.2f}s until user audio ends"
                )
                await asyncio.sleep(remaining + self._duplex_turn_settle_secs)

            if self._in_flight_tool_calls > 0:
                logger.debug(
                    f"[GeminiLiveInteractions] Deferring turn flush ({reason}): "
                    f"{self._in_flight_tool_calls} tool call(s) still in flight"
                )
                return

            if self._interaction_status == "requires_action":
                logger.debug(
                    f"[GeminiLiveInteractions] Deferring turn flush ({reason}): "
                    "status=requires_action"
                )
                return

            if self._awaiting_post_tool_response:
                elapsed_since_tool = time.monotonic() - self._last_tool_result_monotonic
                if (
                    self._interaction_status != "idle"
                    and elapsed_since_tool < self._post_tool_fallback_secs
                ):
                    logger.debug(
                        f"[GeminiLiveInteractions] Deferring turn flush ({reason}): "
                        f"awaiting post-tool response ({elapsed_since_tool:.1f}s elapsed)"
                    )
                    return

            if not self._is_duplex and self._interaction_status == "in_progress":
                logger.debug(
                    f"[GeminiLiveInteractions] Deferring turn flush ({reason}): "
                    f"status={self._interaction_status}"
                )
                return

            # For Duplex 1, if model output occurred only BEFORE user audio
            # ended (pure mid-turn backchannel) and nothing arrived since, wait
            # longer for the real post-turn answer instead of advancing on "mm-hmm".
            if (
                self._is_duplex
                and self._turn_user_audio_end_time > 0
                and not self._saw_model_output_after_user_end
            ):
                quiet_since_user_end = time.monotonic() - self._turn_user_audio_end_time
                if quiet_since_user_end < 6.0:
                    logger.debug(
                        "[GeminiLiveInteractions] Only pre-end backchannel seen so far; "
                        "waiting for post-turn Duplex response"
                    )
                    await asyncio.sleep(max(0.5, 6.0 - quiet_since_user_end))
                    if self._in_flight_tool_calls > 0:
                        return

            await self._finish_model_response(reason=reason)
        except asyncio.CancelledError:
            pass

    async def _finish_model_response(self, *, reason: str) -> None:
        if not (self._response_active or self._tts_active or self._saw_model_transcript_in_turn):
            return
        logger.info(f"[GeminiLiveInteractions] Finishing model response (reason={reason})")
        await self.stop_processing_metrics()
        if self._tts_active:
            self._tts_active = False
            await self.push_frame(TTSStoppedFrame())
        if self._response_active or self._saw_model_transcript_in_turn:
            self._response_active = False
            await self.push_frame(LLMFullResponseEndFrame())
        self._saw_audible_audio_in_turn = False
        self._saw_model_transcript_in_turn = False
        self._saw_model_output_after_user_end = False
        self._audio_stream_stopped = False
        self._awaiting_post_tool_response = False
        self._last_tool_result_monotonic = 0.0

    def _record_usage_payload(self, usage: Any) -> LLMTokenUsage | None:
        if not isinstance(usage, dict):
            return None
        prompt_tokens = int(
            usage.get("total_input_tokens") or usage.get("input_tokens") or 0
        )
        completion_tokens = int(
            usage.get("total_output_tokens") or usage.get("output_tokens") or 0
        )
        total_tokens = int(
            usage.get("total_tokens") or (prompt_tokens + completion_tokens)
        )
        cached_tokens = usage.get("total_cached_tokens")
        if total_tokens <= 0:
            return None
        # Avoid double-counting cumulative usage updates on Duplex 1.
        if self._is_duplex and total_tokens <= self._last_cumulative_tokens:
            return None
        if self._is_duplex:
            self._last_cumulative_tokens = total_tokens
        return LLMTokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cache_read_input_tokens=int(cached_tokens) if cached_tokens is not None else None,
        )

    async def _ensure_response_started(self, *, with_tts: bool) -> None:
        if not self._response_active:
            self._response_active = True
            await self.push_frame(LLMFullResponseStartFrame())
        if with_tts and not self._tts_active:
            self._tts_active = True
            await self.stop_ttfb_metrics()
            await self.push_frame(TTSStartedFrame())

    def _mark_model_activity(self) -> None:
        now = time.monotonic()
        self._last_model_activity_monotonic = now
        if self._awaiting_post_tool_response:
            self._awaiting_post_tool_response = False
        if self._turn_user_audio_end_time <= 0 or now >= self._turn_user_audio_end_time - 0.5:
            self._saw_model_output_after_user_end = True

    async def _handle_output_audio_append(self, raw_event: dict[str, Any]) -> None:
        data_b64 = raw_event.get("data")
        if not data_b64:
            return
        audio_bytes = base64.b64decode(data_b64)
        if is_tiny_zero_pcm_chunk(audio_bytes):
            return

        if self._is_duplex:
            audible = is_audible_pcm16(audio_bytes, rms_threshold_db=self._duplex_silence_rms_db)
            now = time.monotonic()
            if audible:
                self._cancel_flush_task()
                self._last_audible_audio_monotonic = now
                self._saw_audible_audio_in_turn = True
                self._mark_model_activity()
                await self._ensure_response_started(with_tts=True)
                await self.push_frame(
                    TTSAudioRawFrame(
                        audio=audio_bytes,
                        sample_rate=GEMINI_OUTPUT_SAMPLE_RATE,
                        num_channels=GEMINI_CHANNELS,
                    )
                )
            else:
                # Forward short intra-utterance pauses while speaking, then stop
                # feeding silence so NullAudioOutputTransport emits BotStoppedSpeaking.
                if self._tts_active and self._last_audible_audio_monotonic > 0:
                    silence_dur = now - self._last_audible_audio_monotonic
                    if silence_dur <= self._duplex_silence_passthrough_secs:
                        await self.push_frame(
                            TTSAudioRawFrame(
                                audio=audio_bytes,
                                sample_rate=GEMINI_OUTPUT_SAMPLE_RATE,
                                num_channels=GEMINI_CHANNELS,
                            )
                        )
                    elif (
                        (self._flush_task is None or self._flush_task.done())
                        and self._in_flight_tool_calls == 0
                        and not self._awaiting_post_tool_response
                        and self._interaction_status != "requires_action"
                    ):
                        self._schedule_turn_flush(
                            self._duplex_turn_settle_secs,
                            reason="duplex_silence_settle",
                        )
            return

        # Turn-based gemini-live-1: forward all non-trivial output PCM chunks.
        self._cancel_flush_task()
        self._audio_stream_stopped = False
        self._saw_audible_audio_in_turn = True
        self._mark_model_activity()
        await self._ensure_response_started(with_tts=True)
        await self.push_frame(
            TTSAudioRawFrame(
                audio=audio_bytes,
                sample_rate=GEMINI_OUTPUT_SAMPLE_RATE,
                num_channels=GEMINI_CHANNELS,
            )
        )

    async def _handle_output_audio_stop(self) -> None:
        self._audio_stream_stopped = True
        if self._is_duplex:
            if self._saw_audible_audio_in_turn or self._saw_model_transcript_in_turn:
                self._schedule_turn_flush(
                    self._duplex_turn_settle_secs,
                    reason="duplex_audio_stop",
                )
            return

        # On gemini-live-1, wait for interaction.status_update("idle") when
        # thinking / tool calls are active, with a fallback timer if no status
        # update arrives.
        if self._in_flight_tool_calls > 0:
            return
        if self._interaction_status == "idle":
            self._schedule_turn_flush(
                self._live1_idle_flush_delay_secs,
                reason="live1_audio_stop_while_idle",
            )
        else:
            self._schedule_turn_flush(
                self._live1_audio_stop_fallback_secs,
                reason="live1_audio_stop_fallback",
            )

    async def _handle_transcript_event(
        self, event_type: str, raw_event: dict[str, Any]
    ) -> None:
        transcript_id = str(raw_event.get("transcript_id") or "")
        if event_type == "output.transcript.start":
            source = str(raw_event.get("source") or "model")
            if transcript_id:
                self._open_transcripts[transcript_id] = source
            return

        if event_type == "output.transcript.delta":
            source = (
                self._open_transcripts.get(transcript_id)
                or str(raw_event.get("source") or "model")
            )
            if source != "model":
                return
            if raw_event.get("transcription_type") == "interim":
                return
            text = raw_event.get("text")
            if text:
                self._cancel_flush_task()
                self._saw_model_transcript_in_turn = True
                self._mark_model_activity()
                await self._ensure_response_started(with_tts=False)
                llm_text_frame = LLMTextFrame(text)
                llm_text_frame.append_to_context = False
                await self.push_frame(llm_text_frame)
                tts_text_frame = TTSTextFrame(
                    text, aggregated_by=AggregationType.SENTENCE
                )
                tts_text_frame.includes_inter_frame_spaces = True
                await self.push_frame(tts_text_frame)
            return

        if event_type == "output.transcript.stop":
            source = self._open_transcripts.pop(transcript_id, "") or str(
                raw_event.get("source") or "model"
            )
            if (
                source == "model"
                and self._is_duplex
                and self._saw_model_transcript_in_turn
                and self._in_flight_tool_calls == 0
                and not self._awaiting_post_tool_response
                and self._interaction_status != "requires_action"
            ):
                self._schedule_turn_flush(
                    self._duplex_turn_settle_secs,
                    reason="duplex_transcript_stop",
                )

    async def _handle_function_call(self, raw_event: dict[str, Any]) -> None:
        call_id = str(raw_event.get("call_id") or "")
        name = str(raw_event.get("name") or "")
        args = _safe_parse_tool_args(raw_event.get("arguments"))

        if not name:
            logger.warning(f"[GeminiLiveInteractions] Ignoring nameless function_call: {raw_event}")
            return

        self._cancel_flush_task()
        self._in_flight_tool_calls += 1
        logger.info(
            f"[GeminiLiveInteractions] Executing function_call: "
            f"name={name}, call_id={call_id}, args={args}"
        )
        # Pipecat's LLMService.run_function_calls() schedules handler tasks in the
        # background and returns immediately. Wait on the FunctionCallResultFrame
        # emitted by broadcast_frame for this exact tool_call_id so we never read
        # a stale result from a previous tool call.
        use_live_future = self.has_function(name) or (None in self._functions)
        result_future: asyncio.Future[Any] | None = None
        tracking_id = call_id
        if use_live_future:
            result_future = asyncio.get_running_loop().create_future()
            tracking_id = call_id or f"anon_{id(result_future)}"
            self._pending_tool_futures[tracking_id] = result_future

        try:
            function_calls = [
                FunctionCallFromLLM(
                    context=self._context,
                    tool_call_id=tracking_id,
                    function_name=name,
                    arguments=args,
                )
            ]
            await self.run_function_calls(function_calls)

            if result_future is not None:
                tool_result = await asyncio.wait_for(result_future, timeout=15.0)
                if tool_result is None:
                    tool_result = (
                        self._get_last_tool_result()
                        if self._get_last_tool_result is not None
                        else {"status": "success"}
                    )
            else:
                tool_result = (
                    self._get_last_tool_result()
                    if self._get_last_tool_result is not None
                    else {"status": "success"}
                )

            if not self._disconnecting and self._websocket is not None:
                self._awaiting_post_tool_response = True
                self._last_tool_result_monotonic = time.monotonic()
                self._cancel_flush_task()
                await self._ws_send(
                    {
                        "event_type": "function_result",
                        "call_id": call_id,
                        "name": name,
                        "is_error": False,
                        "result": tool_result,
                    }
                )
                logger.info(
                    f"[GeminiLiveInteractions] Sent function_result for "
                    f"name={name}, call_id={call_id}"
                )
                # Safety fallback in case the model remains silent after a tool error.
                self._schedule_turn_flush(
                    self._post_tool_fallback_secs,
                    reason="post_tool_response_fallback",
                )
        except Exception as exc:  # noqa: BLE001
            logger.error(
                f"[GeminiLiveInteractions] Failed executing function_call {name}: {exc}"
            )
            if not self._disconnecting and self._websocket is not None:
                try:
                    await self._ws_send(
                        {
                            "event_type": "function_result",
                            "call_id": call_id,
                            "name": name,
                            "is_error": True,
                            "result": {"status": "error", "message": str(exc)},
                        }
                    )
                except Exception as send_exc:  # noqa: BLE001
                    logger.debug(
                        f"[GeminiLiveInteractions] Failed sending tool error result: {send_exc}"
                    )
        finally:
            if result_future is not None:
                self._pending_tool_futures.pop(tracking_id, None)
            self._in_flight_tool_calls = max(0, self._in_flight_tool_calls - 1)

    async def _handle_status_update(self, raw_event: dict[str, Any]) -> None:
        status = str(raw_event.get("status") or "").lower()
        if status:
            self._interaction_status = status
            logger.debug(f"[GeminiLiveInteractions] Interaction status: {status}")

        usage = self._record_usage_payload(raw_event.get("usage"))
        if usage is not None:
            await self.start_llm_usage_metrics(usage)

        if status in ("in_progress", "requires_action"):
            self._cancel_flush_task()
            return

        if (
            status == "idle"
            and self._in_flight_tool_calls == 0
            and (self._response_active or self._tts_active or self._saw_model_transcript_in_turn)
        ):
            delay = (
                self._duplex_turn_settle_secs
                if self._is_duplex
                else self._live1_idle_flush_delay_secs
            )
            self._schedule_turn_flush(delay, reason="interaction_status_idle")

    async def _handle_error_event(self, raw_event: dict[str, Any]) -> bool:
        """Handle a Live Interactions ``error`` event.

        Returns True to keep reading, False to exit the receive loop.
        """
        err = raw_event.get("error") or {}
        if isinstance(err, str):
            code = ""
            message = err
        else:
            code = str(err.get("code") or err.get("status") or "").lower()
            message = str(err.get("message") or raw_event.get("message") or "")
        logger.error(
            f"[GeminiLiveInteractions] Server error: code={code!r}, message={message!r}"
        )

        if code in _RETRYABLE_ERROR_CODES:
            self._should_reconnect_fresh_session = True
            self._reconnect_backoff_secs = 3.0 if "rate" in code or "many" in code else 1.5
            return False

        if code in _FATAL_ERROR_CODES:
            self._fatal_error = True
            await self.push_error(
                error_msg=f"Gemini Live Interactions fatal error ({code}): {message}"
            )
            return False

        # Unknown error: fatal if we never reached session ready, otherwise log and continue.
        if not self._api_session_ready:
            self._fatal_error = True
            await self.push_error(
                error_msg=f"Gemini Live Interactions error ({code or 'unknown'}): {message}"
            )
            return False
        return True

    async def _receive_task_handler(self) -> None:
        try:
            async for message in self._websocket:
                try:
                    raw_event = json.loads(message)
                    event_type = str(raw_event.get("event_type") or "")
                    logger.debug(f"[GeminiLiveInteractions] Received event: {event_type}")

                    if event_type == "interaction.created":
                        interaction_obj = raw_event.get("interaction") or {}
                        self._interaction_id = (
                            raw_event.get("interaction_id")
                            or interaction_obj.get("id")
                            or self._interaction_id
                        )
                        logger.info(
                            f"[GeminiLiveInteractions] Interaction created "
                            f"(id={self._interaction_id})"
                        )
                        self._api_session_ready = True
                        self._session_ready_event.set()
                        continue

                    if event_type == "interaction.connected":
                        logger.info(
                            f"[GeminiLiveInteractions] Interaction connected "
                            f"(id={self._interaction_id})"
                        )
                        self._api_session_ready = True
                        self._session_ready_event.set()
                        continue

                    if event_type == "output.audio.start":
                        if not self._is_duplex:
                            self._audio_stream_stopped = False
                            await self._ensure_response_started(with_tts=True)
                        continue

                    if event_type == "output.audio.append":
                        await self._handle_output_audio_append(raw_event)
                        continue

                    if event_type == "output.audio.stop":
                        await self._handle_output_audio_stop()
                        continue

                    if event_type in (
                        "output.transcript.start",
                        "output.transcript.delta",
                        "output.transcript.stop",
                    ):
                        await self._handle_transcript_event(event_type, raw_event)
                        continue

                    if event_type == "function_call":
                        await self._handle_function_call(raw_event)
                        continue

                    if event_type == "interaction.status_update":
                        await self._handle_status_update(raw_event)
                        continue

                    if event_type == "usage_update":
                        usage = self._record_usage_payload(raw_event)
                        if usage is not None:
                            await self.start_llm_usage_metrics(usage)
                        continue

                    if event_type == "interaction.requires_reconnection":
                        logger.warning(
                            "[GeminiLiveInteractions] Server requested reconnection "
                            f"(interaction_id={self._interaction_id})"
                        )
                        self._should_reconnect_same_interaction = True
                        break

                    if event_type in ("interaction.completed", "interaction.cancelled"):
                        usage = self._record_usage_payload(raw_event.get("usage"))
                        if usage is not None:
                            await self.start_llm_usage_metrics(usage)
                        logger.info(f"[GeminiLiveInteractions] Received {event_type}")
                        break

                    if event_type == "error":
                        keep_open = await self._handle_error_event(raw_event)
                        if not keep_open:
                            break
                        continue

                    # Benign informational / echo events: output.interrupted,
                    # step.start/delta/stop, media.active, media.standby.
                    if event_type in (
                        "output.interrupted",
                        "step.start",
                        "step.delta",
                        "step.stop",
                        "media.active",
                        "media.standby",
                    ):
                        continue

                    logger.debug(
                        f"[GeminiLiveInteractions] Ignoring unhandled event: {event_type}"
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        f"[GeminiLiveInteractions] Error processing event: {exc}"
                    )
        except Exception as exc:  # noqa: BLE001
            if not self._disconnecting:
                logger.warning(
                    f"[GeminiLiveInteractions] WebSocket receive loop ended: {exc}"
                )

        await self._handle_ws_close()

    async def _reconnect(self, *, same_interaction: bool) -> None:
        if not same_interaction and self._on_reconnecting:
            try:
                self._on_reconnecting()
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"[GeminiLiveInteractions] Error in on_reconnecting: {exc}")

        backoff = self._reconnect_backoff_secs
        self._reconnect_backoff_secs = 0.0
        self._should_reconnect_same_interaction = False
        self._should_reconnect_fresh_session = False
        self._cancel_flush_task()

        while (
            not self._disconnecting
            and not self._fatal_error
            and self._consecutive_reconnect_failures < self._max_reconnect_attempts
        ):
            old_ws = self._websocket
            self._websocket = None
            if old_ws is not None:
                try:
                    await old_ws.close()
                except Exception as exc:  # noqa: BLE001
                    logger.debug(
                        f"[GeminiLiveInteractions] Ignoring error closing old socket: {exc}"
                    )

            if backoff > 0:
                logger.info(
                    f"[GeminiLiveInteractions] Waiting {backoff:.1f}s before reconnecting"
                )
                await asyncio.sleep(backoff)

            connected = await self._connect(
                reconnect_existing=same_interaction,
                emit_error=False,
            )
            ready = connected and await self.wait_for_session_ready(timeout=15.0)
            if ready:
                self._consecutive_reconnect_failures = 0
                if not same_interaction and self._on_reconnected:
                    try:
                        self._on_reconnected()
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            f"[GeminiLiveInteractions] Error in on_reconnected: {exc}"
                        )
                return

            self._consecutive_reconnect_failures += 1
            logger.warning(
                f"[GeminiLiveInteractions] Reconnect attempt "
                f"{self._consecutive_reconnect_failures}/{self._max_reconnect_attempts} failed"
            )
            backoff = min(2.0 * (2 ** (self._consecutive_reconnect_failures - 1)), 16.0)

        if not self._disconnecting and not self._fatal_error:
            logger.error(
                f"[GeminiLiveInteractions] Exceeded max reconnect attempts "
                f"({self._max_reconnect_attempts}); stopping"
            )
            await self.push_error(
                error_msg=(
                    "Gemini Live Interactions failed to reconnect after "
                    f"{self._max_reconnect_attempts} consecutive attempts"
                ),
                fatal=True,
            )

    async def _handle_ws_close(self) -> None:
        if self._disconnecting or self._fatal_error:
            return

        close_code = getattr(self._websocket, "close_code", None) if self._websocket else None
        close_reason = (
            (getattr(self._websocket, "close_reason", "") or "")
            if self._websocket
            else ""
        )

        if self._should_reconnect_same_interaction and self._interaction_id:
            await self._reconnect(same_interaction=True)
            return

        if self._should_reconnect_fresh_session:
            await self._reconnect(same_interaction=False)
            return

        if close_code in (1003, 1007, 1008, 1009):
            logger.error(
                f"[GeminiLiveInteractions] Non-retryable close ({close_code}: {close_reason})"
            )
            await self.push_error(
                error_msg=(
                    f"Gemini Live Interactions WebSocket closed ({close_code}): {close_reason}"
                )
            )
            return

        if close_code is not None and close_code != 1000:
            logger.warning(
                f"[GeminiLiveInteractions] Unexpected close "
                f"({close_code}: {close_reason!r}); reconnecting"
            )
            self._reconnect_backoff_secs = 2.0
            await self._reconnect(same_interaction=False)


class GeminiLiveInteractionsPipeline(RealtimePipeline):
    """Pipeline for Gemini Live 1 and Gemini Live Duplex 1 via Live Interactions WebSocket.

    Requires ``GOOGLE_API_KEY`` (or ``GEMINI_API_KEY``). Optional environment
    variables:
    - ``GEMINI_LIVE_INTERACTIONS_URL``: WebSocket URL override
    - ``GEMINI_LIVE_THINKING_LEVEL``: lowercase thinking level
      (``minimal``/``low``/``medium``/``high`` for ``gemini-live-1``;
      ``low``/``medium``/``high`` for ``gemini-live-duplex-1``)
    - ``GEMINI_LIVE_VOICE``: preset voice name (default: ``Fola``)
    - ``GEMINI_LIVE_LANGUAGE``: BCP-47 language code (default: ``en-US``)
    - ``GEMINI_DUPLEX_TUNING``: optional ``backchannel_low`` to append the
      verbatim Google Duplex ``Model backchannel frequency: LOW.`` block
    """

    requires_service = False
    live_service_class: type[LLMService] = GeminiLiveInteractionsLLMService

    def _uses_manual_vad(self) -> bool:
        """Manual VAD (``--disable-vad``) applies only to turn-based ``gemini-live-1``."""
        return bool(
            self._disable_vad
            and self.model_name
            and not is_duplex_model(self.model_name)
        )

    def _build_effective_instructions(self) -> str:
        base_instruction = getattr(self.benchmark, "system_instruction", "") or ""
        if self._rehydration_turns:
            _, suffix = self.build_rehydration_history(self._rehydration_turns)
            base_instruction = base_instruction + suffix
            logger.info(
                f"[GeminiLiveInteractions] Enriched system instruction with "
                f"{len(self._rehydration_turns)} golden turns ({len(base_instruction)} chars)"
            )

        if self.model_name and is_duplex_model(self.model_name):
            tuning = os.getenv("GEMINI_DUPLEX_TUNING", "").strip().lower()
            if tuning == "backchannel_low":
                base_instruction = f"{base_instruction}\n\n{DUPLEX_BACKCHANNEL_LOW}"

        return base_instruction

    def _create_llm(
        self, service_class: type | None, model: str
    ) -> FrameProcessor:
        api_key = resolve_gemini_live_api_key()
        base_url = resolve_gemini_live_base_url()
        thinking_level = resolve_gemini_live_thinking_level(model)
        voice = os.getenv("GEMINI_LIVE_VOICE", "").strip() or GEMINI_DEFAULT_VOICE
        language = (
            os.getenv("GEMINI_LIVE_LANGUAGE", "").strip() or GEMINI_DEFAULT_LANGUAGE
        )
        effective_instructions = self._build_effective_instructions()
        tools_payload = convert_tools_schema_to_interactions(
            getattr(self.benchmark, "tools_schema", None)
        )
        manual_vad = bool(self._disable_vad and not is_duplex_model(model))

        logger.info(
            f"Using Gemini Live Interactions API at {base_url} "
            f"(model={model}, duplex={is_duplex_model(model)}, "
            f"voice={voice}, thinking_level={thinking_level or 'default'}, "
            f"manual_vad={manual_vad}, tools={len(tools_payload)})"
        )

        return GeminiLiveInteractionsLLMService(
            api_key=api_key,
            model=model,
            system_instruction=effective_instructions,
            tools_payload=tools_payload,
            base_url=base_url,
            voice=voice,
            language=language,
            thinking_level=thinking_level,
            manual_vad=manual_vad,
            get_last_tool_result=self._get_last_tool_result,
            on_reconnecting=self._on_ws_reconnecting,
            on_reconnected=self._on_ws_reconnected,
        )

    def _setup_context(self) -> None:
        effective_instructions = (
            self.llm._system_instruction
            if isinstance(self.llm, self.live_service_class)
            else self._build_effective_instructions()
        )
        tools = getattr(self.benchmark, "tools_schema", None)
        messages: list[Any] = [{"role": "system", "content": effective_instructions}]
        if tools is not None:
            self.context = LLMContext(messages, tools=tools)
        else:
            self.context = LLMContext(messages)
        self.context_aggregator = LLMContextAggregatorPair(self.context)

    def _setup_llm(self) -> None:
        if isinstance(self.llm, LLMService):
            self.llm.register_function(None, self._function_catchall)
        if isinstance(self.llm, self.live_service_class) and self.context is not None:
            self.llm.set_context(self.context)

    def _build_task(self) -> None:
        super()._build_task()
        # Replace TurnGate with GeminiLiveInteractionsTurnGate so late-flushing
        # transcripts after BotStoppedSpeaking cannot deadlock turn advancement.
        if self.turn_gate is not None:
            self.turn_gate = GeminiLiveInteractionsTurnGate(
                on_turn_ready=self._on_turn_end,
                on_greeting_done=lambda: self._greeting_done.set(),
            )
            self.turn_gate.set_greeting_started_callback(
                lambda: self._greeting_started.set()
            )
            self.turn_gate.set_empty_response_callback(self._on_empty_response)

        # Enable UserStoppedSpeakingFrame emission when manual VAD is active on gemini-live-1.
        if self.paced_input is not None and self._uses_manual_vad():
            self.paced_input._emit_user_stopped_speaking = True
            logger.info(
                "[GeminiLiveInteractions] Enabled emit_user_stopped_speaking for manual VAD"
            )

        # Rebuild the PipelineTask with our updated TurnGate instance.
        def recorder_accessor():
            return self.recorder

        def duplicate_ids_accessor():
            return self._duplicate_tool_call_ids

        processors: list[FrameProcessor] = [
            p
            for p in (
                self.paced_input,
                self.context_aggregator.user() if self.context_aggregator else None,
                self.transcript.user() if self.transcript else None,
                self.llm,
                self.llm_logger,
                ToolCallRecorder(recorder_accessor, duplicate_ids_accessor),
                self.assistant_shim,
                self.turn_gate,
                self.context_aggregator.assistant() if self.context_aggregator else None,
                self.output_transport,
                self.audio_buffer,
            )
            if p is not None
        ]
        pipeline = Pipeline(processors)
        self.task = PipelineTask(
            pipeline,
            idle_timeout_secs=60,
            idle_timeout_frames=(InputAudioRawFrame, OutputAudioRawFrame, MetricsFrame),
            params=PipelineParams(
                allow_interruptions=False,
                enable_metrics=True,
                enable_usage_metrics=True,
            ),
        )

        @self.task.event_handler("on_pipeline_started")
        async def on_pipeline_started(task, frame):
            logger.info(
                "[Pipeline] StartFrame reached end - initializing Gemini Live Interactions recording"
            )
            await self._initialize_recording_and_start_audio()

    async def _queue_first_turn(self) -> None:
        # Turn 0 audio is queued by _initialize_recording_and_start_audio once
        # the Live Interactions WebSocket session is created.
        return

    async def _initialize_recording_and_start_audio(self) -> None:
        if isinstance(self.llm, self.live_service_class):
            ready = await self.llm.wait_for_session_ready(timeout=15.0)
            if not ready:
                logger.warning(
                    "[GeminiLiveInteractions] Proceeding without interaction.created confirmation"
                )

        if self.output_transport is not None and self.audio_buffer is not None:
            self.output_transport.reset_recording_baseline(
                recording_sample_rate=int(
                    self.audio_buffer._init_sample_rate or GEMINI_OUTPUT_SAMPLE_RATE
                )
            )
            self.output_transport.enable_greeting_tag()
            logger.info("[AudioRecording] NullAudioOutputTransport recording baseline set")

        if self.paced_input is not None:
            self.paced_input.set_recording_baseline()
            logger.info("[AudioRecording] PacedInputTransport recording baseline set")

        if self.audio_buffer is not None:
            logger.info("[AudioRecording] Starting audio recording")
            await self.audio_buffer.start_recording()

        if (
            hasattr(self, "llm_logger")
            and self.llm_logger is not None
            and self.output_transport is not None
        ):
            self.llm_logger.set_recording_start_time(
                self.output_transport._recording_start_time
            )

        self._seed_rehydration_history_for_reconnects()

        audio_path = self._get_audio_path_for_turn(self.turn_idx)
        self.current_turn_audio_path = audio_path
        if not audio_path:
            raise RuntimeError(
                f"Gemini Live Interactions requires audio input for turn {self.turn_idx}."
            )

        audio_duration = self._get_audio_duration(audio_path)
        self._current_audio_end_time = time.monotonic() + audio_duration
        if self._first_user_end_time is None:
            self._first_user_end_time = self._current_audio_end_time
            logger.info(
                f"[USER_AUDIO_QUEUED] turn={self.turn_idx} "
                f"predicted_end={self._first_user_end_time:.3f} duration={audio_duration:.3f}"
            )
        if isinstance(self.llm, self.live_service_class):
            self.llm.begin_turn(self._current_audio_end_time)

        logger.info(
            f"Queued paced audio for first turn: {audio_path} "
            f"(duration: {audio_duration:.1f}s)"
        )
        self.paced_input.enqueue_wav_file(audio_path)
        self._start_turn_watchdog(audio_duration)

    async def _queue_next_turn(self) -> None:
        audio_path = self._get_audio_path_for_turn(self.turn_idx)
        self.current_turn_audio_path = audio_path
        if not audio_path:
            raise RuntimeError(
                f"Gemini Live Interactions requires audio input for turn {self.turn_idx}."
            )
        audio_duration = self._get_audio_duration(audio_path)
        self._current_audio_end_time = time.monotonic() + audio_duration
        if self._first_user_end_time is None:
            self._first_user_end_time = self._current_audio_end_time
            logger.info(
                f"[USER_AUDIO_QUEUED] turn={self.turn_idx} "
                f"predicted_end={self._first_user_end_time:.3f} duration={audio_duration:.3f}"
            )
        if isinstance(self.llm, self.live_service_class):
            self.llm.begin_turn(self._current_audio_end_time)
        logger.info(
            f"Queued paced audio for turn {self.turn_idx}: {audio_path} "
            f"(duration: {audio_duration:.1f}s)"
        )
        self.paced_input.enqueue_wav_file(audio_path)
        self._start_turn_watchdog(audio_duration)

    async def _retry_current_turn(self):
        if not self.needs_turn_retry:
            logger.info("No turn retry needed")
            return
        if self.output_transport is not None:
            self.output_transport._next_send_time = 0.0
            logger.info("[RETRY] Flushed NullAudioOutput playback timing")

        logger.info(
            f"Waiting 2s before retrying turn {self.turn_idx} (attempt {self._turn_retry_count})"
        )
        await asyncio.sleep(2.0)

        if not self.needs_turn_retry:
            logger.info("Turn retry cancelled (turn completed normally)")
            return

        audio_path = self.current_turn_audio_path or self._get_audio_path_for_turn(
            self.turn_idx
        )
        if not audio_path:
            logger.warning(f"No audio path available for turn {self.turn_idx}")
            self.needs_turn_retry = False
            return

        audio_duration = self._get_audio_duration(audio_path)
        self._current_audio_end_time = time.monotonic() + audio_duration
        if isinstance(self.llm, self.live_service_class):
            self.llm.begin_turn(self._current_audio_end_time)
        self.paced_input.enqueue_wav_file(audio_path)
        self.needs_turn_retry = False
        self._start_turn_watchdog(audio_duration)

    def _update_instructions_with_history(self):
        """Enrich system instructions with recorded history before fresh reconnects."""
        if not self._conversation_history or not isinstance(
            self.llm, self.live_service_class
        ):
            return

        history = self._conversation_history[-self.MAX_CONTEXT_TURNS :]
        original = getattr(self.benchmark, "system_instruction", "") or ""
        lines = [
            "\n\n--- CONVERSATION HISTORY ---",
            (
                "The following is the conversation so far. The user's name, "
                "preferences, and any actions you have taken (tool calls, "
                "registrations, schedule changes, etc.) are still in effect. "
                "Continue naturally."
            ),
            "",
        ]
        for turn in history:
            lines.append(f"User: {turn['user']}")
            if turn.get("tool_calls"):
                for tc in turn["tool_calls"]:
                    lines.append(f"  [Tool call: {tc['name']}({tc['args']})]")
            if turn.get("tool_results"):
                for tr in turn["tool_results"]:
                    lines.append(
                        f"  [Tool result: {json.dumps(tr.get('response', {}))}]"
                    )
            lines.append(f"Assistant: {turn['assistant']}")
            lines.append("")

        enriched = original + "\n".join(lines)
        self.llm.set_system_instruction(enriched)
        logger.info(
            f"[GeminiLiveInteractions] Enriched reconnect instructions with "
            f"{len(history)} turns ({len(enriched)} chars total)"
        )
