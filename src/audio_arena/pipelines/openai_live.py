"""OpenAI GPT-Live pipeline (``gpt-live-1.2`` / ``gpt-live-1.1``).

Endpoint & protocol reference:
    https://developers.openai.com/api/docs/guides/live
    https://developers.openai.com/api/docs/guides/live-delegation
    https://developers.openai.com/api/reference/resources/live

GPT-Live is full duplex over ``wss://api.openai.com/v1/live/sessions``: it
listens while it speaks, decides on its own when to talk, and emits no
turn-complete event. Benchmark tools run through Responses delegation: the
live model hands work to a backend Responses model, which calls our functions
(nested ``response.event`` envelopes); we return ``function_call_output``
items and resume the backend with ``response.create``.

Turn handling reuses the Gemini Live Duplex machinery
(:class:`GeminiLiveInteractionsPipeline`): continuous paced input audio,
RMS-gated output audio, and a settle timer that ends the turn once the model
has been quiet after the user's audio finished.

Usage:
    uv run audio-arena run appointment_bench --model gpt-live-1.2
    uv run audio-arena run appointment_bench --model gpt-live-1.2 --rehydrate --parallel 4
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from collections.abc import Callable
from typing import Any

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
    StartFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallFromLLM, LLMService

from audio_arena.pipelines.bland_oatmeal import build_igw_realtime_url
from audio_arena.pipelines.gemini_live_interactions import (
    GeminiLiveInteractionsPipeline,
    _safe_parse_tool_args,
    convert_tools_schema_to_interactions,
    is_audible_pcm16,
    is_tiny_zero_pcm_chunk,
    prepare_gemini_input_pcm16,
)

OPENAI_LIVE_DEFAULT_URL = "wss://api.openai.com/v1/live/sessions"
OPENAI_LIVE_DEFAULT_DELEGATION_MODEL = "gpt-6.2-sol"
OPENAI_LIVE_SAMPLE_RATE = 24000
OPENAI_LIVE_CHANNELS = 1
# 100 ms of 24 kHz, 16-bit mono PCM.
OPENAI_LIVE_INPUT_CHUNK_BYTES = 4800

VALID_SPEECH_EAGERNESS = frozenset({"low", "medium", "high"})
VALID_REASONING_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh"})

_FATAL_ERROR_CODES = frozenset(
    {
        "invalid_api_key",
        "authentication_error",
        "unauthorized",
        "permission_denied",
        "insufficient_quota",
        "billing_not_active",
        "invalid_model",
        "model_not_found",
        "invalid_request_error",
        # Live keeps the session open, but a benchmark run with a rejected
        # backend config would silently score zero tool calls.
        "responses_validation_failed",
    }
)

_RETRYABLE_ERROR_CODES = frozenset(
    {
        "rate_limit_exceeded",
        "server_error",
        "internal_error",
        "service_unavailable",
        "session_expired",
    }
)

_RECONNECT_CLOSE_REASONS = frozenset({"expired", "connection_lost", "remote_hangup"})

_TERMINAL_RESPONSE_EVENTS = frozenset(
    {"response.completed", "response.failed", "response.incomplete", "response.cancelled"}
)


def resolve_openai_live_connection(model: str) -> tuple[str, str, str]:
    """Resolve ``(url, api_key, route)`` for a GPT-Live session.

    Precedence, the same as Bland Oatmeal's:
    1. ``OPENAI_LIVE_URL`` verbatim, with ``OPENAI_API_KEY`` or, failing that,
       ``INTELLIGENCE_GATEWAY_API_KEY``.
    2. OpenAI directly when ``OPENAI_API_KEY`` is set.
    3. intelligence-gateway (``wss://<host>/v1/realtime?model=<model>``) when
       both ``INTELLIGENCE_GATEWAY_URL`` and ``INTELLIGENCE_GATEWAY_API_KEY``
       are set. The gateway holds the OpenAI key and speaks the same events.
    """
    explicit_url = os.getenv("OPENAI_LIVE_URL", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    igw_key = os.getenv("INTELLIGENCE_GATEWAY_API_KEY", "").strip()
    igw_url = os.getenv("INTELLIGENCE_GATEWAY_URL", "").strip()
    if explicit_url:
        api_key = openai_key or igw_key
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY (or INTELLIGENCE_GATEWAY_API_KEY) is required "
                "when OPENAI_LIVE_URL is set"
            )
        return explicit_url, api_key, "custom"
    if openai_key:
        return OPENAI_LIVE_DEFAULT_URL, openai_key, "direct"
    if igw_url and igw_key:
        return build_igw_realtime_url(igw_url, model=model), igw_key, "intelligence-gateway"
    raise RuntimeError(
        "OPENAI_API_KEY is required for GPT-Live (or set both INTELLIGENCE_GATEWAY_URL "
        "and INTELLIGENCE_GATEWAY_API_KEY to route through intelligence-gateway)"
    )


def resolve_openai_live_speech_eagerness() -> str | None:
    value = os.getenv("OPENAI_LIVE_SPEECH_EAGERNESS", "").strip().lower()
    if not value:
        return None
    if value not in VALID_SPEECH_EAGERNESS:
        raise ValueError(
            f"OPENAI_LIVE_SPEECH_EAGERNESS={value!r} is invalid; "
            f"use one of {sorted(VALID_SPEECH_EAGERNESS)}"
        )
    return value


def resolve_openai_live_reasoning_effort() -> str | None:
    value = os.getenv("OPENAI_LIVE_DELEGATION_REASONING_EFFORT", "").strip().lower()
    if not value:
        return None
    if value not in VALID_REASONING_EFFORTS:
        raise ValueError(
            f"OPENAI_LIVE_DELEGATION_REASONING_EFFORT={value!r} is invalid; "
            f"use one of {sorted(VALID_REASONING_EFFORTS)}"
        )
    return value


def convert_tools_schema_to_responses(tools_schema: Any) -> list[dict[str, Any]]:
    """Convert a Pipecat ToolsSchema into Responses function tools.

    Responses function tools share the flat ``{type, name, description,
    parameters}`` shape used by Live Interactions; Gemini's ``google_search``
    built-in has no Responses equivalent here and is dropped.
    """
    return [
        tool
        for tool in convert_tools_schema_to_interactions(tools_schema)
        if tool.get("type") == "function"
    ]


def build_delegation_policy(tools: list[dict[str, Any]]) -> str:
    """Live-side delegation policy, following OpenAI's GPT-Live prompting guide."""
    if not tools:
        return ""
    tool_lines = [
        f"- {tool['name']}: {(tool.get('description') or '').strip()}".rstrip(": ")
        for tool in tools
    ]
    return "\n".join(
        [
            "Delegation policy:",
            "Backend tools:",
            *tool_lines,
            "",
            "Delegate to the backend when:",
            "- The user asks for something one of the backend tools can look up, create, change, or cancel.",
            "- A correction changes a task already in progress.",
            "- The answer needs careful reasoning beyond a simple reply.",
            "",
            "Do not delegate when:",
            "- The user greets you or asks you to repeat a result already provided.",
            "- You cannot tell what they are asking for without a brief clarification.",
            "",
            "Delegate to the backend before giving an answer that depends on backend work.",
            "Do not guess the result while waiting.",
        ]
    )


class OpenAILiveLLMService(LLMService):
    """WebSocket client for OpenAI's GPT-Live API with Responses delegation."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        system_instruction: str = "",
        delegation_policy: str = "",
        tools_payload: list[dict[str, Any]] | None = None,
        base_url: str = OPENAI_LIVE_DEFAULT_URL,
        voice: str | None = None,
        speech_eagerness: str | None = None,
        delegation_model: str = OPENAI_LIVE_DEFAULT_DELEGATION_MODEL,
        delegation_reasoning_effort: str | None = None,
        silence_rms_db: float = -52.0,
        silence_passthrough_secs: float = 0.8,
        turn_settle_secs: float = 1.6,
        post_tool_fallback_secs: float = 10.0,
        backchannel_wait_secs: float = 6.0,
        get_last_tool_result: Callable[[], dict[str, Any]] | None = None,
        on_reconnecting: Callable[[], None] | None = None,
        on_reconnected: Callable[[], None] | None = None,
        max_reconnect_attempts: int = 5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._api_key = api_key
        self._model_name = model
        self._system_instruction = system_instruction
        self._delegation_policy = delegation_policy
        self._tools_payload = list(tools_payload or [])
        self.base_url = base_url
        self._voice = voice
        self._speech_eagerness = speech_eagerness
        self._delegation_model = delegation_model
        self._delegation_reasoning_effort = delegation_reasoning_effort
        self._silence_rms_db = silence_rms_db
        self._silence_passthrough_secs = silence_passthrough_secs
        self._turn_settle_secs = turn_settle_secs
        self._post_tool_fallback_secs = post_tool_fallback_secs
        self._backchannel_wait_secs = backchannel_wait_secs
        self._get_last_tool_result = get_last_tool_result
        self._on_reconnecting = on_reconnecting
        self._on_reconnected = on_reconnected
        self._max_reconnect_attempts = max_reconnect_attempts

        self._context: LLMContext | None = None
        self._websocket: Any = None
        self._receive_task: asyncio.Task | None = None
        self._flush_task: asyncio.Task | None = None
        self._ws_send_lock = asyncio.Lock()

        self._disconnecting = False
        self._fatal_error = False
        self._api_session_ready = False
        self._session_ready_event = asyncio.Event()
        self._session_id: str | None = None
        self._should_reconnect = False
        self._reconnect_backoff_secs = 0.0
        self._consecutive_reconnect_failures = 0

        self._input_pcm_buf = bytearray()

        self._turn_user_audio_end_time: float = 0.0
        self._response_active = False
        self._tts_active = False
        self._saw_audible_audio_in_turn = False
        self._saw_model_transcript_in_turn = False
        self._saw_model_output_after_user_end = False
        self._awaiting_post_tool_response = False
        self._last_tool_result_monotonic: float = 0.0
        self._last_audible_audio_monotonic: float = 0.0

        self._active_delegations: set[str] = set()
        self._response_delegations: dict[str, str] = {}
        self._delegations_with_calls: set[str] = set()
        self._in_flight_tool_calls = 0
        self._pending_tool_futures: dict[str, asyncio.Future[Any]] = {}

    def can_generate_metrics(self) -> bool:
        return True

    async def broadcast_frame(self, frame_cls: type[Frame], **kwargs):
        await super().broadcast_frame(frame_cls, **kwargs)
        if frame_cls is FunctionCallResultFrame:
            tracking_id = str(kwargs.get("tool_call_id") or "")
            fut = self._pending_tool_futures.get(tracking_id)
            if fut is not None and not fut.done():
                fut.set_result(kwargs.get("result"))

    def set_context(self, context: LLMContext) -> None:
        self._context = context

    def set_system_instruction(self, instruction: str) -> None:
        """Update instructions used by the next (fresh) session."""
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
        self._awaiting_post_tool_response = False
        self._last_tool_result_monotonic = 0.0
        self._last_audible_audio_monotonic = 0.0
        self._input_pcm_buf.clear()

    def build_session_start_payload(self) -> dict[str, Any]:
        """Build the ``session.start`` WebSocket payload."""
        live_instructions = self._system_instruction
        if self._delegation_policy:
            live_instructions = f"{live_instructions}\n\n{self._delegation_policy}"

        audio: dict[str, Any] = {
            "format": {"type": "audio/pcm", "rate": OPENAI_LIVE_SAMPLE_RATE},
        }
        if self._voice:
            audio["output"] = {"voice": self._voice}

        responses_config: dict[str, Any] = {
            "model": self._delegation_model,
            "instructions": self._system_instruction,
            "parallel_tool_calls": True,
        }
        if self._tools_payload:
            responses_config["tools"] = self._tools_payload
            responses_config["tool_choice"] = "auto"
        if self._delegation_reasoning_effort:
            responses_config["reasoning"] = {"effort": self._delegation_reasoning_effort}

        session: dict[str, Any] = {
            "model": self._model_name,
            "instructions": live_instructions,
            "audio": audio,
            "delegation": {"type": "responses", "responses": responses_config},
        }
        if self._speech_eagerness:
            session["speech_eagerness"] = self._speech_eagerness
        return {"type": "session.start", "session": session}

    async def wait_for_session_ready(self, timeout: float = 15.0) -> bool:
        if self._api_session_ready:
            return True
        try:
            await asyncio.wait_for(self._session_ready_event.wait(), timeout=timeout)
            return True
        except TimeoutError:
            logger.warning(
                f"[OpenAILive] Timed out after {timeout:.1f}s waiting for session.started"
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
        if self._websocket is None or self._disconnecting:
            return
        async with self._ws_send_lock:
            ws = self._websocket
            if ws is None or self._disconnecting:
                return
            await ws.send(json.dumps(payload))

    def _reset_session_state(self) -> None:
        self._api_session_ready = False
        self._session_ready_event.clear()
        self._active_delegations.clear()
        self._response_delegations.clear()
        self._delegations_with_calls.clear()

    async def _connect(self, *, emit_error: bool = True) -> bool:
        try:
            if self._websocket is not None:
                return True
            self._reset_session_state()
            self._websocket = await websockets.connect(
                uri=self.base_url,
                additional_headers={"Authorization": f"Bearer {self._api_key}"},
                max_size=16 * 1024 * 1024,
            )
            self._receive_task = self.create_task(self._receive_task_handler())
            logger.info(
                f"[OpenAILive] Sending session.start (model={self._model_name}, "
                f"delegation_model={self._delegation_model}, "
                f"instructions={len(self._system_instruction)} chars, "
                f"tools={len(self._tools_payload)}, voice={self._voice or 'default'}, "
                f"speech_eagerness={self._speech_eagerness or 'default'})"
            )
            await self._ws_send(self.build_session_start_payload())
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error(f"[OpenAILive] Error connecting: {exc}")
            if emit_error:
                await self.push_error(error_msg=f"GPT-Live connect error: {exc}", exception=exc)
            self._websocket = None
            return False

    async def _disconnect(self) -> None:
        self._disconnecting = True
        self._cancel_flush_task()
        for fut in self._pending_tool_futures.values():
            if not fut.done():
                fut.cancel()
        self._pending_tool_futures.clear()

        ws = self._websocket
        if ws is not None:
            try:
                async with self._ws_send_lock:
                    await asyncio.wait_for(
                        ws.send(json.dumps({"type": "session.close"})), timeout=2.0
                    )
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"[OpenAILive] Ignoring error sending session.close: {exc}")
            try:
                await ws.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"[OpenAILive] Ignoring error closing websocket: {exc}")
            self._websocket = None

        if self._receive_task and not self._receive_task.done():
            self._receive_task.cancel()
            try:
                await self._receive_task
            except asyncio.CancelledError:
                pass
            self._receive_task = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            self._context = frame.context
        elif isinstance(frame, InputAudioRawFrame):
            await self._handle_input_audio(frame)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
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
            target_rate=OPENAI_LIVE_SAMPLE_RATE,
        )
        if not pcm:
            return
        self._input_pcm_buf.extend(pcm)
        while len(self._input_pcm_buf) >= OPENAI_LIVE_INPUT_CHUNK_BYTES:
            chunk = bytes(self._input_pcm_buf[:OPENAI_LIVE_INPUT_CHUNK_BYTES])
            del self._input_pcm_buf[:OPENAI_LIVE_INPUT_CHUNK_BYTES]
            await self._ws_send(
                {
                    "type": "session.input_audio.append",
                    "audio": base64.b64encode(chunk).decode("ascii"),
                }
            )

    def _backend_busy(self) -> bool:
        return bool(self._active_delegations) or self._in_flight_tool_calls > 0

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

            now = time.monotonic()
            if self._turn_user_audio_end_time > 0 and now < self._turn_user_audio_end_time:
                await asyncio.sleep(
                    self._turn_user_audio_end_time - now + self._turn_settle_secs
                )

            if self._backend_busy():
                logger.debug(f"[OpenAILive] Deferring turn flush ({reason}): delegation running")
                return

            if self._awaiting_post_tool_response:
                elapsed = time.monotonic() - self._last_tool_result_monotonic
                if elapsed < self._post_tool_fallback_secs:
                    logger.debug(
                        f"[OpenAILive] Deferring turn flush ({reason}): "
                        f"awaiting post-delegation speech ({elapsed:.1f}s elapsed)"
                    )
                    return

            # Output seen only before the user finished (a backchannel): give the
            # real answer time to start before advancing.
            if self._turn_user_audio_end_time > 0 and not self._saw_model_output_after_user_end:
                quiet = time.monotonic() - self._turn_user_audio_end_time
                if quiet < self._backchannel_wait_secs:
                    await asyncio.sleep(max(0.5, self._backchannel_wait_secs - quiet))
                    if self._backend_busy():
                        return

            await self._finish_model_response(reason=reason)
        except asyncio.CancelledError:
            pass

    async def _finish_model_response(self, *, reason: str) -> None:
        if not (self._response_active or self._tts_active or self._saw_model_transcript_in_turn):
            return
        logger.info(f"[OpenAILive] Finishing model response (reason={reason})")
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
        self._awaiting_post_tool_response = False
        self._last_tool_result_monotonic = 0.0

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
        self._awaiting_post_tool_response = False
        if self._turn_user_audio_end_time <= 0 or now >= self._turn_user_audio_end_time - 0.5:
            self._saw_model_output_after_user_end = True

    def _maybe_schedule_settle_flush(self, *, reason: str) -> None:
        if self._flush_task is not None and not self._flush_task.done():
            return
        if self._backend_busy() or self._awaiting_post_tool_response:
            return
        self._schedule_turn_flush(self._turn_settle_secs, reason=reason)

    async def _handle_output_audio_delta(self, raw_event: dict[str, Any]) -> None:
        data_b64 = raw_event.get("delta") or raw_event.get("audio")
        if not data_b64:
            return
        audio_bytes = base64.b64decode(data_b64)
        if is_tiny_zero_pcm_chunk(audio_bytes):
            return

        now = time.monotonic()
        audio_frame = TTSAudioRawFrame(
            audio=audio_bytes,
            sample_rate=OPENAI_LIVE_SAMPLE_RATE,
            num_channels=OPENAI_LIVE_CHANNELS,
        )
        if is_audible_pcm16(audio_bytes, rms_threshold_db=self._silence_rms_db):
            self._cancel_flush_task()
            self._last_audible_audio_monotonic = now
            self._saw_audible_audio_in_turn = True
            self._mark_model_activity()
            await self._ensure_response_started(with_tts=True)
            await self.push_frame(audio_frame)
            return

        # Forward short intra-utterance pauses, then stop feeding silence so
        # NullAudioOutputTransport emits BotStoppedSpeaking.
        if not (self._tts_active and self._last_audible_audio_monotonic > 0):
            return
        if now - self._last_audible_audio_monotonic <= self._silence_passthrough_secs:
            await self.push_frame(audio_frame)
        else:
            self._maybe_schedule_settle_flush(reason="silence_settle")

    async def _handle_output_transcript_delta(self, raw_event: dict[str, Any]) -> None:
        text = raw_event.get("delta") or raw_event.get("text")
        if not text:
            return
        self._cancel_flush_task()
        self._saw_model_transcript_in_turn = True
        self._mark_model_activity()
        await self._ensure_response_started(with_tts=False)
        llm_text_frame = LLMTextFrame(text)
        llm_text_frame.append_to_context = False
        await self.push_frame(llm_text_frame)
        tts_text_frame = TTSTextFrame(text, aggregated_by=AggregationType.SENTENCE)
        tts_text_frame.includes_inter_frame_spaces = True
        await self.push_frame(tts_text_frame)

    async def _handle_delegation_created(self, raw_event: dict[str, Any]) -> None:
        delegation = raw_event.get("delegation") or {}
        delegation_id = str(
            raw_event.get("delegation_id") or delegation.get("id") or raw_event.get("item_id") or ""
        )
        target = str(raw_event.get("target") or delegation.get("target") or "responses")
        if not delegation_id or target != "responses":
            return
        self._cancel_flush_task()
        self._active_delegations.add(delegation_id)
        response_id = raw_event.get("response_id") or delegation.get("response_id")
        if response_id:
            self._response_delegations[str(response_id)] = delegation_id
        logger.info(f"[OpenAILive] Delegation started (id={delegation_id})")

    async def _handle_response_event(self, envelope: dict[str, Any]) -> None:
        event = envelope.get("event") or {}
        event_type = str(event.get("type") or "")
        delegation_id = str(envelope.get("delegation_id") or "")
        response = event.get("response") or {}
        response_id = str(response.get("id") or event.get("response_id") or "")

        if event_type == "response.created":
            if delegation_id:
                self._active_delegations.add(delegation_id)
                if response_id:
                    self._response_delegations[response_id] = delegation_id
            return

        if event_type == "response.output_item.done":
            item = event.get("item") or {}
            if item.get("type") == "function_call":
                # Item events carry no response ID, only the envelope's
                # delegation_id, so pending calls are tracked per delegation.
                self._delegations_with_calls.add(delegation_id)
                await self._handle_function_call(item)
            return

        if event_type not in _TERMINAL_RESPONSE_EVENTS:
            return

        usage = self._record_usage_payload(response.get("usage"))
        if usage is not None:
            await self.start_llm_usage_metrics(usage)

        delegation_id = delegation_id or self._response_delegations.get(response_id, "")
        had_calls = delegation_id in self._delegations_with_calls
        self._delegations_with_calls.discard(delegation_id)
        self._response_delegations.pop(response_id, None)

        if event_type == "response.completed" and had_calls:
            # All function outputs were sent while handling output_item.done;
            # resume the backend so it can use them.
            await self._ws_send({"type": "response.create"})
            logger.info(f"[OpenAILive] Resumed delegation {delegation_id} with response.create")
            return

        if event_type != "response.completed":
            logger.warning(
                f"[OpenAILive] Delegated response ended with {event_type} "
                f"(delegation={delegation_id}, status={response.get('status')})"
            )
        self._active_delegations.discard(delegation_id)
        if not self._active_delegations:
            self._awaiting_post_tool_response = True
            self._last_tool_result_monotonic = time.monotonic()
            self._schedule_turn_flush(
                self._post_tool_fallback_secs, reason="post_delegation_fallback"
            )

    async def _handle_function_call(self, item: dict[str, Any]) -> None:
        call_id = str(item.get("call_id") or "")
        name = str(item.get("name") or "")
        args = _safe_parse_tool_args(item.get("arguments"))
        if not name or not call_id:
            logger.warning(f"[OpenAILive] Ignoring malformed function_call: {item}")
            return

        self._cancel_flush_task()
        self._in_flight_tool_calls += 1
        logger.info(f"[OpenAILive] Executing function_call: name={name}, call_id={call_id}, args={args}")
        # run_function_calls() schedules handlers in the background; wait on the
        # FunctionCallResultFrame for this exact call_id (see broadcast_frame).
        result_future: asyncio.Future[Any] | None = None
        if self.has_function(name) or (None in self._functions):
            result_future = asyncio.get_running_loop().create_future()
            self._pending_tool_futures[call_id] = result_future
        try:
            await self.run_function_calls(
                [
                    FunctionCallFromLLM(
                        context=self._context,
                        tool_call_id=call_id,
                        function_name=name,
                        arguments=args,
                    )
                ]
            )
            tool_result = (
                await asyncio.wait_for(result_future, timeout=15.0)
                if result_future is not None
                else None
            )
            if tool_result is None:
                tool_result = (
                    self._get_last_tool_result()
                    if self._get_last_tool_result is not None
                    else {"status": "success"}
                )
        except Exception as exc:  # noqa: BLE001
            logger.error(f"[OpenAILive] Failed executing function_call {name}: {exc}")
            tool_result = {"status": "error", "message": str(exc)}
        finally:
            self._pending_tool_futures.pop(call_id, None)
            self._in_flight_tool_calls = max(0, self._in_flight_tool_calls - 1)

        await self._ws_send(
            {
                "type": "response.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps(tool_result),
                },
            }
        )
        logger.info(f"[OpenAILive] Sent function_call_output for name={name}, call_id={call_id}")

    def _record_usage_payload(self, usage: Any) -> LLMTokenUsage | None:
        """Per-response Responses token usage (Live audio is billed in seconds)."""
        if not isinstance(usage, dict):
            return None
        prompt_tokens = int(usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        if total_tokens <= 0:
            return None
        cached = (usage.get("input_tokens_details") or {}).get("cached_tokens")
        return LLMTokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cache_read_input_tokens=int(cached) if cached is not None else None,
        )

    async def _handle_error_event(self, raw_event: dict[str, Any]) -> bool:
        """Returns True to keep reading, False to exit the receive loop."""
        err = raw_event.get("error") or {}
        code = str(err.get("code") or err.get("type") or "").lower()
        message = str(err.get("message") or "")
        logger.error(f"[OpenAILive] Server error: code={code!r}, message={message!r}")

        if code in _RETRYABLE_ERROR_CODES:
            self._should_reconnect = True
            self._reconnect_backoff_secs = 3.0 if "rate" in code else 1.5
            return False
        if code in _FATAL_ERROR_CODES or not self._api_session_ready:
            self._fatal_error = True
            await self.push_error(error_msg=f"GPT-Live error ({code or 'unknown'}): {message}")
            return False
        return True

    async def _receive_task_handler(self) -> None:
        try:
            async for message in self._websocket:
                try:
                    raw_event = json.loads(message)
                    event_type = str(raw_event.get("type") or "")

                    if event_type == "session.started":
                        self._session_id = (raw_event.get("session") or {}).get("id")
                        logger.info(f"[OpenAILive] Session started (id={self._session_id})")
                        self._api_session_ready = True
                        self._session_ready_event.set()
                    elif event_type == "session.output_audio.delta":
                        await self._handle_output_audio_delta(raw_event)
                    elif event_type == "session.output_transcript.delta":
                        await self._handle_output_transcript_delta(raw_event)
                    elif event_type == "session.delegation.created":
                        await self._handle_delegation_created(raw_event)
                    elif event_type == "response.event":
                        await self._handle_response_event(raw_event)
                    elif event_type == "session.closed":
                        reason = str(raw_event.get("reason") or "")
                        logger.info(f"[OpenAILive] Session closed (reason={reason})")
                        if reason in _RECONNECT_CLOSE_REASONS:
                            self._should_reconnect = True
                        elif reason == "content" and not self._disconnecting:
                            self._fatal_error = True
                            await self.push_error(error_msg="GPT-Live session closed by safety filter")
                        break
                    elif event_type == "error":
                        if not await self._handle_error_event(raw_event):
                            break
                    else:
                        logger.trace(f"[OpenAILive] Ignoring event: {event_type}")
                except Exception as exc:  # noqa: BLE001
                    logger.warning(f"[OpenAILive] Error processing event: {exc}")
        except Exception as exc:  # noqa: BLE001
            if not self._disconnecting:
                logger.warning(f"[OpenAILive] WebSocket receive loop ended: {exc}")

        await self._handle_ws_close()

    async def _handle_ws_close(self) -> None:
        if self._disconnecting or self._fatal_error:
            return
        close_code = getattr(self._websocket, "close_code", None) if self._websocket else None
        if not self._should_reconnect and close_code is not None and close_code != 1000:
            logger.warning(f"[OpenAILive] Unexpected close ({close_code}); reconnecting")
            self._should_reconnect = True
            self._reconnect_backoff_secs = 2.0
        if self._should_reconnect:
            await self._reconnect()

    async def _reconnect(self) -> None:
        """Start a fresh session; the pipeline re-seeds history via set_system_instruction."""
        if self._on_reconnecting:
            try:
                self._on_reconnecting()
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"[OpenAILive] Error in on_reconnecting: {exc}")

        backoff = self._reconnect_backoff_secs
        self._reconnect_backoff_secs = 0.0
        self._should_reconnect = False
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
                    logger.debug(f"[OpenAILive] Ignoring error closing old socket: {exc}")
            if backoff > 0:
                await asyncio.sleep(backoff)

            connected = await self._connect(emit_error=False)
            if connected and await self.wait_for_session_ready(timeout=15.0):
                self._consecutive_reconnect_failures = 0
                if self._on_reconnected:
                    try:
                        self._on_reconnected()
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(f"[OpenAILive] Error in on_reconnected: {exc}")
                return

            self._consecutive_reconnect_failures += 1
            logger.warning(
                f"[OpenAILive] Reconnect attempt {self._consecutive_reconnect_failures}/"
                f"{self._max_reconnect_attempts} failed"
            )
            backoff = min(2.0 * (2 ** (self._consecutive_reconnect_failures - 1)), 16.0)

        if not self._disconnecting and not self._fatal_error:
            await self.push_error(
                error_msg=(
                    f"GPT-Live failed to reconnect after {self._max_reconnect_attempts} attempts"
                ),
                fatal=True,
            )


class OpenAILivePipeline(GeminiLiveInteractionsPipeline):
    """Pipeline for OpenAI GPT-Live over the Live WebSocket API.

    Requires ``OPENAI_API_KEY``, or ``INTELLIGENCE_GATEWAY_URL`` and
    ``INTELLIGENCE_GATEWAY_API_KEY`` to run the session through
    intelligence-gateway. Optional environment variables:
    - ``OPENAI_LIVE_URL``: WebSocket URL override
    - ``OPENAI_LIVE_DELEGATION_MODEL``: Responses backend model that runs tools
      (default: ``gpt-6.2-sol``)
    - ``OPENAI_LIVE_DELEGATION_REASONING_EFFORT``: backend reasoning effort
    - ``OPENAI_LIVE_VOICE``: output voice (default: server default)
    - ``OPENAI_LIVE_SPEECH_EAGERNESS``: ``low``/``medium``/``high``
    """

    live_service_class = OpenAILiveLLMService

    def _uses_manual_vad(self) -> bool:
        return False

    def _build_effective_instructions(self) -> str:
        base_instruction = getattr(self.benchmark, "system_instruction", "") or ""
        if self._rehydration_turns:
            _, suffix = self.build_rehydration_history(self._rehydration_turns)
            base_instruction = base_instruction + suffix
            logger.info(
                f"[OpenAILive] Enriched instructions with "
                f"{len(self._rehydration_turns)} golden turns ({len(base_instruction)} chars)"
            )
        return base_instruction

    def _create_llm(self, service_class: type | None, model: str) -> FrameProcessor:
        tools_payload = convert_tools_schema_to_responses(
            getattr(self.benchmark, "tools_schema", None)
        )
        base_url, api_key, route = resolve_openai_live_connection(model)
        delegation_model = (
            os.getenv("OPENAI_LIVE_DELEGATION_MODEL", "").strip()
            or OPENAI_LIVE_DEFAULT_DELEGATION_MODEL
        )
        voice = os.getenv("OPENAI_LIVE_VOICE", "").strip() or None
        logger.info(
            f"Using GPT-Live at {base_url} (route={route}, model={model}, "
            f"delegation_model={delegation_model}, tools={len(tools_payload)})"
        )
        return OpenAILiveLLMService(
            api_key=api_key,
            model=model,
            system_instruction=self._build_effective_instructions(),
            delegation_policy=build_delegation_policy(tools_payload),
            tools_payload=tools_payload,
            base_url=base_url,
            voice=voice,
            speech_eagerness=resolve_openai_live_speech_eagerness(),
            delegation_model=delegation_model,
            delegation_reasoning_effort=resolve_openai_live_reasoning_effort(),
            get_last_tool_result=self._get_last_tool_result,
            on_reconnecting=self._on_ws_reconnecting,
            on_reconnected=self._on_ws_reconnected,
        )
