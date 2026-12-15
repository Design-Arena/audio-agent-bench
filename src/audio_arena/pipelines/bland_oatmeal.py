"""Bland Oatmeal 1 pipeline for Bland AI's Model Garden speech-to-speech WebSocket API.

Endpoint & protocol reference:
    https://docs.bland.ai/api-v1/post/oatmeal

Bland Oatmeal 1 uses an OpenAI-Realtime-compatible JSON WebSocket protocol at
``wss://api.bland.ai/v1/oatmeal`` with several important differences handled here:

- The path already selects the model; passing ``?model=<other>`` fails with
  ``model_not_found`` (only ``oatmeal`` is accepted if sent).
- ``session.update`` must be sent once before the first audio append (configuration
  locks on the first ``input_audio_buffer.append`` or 300 ms after ``session.created``).
- Oatmeal has no tool calling and no text-only output modality: sending non-empty
  ``tools``, ``output_modalities`` other than ``["audio"]``, or
  ``audio.input.turn_detection: null`` returns ``invalid_session``.
- ``session.instructions`` is capped at 20,000 characters.
- Turns are strictly automatic via server VAD; ``response.create``,
  ``input_audio_buffer.commit``, and ``conversation.item.create/delete/retrieve``
  return ``unsupported_event``.
- Input and output audio default to 24 kHz, 16-bit signed little-endian mono PCM
  (``audio/pcm``), streamed continuously at real-time pace including silence.
- Sessions have a 10-minute lifetime and end with an ``error`` event
  (``code="session_expired"``) followed by WebSocket close code ``1000``.
- Account defaults are 2 concurrent sessions and 10 session starts per minute.

Usage:
    uv run audio-arena run appointment_bench --model bland-oatmeal-1
    uv run audio-arena run appointment_bench --model oatmeal-1 --rehydrate --parallel 2
"""

import asyncio
import base64
import json
import os
import struct
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from loguru import logger
from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.openai.realtime import events as rt_events
from pipecat.services.openai.realtime.llm import (
    CurrentAudioResponse,
    OpenAIRealtimeLLMService,
)

from audio_arena.pipelines.openai_realtime import ReconnectOnDisconnectMixin
from audio_arena.pipelines.realtime import RealtimePipeline

BLAND_OATMEAL_DEFAULT_BASE_URL = "wss://api.bland.ai/v1/oatmeal"
BLAND_OATMEAL_CANONICAL_MODEL = "bland-oatmeal-1"
BLAND_OATMEAL_WIRE_MODEL = "oatmeal"
BLAND_SAMPLE_RATE = 24000
BLAND_CHANNELS = 1
BLAND_SAMPLE_WIDTH = 2  # 16-bit signed little-endian PCM
# 2 seconds of 24 kHz 16-bit mono PCM (96 KiB raw -> 128 KiB base64), well below
# Bland's 256 KiB WebSocket message limit (close code 1009).
BLAND_MAX_AUDIO_CHUNK_BYTES = 96_000
BLAND_MAX_INSTRUCTION_CHARS = 20_000

_UNSUPPORTED_CLIENT_EVENTS = frozenset(
    {
        "response.create",
        "input_audio_buffer.commit",
        "conversation.item.create",
        "conversation.item.delete",
        "conversation.item.retrieve",
        "output_audio_buffer.clear",
    }
)

_NON_FATAL_EVENT_ERRORS = frozenset(
    {
        "invalid_json",
        "unknown_event",
        "unsupported_event",
        "invalid_audio",
        "invalid_session",
        "response_cancel_not_active",
    }
)

_RECONNECTABLE_SESSION_ERRORS = frozenset(
    {
        "session_expired",
        "server_restarting",
        "model_busy",
        "model_unavailable",
        "state_lookup_failed",
        "rate_limited",
    }
)

_FATAL_ACCOUNT_ERRORS = frozenset(
    {
        "auth_failed",
        "not_enabled",
        "model_not_found",
        "region_unavailable",
        "user_banned",
        "org_deleted",
        "org_suspended",
        "org_stripe_overdue",
        "insufficient_credits",
        "model_version_unavailable",
    }
)


def _downmix_pcm16_to_mono(pcm_bytes: bytes, num_channels: int) -> bytes:
    """Downmix interleaved 16-bit PCM audio to mono by averaging channels."""
    if num_channels <= 1 or not pcm_bytes:
        return pcm_bytes
    frame_width = num_channels * BLAND_SAMPLE_WIDTH
    usable_len = (len(pcm_bytes) // frame_width) * frame_width
    if usable_len == 0:
        return b""
    samples = struct.unpack(f"<{usable_len // 2}h", pcm_bytes[:usable_len])
    mono = [
        int(sum(samples[i : i + num_channels]) / num_channels)
        for i in range(0, len(samples), num_channels)
    ]
    return struct.pack(f"<{len(mono)}h", *mono)


def _resample_pcm16(pcm_bytes: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Linear-interpolation resample of 16-bit mono PCM."""
    if src_rate == dst_rate or not pcm_bytes:
        return pcm_bytes
    usable_len = len(pcm_bytes) & ~1
    if usable_len == 0:
        return b""
    samples = struct.unpack(f"<{usable_len // 2}h", pcm_bytes[:usable_len])
    n_src = len(samples)
    if n_src == 0:
        return b""
    n_dst = max(1, round(n_src * dst_rate / src_rate))
    ratio = src_rate / dst_rate
    out = []
    for i in range(n_dst):
        src_idx = i * ratio
        idx = int(src_idx)
        frac = src_idx - idx
        s0 = samples[min(idx, n_src - 1)]
        s1 = samples[min(idx + 1, n_src - 1)]
        val = round(s0 + frac * (s1 - s0))
        out.append(max(-32768, min(32767, val)))
    return struct.pack(f"<{len(out)}h", *out)


def _prepare_bland_pcm16(
    pcm_bytes: bytes,
    *,
    sample_rate: int,
    num_channels: int = 1,
) -> bytes:
    """Normalize raw PCM16 bytes to 24 kHz mono whole-sample PCM16 for Oatmeal."""
    if not pcm_bytes:
        return b""
    mono = _downmix_pcm16_to_mono(pcm_bytes, num_channels)
    if not mono:
        return b""
    # Ensure whole 16-bit samples before resampling or sending.
    usable_len = len(mono) & ~1
    if usable_len == 0:
        return b""
    mono = mono[:usable_len]
    if sample_rate != BLAND_SAMPLE_RATE:
        mono = _resample_pcm16(mono, sample_rate, BLAND_SAMPLE_RATE)
    return mono


def _parse_interruption_setting(raw_value: str | None) -> float:
    """Parse and validate BLAND_OATMEAL_INTERRUPTION in [0.0, 1.0]."""
    if raw_value is None or raw_value.strip() == "":
        return 0.0
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"BLAND_OATMEAL_INTERRUPTION must be a float between 0.0 and 1.0, got {raw_value!r}"
        ) from exc
    if not (0.0 <= value <= 1.0):
        raise ValueError(
            f"BLAND_OATMEAL_INTERRUPTION must be between 0.0 and 1.0, got {value}"
        )
    return value


def build_igw_realtime_url(
    gateway_url: str,
    *,
    model: str = BLAND_OATMEAL_CANONICAL_MODEL,
) -> str:
    """Build an ``intelligence-gateway`` realtime WebSocket URL from a base URL.

    Accepts ``https://``, ``http://``, ``wss://``, or ``ws://`` base URLs and
    returns ``wss://<host>/v1/realtime?model=bland-oatmeal-1`` (or ``ws://``
    for ``http://`` / ``ws://``).
    """
    raw = gateway_url.strip()
    parts = urlsplit(raw)
    scheme_map = {
        "https": "wss",
        "http": "ws",
        "wss": "wss",
        "ws": "ws",
    }
    ws_scheme = scheme_map.get(parts.scheme.lower())
    if not ws_scheme or not parts.netloc:
        raise ValueError(
            f"INTELLIGENCE_GATEWAY_URL must use http(s):// or ws(s):// with a host, got {gateway_url!r}"
        )

    base_path = parts.path.rstrip("/")
    if base_path.endswith("/v1/realtime"):
        path = base_path
    elif base_path.endswith("/v1"):
        path = f"{base_path}/realtime"
    else:
        path = f"{base_path}/v1/realtime"

    igw_model = (
        BLAND_OATMEAL_CANONICAL_MODEL
        if model.lower() in {"oatmeal", "oatmeal-1", BLAND_OATMEAL_CANONICAL_MODEL}
        else model
    )
    query_items = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != "model"]
    query_items.insert(0, ("model", igw_model))
    return urlunsplit((ws_scheme, parts.netloc, path, urlencode(query_items), ""))


def resolve_bland_connection_config(
    model: str = BLAND_OATMEAL_CANONICAL_MODEL,
) -> tuple[str, str, str]:
    """Resolve ``(base_url, api_key, route_mode)`` for Bland Oatmeal 1.

    Precedence:
    1. Explicit ``BLAND_OATMEAL_BASE_URL`` (verbatim) using ``BLAND_API_KEY`` or
       ``INTELLIGENCE_GATEWAY_API_KEY`` fallback.
    2. Direct Bland API (``wss://api.bland.ai/v1/oatmeal``) when ``BLAND_API_KEY`` is set.
    3. ``intelligence-gateway`` (``wss://<host>/v1/realtime?model=bland-oatmeal-1``)
       when both ``INTELLIGENCE_GATEWAY_URL`` and ``INTELLIGENCE_GATEWAY_API_KEY`` are set.
    """
    explicit_base_url = os.getenv("BLAND_OATMEAL_BASE_URL", "").strip()
    bland_api_key = os.getenv("BLAND_API_KEY")
    igw_api_key = os.getenv("INTELLIGENCE_GATEWAY_API_KEY")
    igw_url = os.getenv("INTELLIGENCE_GATEWAY_URL", "").strip()

    if explicit_base_url:
        api_key = bland_api_key or igw_api_key
        if not api_key:
            raise OSError(
                "BLAND_API_KEY (or INTELLIGENCE_GATEWAY_API_KEY) environment variable is required "
                "when BLAND_OATMEAL_BASE_URL is set"
            )
        return explicit_base_url, api_key, "custom"

    if bland_api_key:
        return BLAND_OATMEAL_DEFAULT_BASE_URL, bland_api_key, "direct"

    if igw_url and igw_api_key:
        return build_igw_realtime_url(igw_url, model=model), igw_api_key, "intelligence-gateway"

    raise OSError(
        "BLAND_API_KEY environment variable is required for Bland Oatmeal models "
        "(or set both INTELLIGENCE_GATEWAY_URL and INTELLIGENCE_GATEWAY_API_KEY "
        "to route through intelligence-gateway)"
    )


def _format_history_entry(entry: dict[str, Any], max_entry_chars: int = 600) -> str:
    """Format a single conversation history entry within a character cap."""
    lines = [f"User: {entry.get('user', '')}"]
    if entry.get("tool_calls"):
        for tc in entry["tool_calls"]:
            lines.append(f"  [Tool call: {tc['name']}({tc['args']})]")
    if entry.get("tool_results"):
        for tr in entry["tool_results"]:
            lines.append(f"  [Tool result: {json.dumps(tr.get('response', {}))}]")
    lines.append(f"Assistant: {entry.get('assistant', '')}")
    block = "\n".join(lines)
    if len(block) > max_entry_chars:
        block = block[: max_entry_chars - 15] + "... [truncated]"
    return block


def fit_instructions_with_history(
    base_instruction: str,
    history_entries: list[dict[str, Any]],
    *,
    max_chars: int = BLAND_MAX_INSTRUCTION_CHARS,
    max_single_entry_chars: int = 600,
    min_history_reserve: int = 3000,
    header_title: str = "CONVERSATION HISTORY",
) -> str:
    """Fit system instructions and optional history within Bland's 20,000-char cap.

    When history is present and the base instruction alone would exceed or fill
    ``max_chars`` (e.g. ``conversation_bench`` at ~49k chars), truncates the
    base instruction so at least ``min_history_reserve`` chars remain for recent
    and state-bearing turns.
    """
    if not history_entries:
        if len(base_instruction) <= max_chars:
            return base_instruction
        return base_instruction[:max_chars]

    header = (
        f"\n\n--- {header_title} ---\n"
        "The following is the conversation so far. The user's name, "
        "preferences, and any prior actions or decisions are still in effect. "
        "Continue naturally.\n\n"
    )

    max_base_chars = max(0, max_chars - len(header) - min_history_reserve)
    if (
        len(base_instruction) > max_chars
        or (
            len(base_instruction) > max_base_chars
            and len(base_instruction) + len(header) > max_chars
        )
    ):
        effective_base = base_instruction[:max_base_chars]
    else:
        effective_base = base_instruction

    budget = max_chars - len(effective_base) - len(header)
    if budget <= 0:
        return base_instruction[:max_chars]

    # Prioritize entries with tool calls (state changes) plus the most recent turns,
    # preserving original chronological order in the rendered prompt.
    indexed = list(enumerate(history_entries))
    selected_blocks: dict[int, str] = {}
    used_chars = 0

    for idx, entry in indexed:
        if not entry.get("tool_calls"):
            continue
        block = _format_history_entry(entry, max_entry_chars=max_single_entry_chars)
        sep = 1 if selected_blocks else 0
        if used_chars + sep + len(block) > budget:
            break
        selected_blocks[idx] = block
        used_chars += sep + len(block)

    for idx, entry in reversed(indexed):
        if idx in selected_blocks:
            continue
        block = _format_history_entry(entry, max_entry_chars=max_single_entry_chars)
        sep = 1 if selected_blocks else 0
        if used_chars + sep + len(block) > budget:
            break
        selected_blocks[idx] = block
        used_chars += sep + len(block)

    if not selected_blocks:
        return base_instruction[:max_chars]

    ordered_blocks = [selected_blocks[i] for i in sorted(selected_blocks)]
    result = effective_base + header + "\n".join(ordered_blocks)
    return result[:max_chars]


class BlandOatmealLLMService(ReconnectOnDisconnectMixin, OpenAIRealtimeLLMService):
    """Bland AI Oatmeal 1 WebSocket speech-to-speech service.

    Extends ``OpenAIRealtimeLLMService`` with Bland Oatmeal 1 protocol handling:
    - Connects to ``wss://api.bland.ai/v1/oatmeal`` without a mismatched
      ``?model=`` query parameter.
    - Sends a single Oatmeal-schema ``session.update`` on ``session.created``
      (no ``tools``, ``audio/pcm`` 24 kHz I/O, ``voice: "default"``,
      ``bland.interruption``).
    - Gates outbound ``input_audio_buffer.append`` until ``session.updated``
      arrives so configuration never locks on empty defaults.
    - Blocks unsupported client events (``response.create``,
      ``input_audio_buffer.commit``, ``conversation.item.create``, etc.).
    - Parses server events directly from JSON to handle Bland-specific fields
      and minimal usage payloads cleanly.
    - Auto-reconnects on ``session_expired`` (10-minute limit, close code 1000)
      and transient server errors while stopping on fatal auth/account errors.
    """

    def __init__(
        self,
        *,
        interruption: float = 0.0,
        on_reconnecting: Callable[[], None] | None = None,
        on_reconnected: Callable[[], None] | None = None,
        max_reconnect_attempts: int = 5,
        **kwargs,
    ):
        raw_base_url = kwargs.get("base_url", BLAND_OATMEAL_DEFAULT_BASE_URL)
        kwargs.setdefault("base_url", raw_base_url)
        super().__init__(**kwargs)
        # OpenAIRealtimeLLMService appends ?model={model}, which Bland rejects
        # with model_not_found for any value other than "oatmeal".
        self.base_url = raw_base_url
        self._interruption = interruption
        self._max_reconnect_attempts = max_reconnect_attempts
        self._init_reconnection_callbacks(on_reconnecting, on_reconnected)

        self._bland_initial_session_configured = False
        self._session_ready_event = asyncio.Event()
        self._active_response_id: str | None = None
        self._saw_transcript_delta_for_response = False
        self._audio_done_pushed_for_response = False
        self._should_reconnect_after_close = False
        self._reconnect_backoff_secs = 0.0
        self._fatal_error = False
        self._consecutive_reconnect_failures = 0
        self._current_audio_response: CurrentAudioResponse | None = None  # type: ignore[assignment]

    async def wait_for_session_ready(self, timeout: float = 15.0) -> bool:
        """Wait until ``session.updated`` confirms Oatmeal is configured."""
        if self._api_session_ready:
            return True
        try:
            await asyncio.wait_for(self._session_ready_event.wait(), timeout=timeout)
            return True
        except TimeoutError:
            logger.warning(
                f"[Bland Oatmeal] Timed out after {timeout:.1f}s waiting for session.updated"
            )
            return False

    def _build_session_update_payload(self) -> dict[str, Any]:
        """Build the exact session.update payload accepted by Bland Oatmeal."""
        instructions = self._session_properties.instructions or ""
        if not instructions and self._context is not None:
            adapter = self.get_llm_adapter()
            params = adapter.get_llm_invocation_params(self._context)
            instructions = params.get("system_instruction") or ""

        if len(instructions) > BLAND_MAX_INSTRUCTION_CHARS:
            logger.warning(
                f"[Bland Oatmeal] Instructions exceed {BLAND_MAX_INSTRUCTION_CHARS} chars "
                f"({len(instructions)} chars); truncating to avoid invalid_session."
            )
            instructions = instructions[:BLAND_MAX_INSTRUCTION_CHARS]

        return {
            "type": "session.update",
            "session": {
                "model": BLAND_OATMEAL_WIRE_MODEL,
                "output_modalities": ["audio"],
                "instructions": instructions,
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": BLAND_SAMPLE_RATE},
                    },
                    "output": {
                        "format": {"type": "audio/pcm", "rate": BLAND_SAMPLE_RATE},
                        "voice": "default",
                    },
                },
                "bland": {
                    "interruption": self._interruption,
                },
            },
        }

    async def _update_settings(self):
        """Send session.update once per WebSocket session before audio starts."""
        if self._bland_initial_session_configured:
            logger.debug("[Bland Oatmeal] Session already configured; skipping duplicate session.update")
            return
        self._bland_initial_session_configured = True
        payload = self._build_session_update_payload()
        logger.info(
            "[Bland Oatmeal] Sending session.update "
            f"(model={payload['session']['model']}, "
            f"instructions={len(payload['session']['instructions'])} chars, "
            f"interruption={self._interruption})"
        )
        await self._ws_send(payload)

    async def send_client_event(self, event: rt_events.ClientEvent):
        """Guard against client events that Oatmeal rejects with unsupported_event."""
        event_type = getattr(event, "type", None)
        if event_type in _UNSUPPORTED_CLIENT_EVENTS:
            logger.debug(f"[Bland Oatmeal] Dropping unsupported client event: {event_type}")
            return
        if event_type == "session.update":
            await self._update_settings()
            return
        await super().send_client_event(event)

    async def _create_response(self):
        """No-op: Oatmeal is driven automatically by incoming audio and rejects response.create."""
        logger.debug("[Bland Oatmeal] Ignoring _create_response (turns are audio-driven)")

    async def _handle_user_stopped_speaking(self, frame):
        """No-op: Oatmeal uses mandatory server VAD and rejects input_audio_buffer.commit."""
        logger.debug("[Bland Oatmeal] Ignoring _handle_user_stopped_speaking (server VAD active)")

    async def _handle_interruption(self):
        """Avoid sending unsupported/spurious cancel events when interruptions are disabled."""
        if self._active_response_id:
            await self._ws_send(
                {
                    "type": "response.cancel",
                    "response_id": self._active_response_id,
                }
            )
            self._active_response_id = None
        await self._truncate_current_audio_response()
        await self.stop_all_metrics()
        if self._current_assistant_response:
            await self.push_frame(LLMFullResponseEndFrame())
            await self.push_frame(TTSStoppedFrame())
            self._current_assistant_response = None

    async def _send_user_audio(self, frame):
        """Stream 24 kHz mono PCM16 audio chunks after session.updated is confirmed."""
        if not self._api_session_ready or self._disconnecting or not self._websocket:
            return
        pcm = _prepare_bland_pcm16(
            frame.audio,
            sample_rate=frame.sample_rate,
            num_channels=frame.num_channels,
        )
        if not pcm:
            return
        for offset in range(0, len(pcm), BLAND_MAX_AUDIO_CHUNK_BYTES):
            chunk = pcm[offset : offset + BLAND_MAX_AUDIO_CHUNK_BYTES]
            await self._ws_send(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(chunk).decode("ascii"),
                }
            )

    async def _handle_bland_audio_delta(self, raw_event: dict[str, Any]) -> None:
        delta = raw_event.get("delta")
        if not delta:
            return
        await self.stop_ttfb_metrics()

        item_id = raw_event.get("item_id") or self._active_response_id or "oatmeal_item"
        content_index = int(raw_event.get("content_index") or 0)

        if self._current_audio_response and self._current_audio_response.item_id != item_id:
            logger.debug("[Bland Oatmeal] Replacing previous active audio response tracker")
            self._current_audio_response = None

        if not self._current_audio_response:
            self._current_audio_response = CurrentAudioResponse(
                item_id=item_id,
                content_index=content_index,
                start_time_ms=int(time.time() * 1000),
            )
            self._audio_done_pushed_for_response = False
            await self.push_frame(TTSStartedFrame())

        audio_bytes = base64.b64decode(delta)
        self._current_audio_response.total_size += len(audio_bytes)
        await self.push_frame(
            TTSAudioRawFrame(
                audio=audio_bytes,
                sample_rate=BLAND_SAMPLE_RATE,
                num_channels=BLAND_CHANNELS,
            )
        )

    async def _handle_bland_audio_done(self) -> None:
        if self._current_audio_response and not self._audio_done_pushed_for_response:
            self._audio_done_pushed_for_response = True
            await self.push_frame(TTSStoppedFrame())

    async def _handle_bland_response_done(self, raw_event: dict[str, Any]) -> None:
        response = raw_event.get("response") or {}
        status = response.get("status", "completed")
        self._active_response_id = None

        usage = response.get("usage")
        if isinstance(usage, dict):
            input_tokens = int(usage.get("input_tokens") or 0)
            output_tokens = int(usage.get("output_tokens") or 0)
            total_tokens = int(usage.get("total_tokens") or (input_tokens + output_tokens))
            input_details = usage.get("input_token_details")
            cached_tokens = (
                input_details.get("cached_tokens")
                if isinstance(input_details, dict)
                else None
            )
            tokens = LLMTokenUsage(
                prompt_tokens=input_tokens,
                completion_tokens=output_tokens,
                total_tokens=total_tokens,
                cache_read_input_tokens=cached_tokens,
            )
            await self.start_llm_usage_metrics(tokens)

        await self.stop_processing_metrics()

        if status == "failed":
            details = response.get("status_details")
            logger.error(f"[Bland Oatmeal] Response failed: status_details={details}")

        # If a response ended/cancelled without emitting response.output_audio.done,
        # still close out TTS state so TurnGate / transcript shim can flush cleanly.
        if self._current_audio_response and not self._audio_done_pushed_for_response:
            self._audio_done_pushed_for_response = True
            await self.push_frame(TTSStoppedFrame())

        await self.push_frame(LLMFullResponseEndFrame())
        self._current_assistant_response = None
        self._saw_transcript_delta_for_response = False
        self._audio_done_pushed_for_response = False

    async def _handle_bland_error(self, raw_event: dict[str, Any]) -> bool:
        """Handle a Bland error event.

        Returns:
            True to keep the receive loop running, False to exit the loop.
        """
        err = raw_event.get("error") or {}
        code = str(err.get("code") or "")
        message = str(err.get("message") or "")
        param = err.get("param")
        logger.error(
            f"[Bland Oatmeal] Server error: code={code!r}, param={param!r}, message={message!r}"
        )

        if code in _NON_FATAL_EVENT_ERRORS:
            return True

        if code in _RECONNECTABLE_SESSION_ERRORS:
            self._should_reconnect_after_close = True
            if code == "rate_limited":
                self._reconnect_backoff_secs = 5.0
            elif code in ("model_busy", "server_restarting", "model_unavailable", "state_lookup_failed"):
                self._reconnect_backoff_secs = 2.0
            else:
                self._reconnect_backoff_secs = 0.0
            return False

        if code in _FATAL_ACCOUNT_ERRORS:
            self._fatal_error = True
            self._should_reconnect_after_close = False
            await self.push_error(
                error_msg=f"Bland Oatmeal fatal error ({code}): {message}"
            )
            return False

        # Unknown error code: log and let close-code logic decide whether to reconnect.
        return True

    async def _receive_task_handler(self):
        """Receive and dispatch Bland Oatmeal server events from raw JSON."""
        try:
            async for message in self._websocket:
                try:
                    raw_event = json.loads(message)
                    event_type = raw_event.get("type")
                    logger.debug(f"[Bland Oatmeal] Received event: {event_type}")

                    if event_type == "session.created":
                        session = raw_event.get("session") or {}
                        logger.info(
                            "[Bland Oatmeal] Session created "
                            f"(id={session.get('id')}, expires_at={session.get('expires_at')})"
                        )
                        await self._update_settings()
                        continue

                    if event_type == "session.updated":
                        session = raw_event.get("session") or {}
                        audio = session.get("audio") or {}
                        voice = (audio.get("output") or {}).get("voice")
                        bland_cfg = session.get("bland") or {}
                        logger.info(
                            "[Bland Oatmeal] Session updated "
                            f"(model={session.get('model')}, voice={voice}, "
                            f"interruption={bland_cfg.get('interruption')})"
                        )
                        self._api_session_ready = True
                        self._session_ready_event.set()
                        continue

                    if event_type == "response.created":
                        response = raw_event.get("response") or {}
                        self._active_response_id = response.get("id")
                        self._saw_transcript_delta_for_response = False
                        self._audio_done_pushed_for_response = False
                        self._current_assistant_response = response
                        await self.push_frame(LLMFullResponseStartFrame())
                        continue

                    if event_type == "response.output_audio.delta":
                        await self._handle_bland_audio_delta(raw_event)
                        continue

                    if event_type == "response.output_audio.done":
                        await self._handle_bland_audio_done()
                        continue

                    if event_type == "response.output_audio_transcript.delta":
                        delta = raw_event.get("delta")
                        if delta:
                            self._saw_transcript_delta_for_response = True
                            await self._push_output_transcript_text_frames(delta)
                        continue

                    if event_type == "response.output_audio_transcript.done":
                        transcript = raw_event.get("transcript")
                        if transcript and not self._saw_transcript_delta_for_response:
                            await self._push_output_transcript_text_frames(transcript)
                        continue

                    if event_type == "response.done":
                        await self._handle_bland_response_done(raw_event)
                        continue

                    if event_type == "input_audio_buffer.speech_started":
                        logger.info(
                            "[Bland Oatmeal] Speech started "
                            f"(audio_start_ms={raw_event.get('audio_start_ms')}, "
                            f"item_id={raw_event.get('item_id')})"
                        )
                        continue

                    if event_type == "input_audio_buffer.speech_stopped":
                        logger.info(
                            "[Bland Oatmeal] Speech stopped "
                            f"(audio_end_ms={raw_event.get('audio_end_ms')})"
                        )
                        await self.start_ttfb_metrics()
                        await self.start_processing_metrics()
                        continue

                    if event_type in (
                        "input_audio_buffer.committed",
                        "input_audio_buffer.cleared",
                        "conversation.item.added",
                        "conversation.item.done",
                        "conversation.item.truncated",
                        "response.output_item.added",
                        "response.output_item.done",
                        "response.content_part.added",
                        "response.content_part.done",
                    ):
                        continue

                    if event_type == "error":
                        keep_open = await self._handle_bland_error(raw_event)
                        if not keep_open:
                            break
                        continue

                    logger.debug(f"[Bland Oatmeal] Ignoring unhandled event: {event_type}")
                except Exception as exc:  # noqa: BLE001
                    logger.warning(f"[Bland Oatmeal] Error processing event: {exc}")
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[Bland Oatmeal] WebSocket receive loop ended with exception: {exc}")

        await self._handle_ws_close()

    async def _reconnect_on_disconnect(self):
        """Reset Bland session flags and reconnect with optional backoff."""
        if self._consecutive_reconnect_failures >= self._max_reconnect_attempts:
            logger.error(
                f"[Bland Oatmeal] Exceeded max reconnect attempts ({self._max_reconnect_attempts}); stopping"
            )
            await self.push_error(
                error_msg=(
                    f"Bland Oatmeal failed to reconnect after "
                    f"{self._max_reconnect_attempts} consecutive attempts"
                )
            )
            return

        backoff = self._reconnect_backoff_secs
        self._reconnect_backoff_secs = 0.0
        self._should_reconnect_after_close = False
        self._bland_initial_session_configured = False
        self._session_ready_event.clear()
        self._active_response_id = None
        self._saw_transcript_delta_for_response = False
        self._audio_done_pushed_for_response = False
        self._current_audio_response = None
        self._current_assistant_response = None

        if backoff > 0:
            logger.info(f"[Bland Oatmeal] Waiting {backoff:.1f}s before reconnecting")
            await asyncio.sleep(backoff)

        await super()._reconnect_on_disconnect()
        if self._api_session_ready:
            self._consecutive_reconnect_failures = 0
        else:
            self._consecutive_reconnect_failures += 1

    async def _handle_ws_close(self):
        """Reconnect on session_expired (close 1000) and transient closes, stop on fatal ones."""
        if self._disconnecting or self._fatal_error:
            return

        close_code = self._websocket.close_code if self._websocket else None
        close_reason = (self._websocket.close_reason if self._websocket else "") or ""

        if self._should_reconnect_after_close:
            logger.warning(
                f"[Bland Oatmeal] Reconnecting after session error "
                f"(close_code={close_code}, reason={close_reason!r})"
            )
            await self._reconnect_on_disconnect()
            return

        if close_code == 1008 and close_reason.upper().startswith("RATE_LIMITED"):
            logger.warning(
                f"[Bland Oatmeal] Rate-limited close (1008: {close_reason}); reconnecting with backoff"
            )
            self._reconnect_backoff_secs = 5.0
            await self._reconnect_on_disconnect()
            return

        if close_code in (1011, 1013):
            logger.warning(
                f"[Bland Oatmeal] Transient server close ({close_code}: {close_reason}); reconnecting"
            )
            self._reconnect_backoff_secs = 2.0
            await self._reconnect_on_disconnect()
            return

        if close_code in (1003, 1008, 1009):
            logger.error(
                f"[Bland Oatmeal] Non-retryable close ({close_code}: {close_reason})"
            )
            await self.push_error(
                error_msg=f"Bland Oatmeal WebSocket closed ({close_code}): {close_reason}"
            )
            return

        if close_code is not None and close_code != 1000:
            logger.warning(
                f"[Bland Oatmeal] WebSocket closed unexpectedly "
                f"(code={close_code}, reason={close_reason!r}); reconnecting"
            )
            await self._reconnect_on_disconnect()
        elif close_code is not None:
            logger.info(f"[Bland Oatmeal] WebSocket closed normally (code={close_code})")


class BlandOatmealPipeline(RealtimePipeline):
    """Pipeline for Bland AI's Oatmeal 1 speech-to-speech WebSocket API.

    Configures ``BlandOatmealLLMService`` using:
    - Direct Bland connection (default): ``BLAND_API_KEY`` -> ``wss://api.bland.ai/v1/oatmeal``
    - Optional ``BLAND_OATMEAL_BASE_URL`` verbatim WebSocket endpoint override
      (uses ``BLAND_API_KEY``, falling back to ``INTELLIGENCE_GATEWAY_API_KEY``)
    - Optional ``intelligence-gateway`` routing when ``BLAND_API_KEY`` is unset
      and ``INTELLIGENCE_GATEWAY_URL`` + ``INTELLIGENCE_GATEWAY_API_KEY`` are set
      (builds ``wss://<host>/v1/realtime?model=bland-oatmeal-1``)
    - ``BLAND_OATMEAL_INTERRUPTION`` optional float in ``[0.0, 1.0]``
      (defaults to ``0.0`` for deterministic turn-taking)
    - Budget-aware 20,000-char instruction capping for initial prompts,
      ``--rehydrate`` golden history, and 10-minute session reconnects.
    """

    requires_service = False
    BLAND_MAX_INSTRUCTION_CHARS = BLAND_MAX_INSTRUCTION_CHARS
    BLAND_MAX_SINGLE_ENTRY_CHARS = 600

    def _build_rehydration_entries(self) -> list[dict[str, Any]]:
        """Convert golden rehydration turns into history entries for prompt fitting."""
        if not self._rehydration_turns:
            return []
        entries: list[dict[str, Any]] = []
        for turn in self._rehydration_turns:
            entry: dict[str, Any] = {
                "user": turn.get("input", ""),
                "assistant": turn.get("golden_text", ""),
            }
            required_calls = turn.get("required_function_call")
            tool_responses = turn.get("function_call_response")
            if required_calls:
                calls = required_calls if isinstance(required_calls, list) else [required_calls]
                entry["tool_calls"] = [
                    {"name": call["name"], "args": call.get("args", {})}
                    for call in calls
                ]
                responses = (
                    tool_responses
                    if isinstance(tool_responses, list)
                    else [tool_responses] if tool_responses is not None else []
                )
                if responses:
                    entry["tool_results"] = [
                        {"name": call["name"], "response": responses[idx]}
                        for idx, call in enumerate(calls)
                        if idx < len(responses)
                    ]
            entries.append(entry)
        return entries

    def _build_effective_instructions(self) -> str:
        """Build initial instructions capped to Bland's 20,000-character limit."""
        base_instruction = getattr(self.benchmark, "system_instruction", "") or ""
        if self._rehydration_turns:
            entries = self._build_rehydration_entries()
            fitted = fit_instructions_with_history(
                base_instruction,
                entries,
                max_chars=self.BLAND_MAX_INSTRUCTION_CHARS,
                max_single_entry_chars=self.BLAND_MAX_SINGLE_ENTRY_CHARS,
                header_title="CONVERSATION HISTORY (GOLDEN)",
            )
            logger.info(
                f"[Bland Oatmeal] Fitted rehydrated instructions with "
                f"{len(entries)} golden turns ({len(fitted)} chars)"
            )
            return fitted

        if len(base_instruction) > self.BLAND_MAX_INSTRUCTION_CHARS:
            logger.warning(
                f"[Bland Oatmeal] System instruction ({len(base_instruction)} chars) exceeds "
                f"Oatmeal's {self.BLAND_MAX_INSTRUCTION_CHARS}-char limit; truncating."
            )
            return base_instruction[: self.BLAND_MAX_INSTRUCTION_CHARS]

        return base_instruction

    def _create_llm(
        self, service_class: type | None, model: str
    ) -> FrameProcessor:
        """Create Bland Oatmeal 1 LLM service."""
        base_url, api_key, route_mode = resolve_bland_connection_config(model=model)
        interruption = _parse_interruption_setting(os.getenv("BLAND_OATMEAL_INTERRUPTION"))
        logger.info(
            f"Using Bland Oatmeal 1 API ({route_mode}) at {base_url} "
            f"(interruption={interruption})"
        )

        tools = getattr(self.benchmark, "tools_schema", None)
        tool_count = len(getattr(tools, "standard_tools", []) or [])
        if tool_count > 0:
            logger.warning(
                f"[Bland Oatmeal] Benchmark defines {tool_count} tools, but Bland Oatmeal 1 "
                "does not support tool calling (non-empty session.tools returns invalid_session). "
                "Omitting tools from session.update."
            )

        effective_instructions = self._build_effective_instructions()

        session_props = rt_events.SessionProperties(
            instructions=effective_instructions,
            output_modalities=["audio"],
        )

        return BlandOatmealLLMService(
            api_key=api_key,
            model=model,
            base_url=base_url,
            interruption=interruption,
            system_instruction=effective_instructions,
            session_properties=session_props,
            on_reconnecting=self._on_ws_reconnecting,
            on_reconnected=self._on_ws_reconnected,
        )

    def _setup_context(self) -> None:
        """Create LLMContext without tools or initial greeting trigger.

        Oatmeal waits for incoming user/agent audio to speak first and rejects
        ``response.create`` and ``conversation.item.create``.
        """
        effective_instructions = (
            self.llm._session_properties.instructions
            if self.llm is not None and hasattr(self.llm, "_session_properties")
            else self._build_effective_instructions()
        )
        messages: list[Any] = [{"role": "system", "content": effective_instructions or ""}]
        self.context = LLMContext(messages)
        from pipecat.processors.aggregators.llm_response_universal import (
            LLMContextAggregatorPair,
        )

        self.context_aggregator = LLMContextAggregatorPair(self.context)

    async def _initialize_recording_and_start_audio(self) -> None:
        """Wait for session.updated, initialize recording, and queue turn 0 audio.

        Unlike OpenAI/Grok/Gemini, Oatmeal waits for incoming audio to speak
        first and never sends an unprompted greeting, so we skip the 8-second
        greeting wait once the WebSocket session is configured.
        """
        if isinstance(self.llm, BlandOatmealLLMService):
            ready = await self.llm.wait_for_session_ready(timeout=15.0)
            if not ready:
                logger.warning(
                    "[Bland Oatmeal] Proceeding without session.updated confirmation"
                )

        if self.output_transport is not None and self.audio_buffer is not None:
            self.output_transport.reset_recording_baseline(
                recording_sample_rate=int(
                    self.audio_buffer._init_sample_rate or BLAND_SAMPLE_RATE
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
                f"Bland Oatmeal requires audio input for turn {self.turn_idx} "
                "(text-only fallback via response.create is unsupported by Oatmeal)."
            )

        audio_duration = self._get_audio_duration(audio_path)
        self._current_audio_end_time = time.monotonic() + audio_duration
        if self._first_user_end_time is None:
            self._first_user_end_time = self._current_audio_end_time
            logger.info(
                f"[USER_AUDIO_QUEUED] turn={self.turn_idx} "
                f"predicted_end={self._first_user_end_time:.3f} duration={audio_duration:.3f}"
            )
        logger.info(
            f"Queued paced audio for first turn: {audio_path} "
            f"(duration: {audio_duration:.1f}s)"
        )
        self.paced_input.enqueue_wav_file(audio_path)
        self._start_turn_watchdog(audio_duration)

    def _on_ws_reconnecting(self):
        """Pause audio and enrich session instructions within Bland's 20k-char cap."""
        logger.info(
            f"[Bland Oatmeal] Reconnecting: pausing audio, turn {self.turn_idx} will be retried"
        )
        self.needs_turn_retry = True
        self.paced_input.pause()
        self.assistant_shim.clear_buffer()
        if self.turn_gate:
            self.turn_gate.clear_pending()
        self.reconnection_grace_until = time.monotonic() + 10.0

        self._update_instructions_with_history()

    def _update_instructions_with_history(self):
        """Inject conversation history into Oatmeal session instructions within 20k chars."""
        if not self._conversation_history:
            return
        original = getattr(self.benchmark, "system_instruction", "") or ""
        enriched = fit_instructions_with_history(
            original,
            list(self._conversation_history),
            max_chars=self.BLAND_MAX_INSTRUCTION_CHARS,
            max_single_entry_chars=self.BLAND_MAX_SINGLE_ENTRY_CHARS,
            header_title="CONVERSATION HISTORY",
        )
        self.llm._session_properties.instructions = enriched
        logger.info(
            f"[Bland Oatmeal] Enriched reconnect instructions with history "
            f"({len(self._conversation_history)} recorded turns, {len(enriched)} chars total)"
        )
