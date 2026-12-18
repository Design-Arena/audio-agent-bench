"""Meta Muse Realtime Voice pipeline (``muse-realtime-voice-1.0``).

Endpoint & protocol reference:
    https://dev.meta.ai/docs/muse-realtime-voice

Muse Realtime Voice is a speech-to-speech model served over one WebSocket
(``wss://api.meta.ai/v1/voice/realtime``). The protocol differs from the
OpenAI Realtime family in ways that matter here:

- No auth header. The first text frame is a handshake carrying the model,
  the API key (``authorization.access_token``, no ``Bearer`` prefix) and the
  whole session config. There is no ``session.update``.
- Every later event, in both directions, is wrapped as
  ``{"event_id", "type", "message": {"type", ...fields}}``.
- Input audio is PCM16 mono 24 kHz and must arrive in real time, silence
  included, for the whole session.
- The voice model never calls tools itself. Tools run through *server-side
  delegation*: a Muse reasoning model (``session.delegation.responses``)
  gets the benchmark tools and instructions, asks this client to run each
  tool (``delegation.tool_call``), and the voice model then speaks the
  backend's answer as a second reply.

Usage:
    uv run audio-arena run appointment_bench --model muse-realtime-voice-1.0
    uv run audio-arena run appointment_bench --model muse-realtime-voice-1.0 --rehydrate --parallel 4
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import random
import time
import uuid
from collections.abc import Callable
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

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
    UserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallFromLLM, LLMService

from audio_arena.pipelines.bland_oatmeal import fit_instructions_with_history
from audio_arena.pipelines.gemini_live_interactions import (
    GeminiLiveInteractionsTurnGate,
    _safe_parse_tool_args,
    convert_tools_schema_to_interactions,
    prepare_gemini_input_pcm16,
)
from audio_arena.pipelines.realtime import RealtimePipeline

META_REALTIME_DEFAULT_URL = "wss://api.meta.ai/v1/voice/realtime"
META_REALTIME_VOICE_MODEL = "muse-realtime-voice-1.0"
# Backend reasoning model that runs the benchmark tools (server-side delegation).
META_REALTIME_DEFAULT_DELEGATION_MODEL = "muse-ember-1.1"
META_REALTIME_REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max")

META_SAMPLE_RATE = 24000
META_CHANNELS = 1
META_SAMPLE_WIDTH = 2  # 16-bit signed little-endian PCM
META_AUDIO_FORMAT = {"type": "audio/pcm", "rate": META_SAMPLE_RATE}
# The guide's quickstart sends 40 ms frames.
META_INPUT_CHUNK_MS = 40
META_INPUT_CHUNK_BYTES = META_SAMPLE_RATE * META_SAMPLE_WIDTH * META_INPUT_CHUNK_MS // 1000

TURN_DETECTION_MANUAL = "manual_endpointing"
TURN_DETECTION_NATIVE_VAD = "native_vad"
META_ENDPOINTING_DELAYS_MS = (200, 400, 600, 800, 1000)

# Documented limits, in tokens of the voice model's tokenizer.
META_MAX_INSTRUCTION_TOKENS = 16_384
META_MAX_PRESEEDED_HISTORY_TOKENS = 8_192
META_MAX_ITEM_TOKENS = 1_024
# Token counts are estimated client-side, so stay under each limit by a margin.
META_INSTRUCTION_TOKEN_BUDGET = int(META_MAX_INSTRUCTION_TOKENS * 0.9)
META_PRESEEDED_HISTORY_TOKEN_BUDGET = int(META_MAX_PRESEEDED_HISTORY_TOKENS * 0.9)
META_ITEM_TOKEN_BUDGET = 1_000

META_SESSION_PRICE_PER_MINUTE_USD = 0.02

# Close codes (https://dev.meta.ai/docs/muse-realtime-voice#handle-errors).
CLOSE_POLICY = 1008  # bad/late handshake, 60-minute limit, too much data at once
CLOSE_SERVER_ERROR = 1011
CLOSE_RATE_LIMIT = 1013

# Handshake errors that retrying cannot fix.
_FATAL_HANDSHAKE_ERROR_TYPES = frozenset(
    {
        "invalid_request_error",
        "authentication_error",
        "permission_error",
        "permission_denied",
        "not_found_error",
    }
)

_LOG = "[MetaRealtime]"


# ---------------------------------------------------------------------------
# Environment resolution
# ---------------------------------------------------------------------------


def resolve_meta_api_key() -> str:
    """Resolve the Meta Model API key: ``META_API_KEY``, else ``MODEL_API_KEY``.

    The handshake takes the bare key, so a pasted ``Bearer `` prefix is dropped.
    """
    api_key = (os.getenv("META_API_KEY") or os.getenv("MODEL_API_KEY") or "").strip()
    if api_key.lower().startswith("bearer "):
        api_key = api_key[len("bearer ") :].strip()
    if not api_key:
        raise OSError(
            "META_API_KEY (or MODEL_API_KEY) environment variable is required "
            "for Muse Realtime Voice models"
        )
    return api_key


def resolve_meta_realtime_url() -> str:
    """Resolve the WebSocket URL (``META_REALTIME_URL`` overrides the default)."""
    return os.getenv("META_REALTIME_URL", "").strip() or META_REALTIME_DEFAULT_URL


def resolve_meta_delegation_model() -> str:
    """Backend model that runs the tools (``META_REALTIME_DELEGATION_MODEL``)."""
    return (
        os.getenv("META_REALTIME_DELEGATION_MODEL", "").strip()
        or META_REALTIME_DEFAULT_DELEGATION_MODEL
    )


def resolve_meta_reasoning_effort() -> str | None:
    """Optional backend reasoning effort (``META_REALTIME_DELEGATION_REASONING_EFFORT``)."""
    raw = os.getenv("META_REALTIME_DELEGATION_REASONING_EFFORT", "").strip().lower()
    if not raw:
        return None
    if raw not in META_REALTIME_REASONING_EFFORTS:
        raise ValueError(
            "META_REALTIME_DELEGATION_REASONING_EFFORT must be one of "
            f"{', '.join(META_REALTIME_REASONING_EFFORTS)} (got {raw!r})"
        )
    return raw


def resolve_meta_voice() -> str | None:
    """Optional voice ID (``META_REALTIME_VOICE``); unset keeps the server default."""
    return os.getenv("META_REALTIME_VOICE", "").strip() or None


def resolve_meta_turn_detection(disable_vad: bool = False) -> tuple[str, int | None]:
    """Resolve ``(turn_detection, endpointing_delay_ms)``.

    Manual endpointing is the default: the benchmark knows exactly where each
    user turn ends and commits it. ``META_REALTIME_TURN_DETECTION=native_vad``
    hands turn-taking to the server, with an optional
    ``META_REALTIME_ENDPOINTING_DELAY_MS``. ``--disable-vad`` always means
    manual endpointing.
    """
    raw = os.getenv("META_REALTIME_TURN_DETECTION", "").strip().lower().replace("-", "_")
    aliases = {
        "": TURN_DETECTION_MANUAL,
        "manual": TURN_DETECTION_MANUAL,
        TURN_DETECTION_MANUAL: TURN_DETECTION_MANUAL,
        "vad": TURN_DETECTION_NATIVE_VAD,
        "server_vad": TURN_DETECTION_NATIVE_VAD,
        TURN_DETECTION_NATIVE_VAD: TURN_DETECTION_NATIVE_VAD,
    }
    if raw not in aliases:
        raise ValueError(
            "META_REALTIME_TURN_DETECTION must be 'manual_endpointing' or 'native_vad' "
            f"(got {raw!r})"
        )
    mode = aliases[raw]
    if disable_vad and mode != TURN_DETECTION_MANUAL:
        logger.info(
            f"{_LOG} --disable-vad overrides META_REALTIME_TURN_DETECTION={raw}; "
            "using manual endpointing"
        )
        mode = TURN_DETECTION_MANUAL

    delay_raw = os.getenv("META_REALTIME_ENDPOINTING_DELAY_MS", "").strip()
    if mode != TURN_DETECTION_NATIVE_VAD:
        if delay_raw:
            logger.info(
                f"{_LOG} META_REALTIME_ENDPOINTING_DELAY_MS is ignored with manual endpointing"
            )
        return mode, None
    if not delay_raw:
        return mode, None
    try:
        delay = int(delay_raw)
    except ValueError:
        delay = -1
    if delay not in META_ENDPOINTING_DELAYS_MS:
        raise ValueError(
            "META_REALTIME_ENDPOINTING_DELAY_MS must be one of "
            f"{', '.join(str(d) for d in META_ENDPOINTING_DELAYS_MS)} (got {delay_raw!r})"
        )
    return mode, delay


# ---------------------------------------------------------------------------
# Protocol helpers
# ---------------------------------------------------------------------------


def client_event(event_type: str, **fields: Any) -> dict[str, Any]:
    """Wrap a client event in the envelope every post-handshake event uses."""
    return {
        "event_id": f"evt_{uuid.uuid4().hex}",
        "type": event_type,
        "message": {"type": event_type, **fields},
    }


def estimate_tokens(text: str, *, chars_per_token: float = 4.0) -> int:
    """Estimate voice-model tokens for *text*.

    The guide gives about four characters per token for English. Non-ASCII
    characters are counted as one token each, which errs on the high side.
    """
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    return math.ceil((len(text) - non_ascii) / chars_per_token) + non_ascii


def _estimate_item_tokens(text: str) -> int:
    # Tool results are dense JSON (quotes, braces, digits), which tokenizes
    # worse than prose: budget three characters per token.
    return estimate_tokens(text, chars_per_token=3.0)


def build_tool_output_text(
    result: Any, *, max_tokens: int = META_ITEM_TOKEN_BUDGET
) -> tuple[str, bool]:
    """Serialize a tool result for ``delegation.item.create``.

    Returns ``(text, truncated)``. One item holds at most 1,024 tokens of text.
    A result over the budget is first re-serialized without whitespace; if it
    is still too large it is replaced by a valid JSON object that says so and
    carries as much of the original as fits, so the backend model never sees
    silently cut-off JSON.
    """
    if result is None or result == "":
        result = {"status": "success"}
    if isinstance(result, str):
        text = result
        compact = result
    else:
        text = json.dumps(result, ensure_ascii=False, default=str)
        compact = json.dumps(result, ensure_ascii=False, default=str, separators=(",", ":"))
    if _estimate_item_tokens(text) <= max_tokens:
        return text, False
    if _estimate_item_tokens(compact) <= max_tokens:
        return compact, False

    def wrap(prefix: str) -> str:
        return json.dumps(
            {
                "truncated": True,
                "note": (
                    "Tool output was too large for one item and was cut off. "
                    f"partial_output holds its first {len(prefix)} of {len(compact)} characters."
                ),
                "partial_output": prefix,
            },
            ensure_ascii=False,
        )

    keep = min(len(compact), max_tokens * 3)
    wrapped = wrap(compact[:keep])
    while keep > 0 and _estimate_item_tokens(wrapped) > max_tokens:
        keep = max(0, keep - max(16, keep // 10))
        wrapped = wrap(compact[:keep])
    return wrapped, True


def _clip_text_to_tokens(text: str, max_tokens: int) -> str:
    if estimate_tokens(text) <= max_tokens:
        return text
    clipped = text
    while clipped and estimate_tokens(clipped + " ... [truncated]") > max_tokens:
        clipped = clipped[: max(0, len(clipped) - max(16, len(clipped) // 10))]
    return clipped + " ... [truncated]"


def history_entry_to_preseeded_items(entry: dict[str, Any]) -> list[dict[str, str]]:
    """Turn one recorded conversation turn into ``preseeded_history`` items.

    The user and assistant text keep their roles; tool calls and their results
    go in a ``developer`` item between them so the backend model still knows
    which actions were already taken.
    """
    items: list[dict[str, str]] = []
    user_text = str(entry.get("user") or "").strip()
    if user_text:
        items.append({"role": "user", "text": user_text})

    tool_lines: list[str] = []
    results = entry.get("tool_results") or []
    for idx, call in enumerate(entry.get("tool_calls") or []):
        args = call.get("args")
        args_text = args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False)
        tool_lines.append(f"[Tool call: {call.get('name')}({args_text})]")
        if idx < len(results):
            tool_lines.append(
                "[Tool result: "
                f"{json.dumps(results[idx].get('response', {}), ensure_ascii=False)}]"
            )
    if tool_lines:
        items.append({"role": "developer", "text": "\n".join(tool_lines)})

    assistant_text = str(entry.get("assistant") or "").strip()
    if assistant_text:
        items.append({"role": "assistant", "text": assistant_text})

    for item in items:
        item["text"] = _clip_text_to_tokens(item["text"], META_ITEM_TOKEN_BUDGET)
    return items


def plan_session_history(
    base_instructions: str,
    entries: list[dict[str, Any]],
    *,
    preseeded_token_budget: int = META_PRESEEDED_HISTORY_TOKEN_BUDGET,
    instruction_token_budget: int = META_INSTRUCTION_TOKEN_BUDGET,
) -> tuple[str, list[dict[str, str]]]:
    """Decide where earlier turns go in a new session's handshake.

    Returns ``(instructions, preseeded_history)``.

    - History that fits ``session.preseeded_history`` (8,192 tokens) goes there
      and the instructions stay as they are.
    - Otherwise the newest turns fill ``preseeded_history`` and the older ones
      are appended to the instructions (the repo's usual convention), as far
      as the 16,384-token instruction limit allows. Turns that fit neither are
      dropped, oldest first, and that is logged.
    """
    if not entries:
        return base_instructions, []

    per_entry = [history_entry_to_preseeded_items(entry) for entry in entries]
    costs = [sum(estimate_tokens(item["text"]) for item in items) for items in per_entry]

    first_kept = len(entries)
    used = 0
    while first_kept > 0 and used + costs[first_kept - 1] <= preseeded_token_budget:
        first_kept -= 1
        used += costs[first_kept]

    preseeded = [item for items in per_entry[first_kept:] for item in items]
    if first_kept == 0:
        logger.info(
            f"{_LOG} History: {len(entries)} turns in preseeded_history "
            f"(~{used} of {META_MAX_PRESEEDED_HISTORY_TOKENS} tokens)"
        )
        return base_instructions, preseeded

    older = entries[:first_kept]
    instructions = base_instructions
    base_tokens = estimate_tokens(base_instructions)
    room_tokens = instruction_token_budget - base_tokens
    if room_tokens > 200:
        candidate = fit_instructions_with_history(
            base_instructions,
            older,
            max_chars=len(base_instructions) + room_tokens * 4,
            min_history_reserve=0,
        )
        if (
            candidate.startswith(base_instructions)
            and estimate_tokens(candidate) <= instruction_token_budget
        ):
            instructions = candidate
    appended = instructions != base_instructions
    logger.warning(
        f"{_LOG} History of {len(entries)} turns exceeds preseeded_history "
        f"(~{sum(costs)} tokens, limit {META_MAX_PRESEEDED_HISTORY_TOKENS}): "
        f"newest {len(entries) - first_kept} turns preseeded (~{used} tokens); "
        + (
            f"older {first_kept} turns appended to the instructions as far as they fit "
            f"(~{estimate_tokens(instructions)} of {META_MAX_INSTRUCTION_TOKENS} tokens)"
            if appended
            else f"older {first_kept} turns dropped (no room left in the instructions)"
        )
    )
    return instructions, preseeded


def _with_session_tag(url: str, session_tag: str) -> str:
    """Add ``?session_id=<tag>`` unless the URL already carries one."""
    parts = urlsplit(url)
    query = parse_qsl(parts.query, keep_blank_values=True)
    if any(key == "session_id" for key, _ in query):
        return url
    query.append(("session_id", session_tag))
    return urlunsplit(parts._replace(query=urlencode(query)))


def _usage_counts(usage: Any) -> tuple[int, int, int] | None:
    if not isinstance(usage, dict):
        return None
    prompt = int(usage.get("input_tokens") or 0)
    completion = int(usage.get("output_tokens") or 0)
    total = int(usage.get("total_tokens") or (prompt + completion))
    if total <= 0:
        return None
    return prompt, completion, total


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class MetaRealtimeLLMService(LLMService):
    """WebSocket client for Meta's Muse Realtime Voice API.

    Turn handling for the benchmark:

    - Output audio and transcript are forwarded as they arrive.
    - ``TTSStoppedFrame`` / ``LLMFullResponseEndFrame`` end the benchmark turn
      downstream, so they are held back while a delegation is open. A tool
      turn therefore ends at the ``response.done`` of the reply that follows
      the delegation's final ``delegation.response.done``, not at the
      ``response.done`` of an earlier "let me check" reply.
    - Bounded fallback timers end the turn if the server goes quiet.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = META_REALTIME_VOICE_MODEL,
        system_instruction: str = "",
        tools_payload: list[dict[str, Any]] | None = None,
        delegation_model: str = META_REALTIME_DEFAULT_DELEGATION_MODEL,
        delegation_instructions: str | None = None,
        reasoning_effort: str | None = None,
        base_url: str = META_REALTIME_DEFAULT_URL,
        voice: str | None = None,
        turn_detection: str = TURN_DETECTION_MANUAL,
        endpointing_delay_ms: int | None = None,
        preseeded_history: list[dict[str, str]] | None = None,
        on_reconnecting: Callable[[], None] | None = None,
        on_reconnected: Callable[[], None] | None = None,
        max_reconnect_attempts: int = 5,
        handshake_timeout_secs: float = 30.0,
        response_settle_secs: float = 1.0,
        response_stall_timeout_secs: float = 15.0,
        delegation_stall_timeout_secs: float = 60.0,
        post_delegation_reply_timeout_secs: float = 20.0,
        speech_grace_secs: float = 1.5,
        tool_result_timeout_secs: float = 15.0,
        reconnect_base_backoff_secs: float = 0.5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if turn_detection not in (TURN_DETECTION_MANUAL, TURN_DETECTION_NATIVE_VAD):
            raise ValueError(f"Unsupported turn_detection: {turn_detection!r}")
        if endpointing_delay_ms is not None and endpointing_delay_ms not in META_ENDPOINTING_DELAYS_MS:
            raise ValueError(
                f"endpointing_delay_ms must be one of {META_ENDPOINTING_DELAYS_MS} "
                f"(got {endpointing_delay_ms!r})"
            )
        key = (api_key or "").strip()
        if key.lower().startswith("bearer "):
            key = key[len("bearer ") :].strip()
        self._api_key = key
        self.set_model_name(model)
        self._voice_model = model
        self._system_instruction = system_instruction
        self._tools_payload = list(tools_payload or [])
        self._delegation_model = delegation_model
        self._delegation_instructions = delegation_instructions
        self._reasoning_effort = reasoning_effort
        self.base_url = base_url
        self._voice = voice
        self._turn_detection = turn_detection
        self._endpointing_delay_ms = endpointing_delay_ms
        self._preseeded_history = list(preseeded_history or [])
        self._on_reconnecting = on_reconnecting
        self._on_reconnected = on_reconnected
        self._max_reconnect_attempts = max_reconnect_attempts
        self._handshake_timeout_secs = handshake_timeout_secs
        self._response_settle_secs = response_settle_secs
        self._response_stall_timeout_secs = response_stall_timeout_secs
        self._delegation_stall_timeout_secs = delegation_stall_timeout_secs
        self._post_delegation_reply_timeout_secs = post_delegation_reply_timeout_secs
        self._speech_grace_secs = speech_grace_secs
        self._tool_result_timeout_secs = tool_result_timeout_secs
        self._reconnect_base_backoff_secs = reconnect_base_backoff_secs
        # Random per-run tag for Meta bug reports. It carries no user data.
        self.session_tag = str(uuid.uuid4())

        self._context: LLMContext | None = None
        self._websocket: Any = None
        self._receive_task: asyncio.Task | None = None
        self._keepalive_task: asyncio.Task | None = None
        self._flush_task: asyncio.Task | None = None
        self._commit_wait_task: asyncio.Task | None = None
        self._ws_send_lock = asyncio.Lock()

        # Connection state
        self._disconnecting = False
        self._fatal_error = False
        self._session_ready = False
        self._session_ready_event = asyncio.Event()
        self._reconnect_backoff_hint = 0.0
        self._consecutive_reconnect_failures = 0
        self._session_started_monotonic = 0.0
        self._session_seconds = 0.0
        self._sessions_opened = 0
        self._reported_voice: str | None = None
        self._reported_delegation_model: str | None = None

        # Input audio (24 kHz mono PCM16) and real-time pacing
        self._input_pcm_buf = bytearray()
        self._last_audio_send_monotonic = 0.0
        self._audio_sent_until = 0.0
        self._max_audio_lead_secs = 0.25
        self._silence_chunk = bytes(META_SAMPLE_RATE * META_SAMPLE_WIDTH // 10)  # 100 ms

        # Manual endpointing
        self._turn_user_audio_end_time = 0.0
        self._turn_open = False
        self._speech_since_commit = False
        self._commit_pending = False
        self._last_commit_event_id: str | None = None

        # Reply / delegation state for the current benchmark turn
        self._response_active = False
        self._tts_active = False
        self._text_in_aggregation = False
        self._need_text_separator = False
        self._response_delta_chars = 0
        self._server_response_active = False
        self._delegation_open = False
        self._step_tool_calls = 0
        self._awaiting_delegation_reply = False
        self._output_since_delegation_done = False
        self._turn_finished = False
        self._user_transcript_parts: list[str] = []
        self._pending_tool_futures: dict[str, asyncio.Future[Any]] = {}
        # event_id of each delegation.item.create we sent -> its call_id
        self._sent_tool_output_events: dict[str, str] = {}
        self._retried_tool_outputs: set[str] = set()

        # Usage
        self._turn_usage = [0, 0, 0]
        self.usage_totals: dict[str, dict[str, int]] = {
            "voice": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "responses": 0},
            "delegation": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "steps": 0},
        }

    # -- small public surface -------------------------------------------------

    def can_generate_metrics(self) -> bool:
        """Enable Pipecat TTFB, processing, and LLM usage metrics frames."""
        return True

    @property
    def delegation_model(self) -> str:
        return self._delegation_model

    @property
    def manual_endpointing(self) -> bool:
        return self._turn_detection == TURN_DETECTION_MANUAL

    @property
    def has_fatal_error(self) -> bool:
        return self._fatal_error

    def set_context(self, context: LLMContext) -> None:
        """Attach the benchmark LLMContext so tool execution always has context."""
        self._context = context

    def set_session_history(
        self, instructions: str, preseeded_history: list[dict[str, str]]
    ) -> None:
        """Set what the next handshake carries (used before a fresh session)."""
        self._system_instruction = instructions
        self._preseeded_history = list(preseeded_history or [])

    def get_run_settings(self) -> dict[str, Any]:
        """The settings this run used. They belong next to its results."""
        return {
            "provider": "meta",
            "model": self._voice_model,
            "delegation": {
                "type": "RESPONSES",
                "model": self._delegation_model,
                "model_reported_by_server": self._reported_delegation_model,
                "reasoning_effort": self._reasoning_effort,
            },
            "turn_detection": self._turn_detection,
            "endpointing_delay_ms": self._endpointing_delay_ms,
            "voice": self._voice,
            "voice_reported_by_server": self._reported_voice,
        }

    def get_session_usage(self) -> dict[str, Any]:
        """Session time (billed per minute) and token usage for this run."""
        session_seconds = self._session_seconds
        if self._session_started_monotonic > 0:
            session_seconds += time.monotonic() - self._session_started_monotonic
        return {
            "session_tag": self.session_tag,
            "sessions_opened": self._sessions_opened,
            "session_seconds": round(session_seconds, 1),
            "session_cost_usd_estimate": round(
                session_seconds / 60.0 * META_SESSION_PRICE_PER_MINUTE_USD, 4
            ),
            "tokens": self.usage_totals,
        }

    def begin_turn(self, user_audio_end_time: float = 0.0) -> None:
        """Reset per-turn tracking right before a user turn's audio is queued."""
        self._cancel_flush_task()
        self._cancel_commit_wait()
        self._turn_user_audio_end_time = user_audio_end_time
        self._turn_open = True
        self._commit_pending = False
        self._reset_reply_state()
        self._turn_finished = False
        self._turn_usage = [0, 0, 0]
        self._user_transcript_parts = []

    def _reset_reply_state(self) -> None:
        self._response_active = False
        self._tts_active = False
        self._text_in_aggregation = False
        self._need_text_separator = False
        self._response_delta_chars = 0
        self._server_response_active = False
        self._delegation_open = False
        self._step_tool_calls = 0
        self._awaiting_delegation_reply = False
        self._output_since_delegation_done = False

    def build_handshake_payload(self) -> dict[str, Any]:
        """Build the handshake: the first frame, and the only place config goes."""
        if self.manual_endpointing:
            vad_settings: dict[str, Any] = {"type": TURN_DETECTION_MANUAL}
        else:
            vad_settings = {"type": TURN_DETECTION_NATIVE_VAD}
            if self._endpointing_delay_ms is not None:
                vad_settings["endpointing_delay_ms"] = self._endpointing_delay_ms

        output: dict[str, Any] = {"format": dict(META_AUDIO_FORMAT)}
        if self._voice:
            output["voice"] = self._voice

        responses: dict[str, Any] = {"model": self._delegation_model}
        backend_instructions = (
            self._delegation_instructions
            if self._delegation_instructions is not None
            else self._system_instruction
        )
        if backend_instructions:
            responses["instructions"] = backend_instructions
        if self._reasoning_effort:
            responses["reasoning"] = {"effort": self._reasoning_effort}
        if self._tools_payload:
            responses["tools"] = self._tools_payload

        session: dict[str, Any] = {
            "instructions": self._system_instruction,
            "audio": {
                "input": {
                    "format": dict(META_AUDIO_FORMAT),
                    "turn_detection": {
                        "create_response": True,
                        "vad_settings": vad_settings,
                    },
                },
                "output": output,
            },
            "delegation": {"type": "RESPONSES", "responses": responses},
        }
        if self._preseeded_history:
            session["preseeded_history"] = self._preseeded_history

        return {
            "model": self._voice_model,
            "authorization": {"access_token": self._api_key},
            "session": session,
        }

    async def wait_for_session_ready(self, timeout: float = 30.0) -> bool:
        """Wait until ``session.created`` arrives.

        Returns False on a timeout, and at once when the session can never
        open (a refused handshake, or reconnect attempts used up).
        """
        if self._session_ready:
            return True
        if self._fatal_error:
            return False
        try:
            await asyncio.wait_for(self._session_ready_event.wait(), timeout=timeout)
            return self._session_ready
        except TimeoutError:
            logger.warning(f"{_LOG} Timed out after {timeout:.1f}s waiting for session.created")
            return False

    # -- lifecycle ------------------------------------------------------------

    async def start(self, frame: StartFrame):
        await super().start(frame)
        instruction_tokens = estimate_tokens(self._system_instruction)
        if instruction_tokens > META_MAX_INSTRUCTION_TOKENS:
            logger.warning(
                f"{_LOG} session.instructions is ~{instruction_tokens} tokens, over the "
                f"{META_MAX_INSTRUCTION_TOKENS}-token limit; the server may refuse the handshake"
            )
        if await self._open_session():
            return
        if not self._fatal_error and not self._disconnecting:
            await self._reconnect(initial=True)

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

    async def _open_session(self) -> bool:
        """Connect, send the handshake and wait for ``session.created``."""
        self._session_ready = False
        self._session_ready_event.clear()
        closed_event = asyncio.Event()
        url = _with_session_tag(self.base_url, self.session_tag)
        handshake = self.build_handshake_payload()
        logger.info(
            f"{_LOG} Opening session (model={self._voice_model}, "
            f"delegation_model={self._delegation_model}, "
            f"reasoning_effort={self._reasoning_effort or 'default'}, "
            f"turn_detection={self._turn_detection}, voice={self._voice or 'server default'}, "
            f"instructions={len(self._system_instruction)} chars, "
            f"tools={len(self._tools_payload)}, "
            f"preseeded_history={len(self._preseeded_history)} items, "
            f"session_id={self.session_tag})"
        )
        try:
            ws = await websockets.connect(
                url,
                open_timeout=self._handshake_timeout_secs,
                max_size=None,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(f"{_LOG} Error connecting: {exc}")
            return False

        self._websocket = ws
        try:
            # The handshake must be the first frame, within 30 s of connecting.
            await ws.send(json.dumps(handshake))
        except Exception as exc:  # noqa: BLE001
            logger.error(f"{_LOG} Error sending handshake: {exc}")
            await self._close_socket(ws)
            return False

        self._receive_task = self.create_task(self._receive_task_handler(ws, closed_event))

        ready_wait = asyncio.ensure_future(self._session_ready_event.wait())
        closed_wait = asyncio.ensure_future(closed_event.wait())
        try:
            await asyncio.wait(
                {ready_wait, closed_wait},
                timeout=self._handshake_timeout_secs,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            ready_wait.cancel()
            closed_wait.cancel()

        if self._session_ready:
            self._ensure_keepalive()
            return True

        if not closed_event.is_set():
            logger.error(
                f"{_LOG} No session.created within {self._handshake_timeout_secs:.0f}s of the handshake"
            )
        await self._close_socket(ws)
        return False

    async def _close_socket(self, ws: Any) -> None:
        if self._websocket is ws:
            self._websocket = None
        try:
            await ws.close()
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"{_LOG} Ignoring error closing websocket: {exc}")

    def _account_session_time(self) -> None:
        if self._session_started_monotonic > 0:
            self._session_seconds += time.monotonic() - self._session_started_monotonic
            self._session_started_monotonic = 0.0

    async def _disconnect(self) -> None:
        self._disconnecting = True
        self._cancel_flush_task()
        self._cancel_commit_wait()
        for fut in self._pending_tool_futures.values():
            if not fut.done():
                fut.cancel()
        self._pending_tool_futures.clear()

        current = asyncio.current_task()
        for attr in ("_keepalive_task", "_receive_task"):
            task = getattr(self, attr)
            setattr(self, attr, None)
            if task is None or task.done() or task is current:
                continue
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

        ws = self._websocket
        self._websocket = None
        if ws is not None:
            # Session time is billed until the socket closes.
            try:
                await ws.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"{_LOG} Ignoring error closing websocket: {exc}")
        self._account_session_time()
        self._session_ready = False

    # -- input ----------------------------------------------------------------

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            self._context = frame.context
        elif direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, InputAudioRawFrame):
                await self._handle_input_audio(frame)
            elif isinstance(frame, UserStoppedSpeakingFrame):
                await self._handle_user_stopped_speaking()

        await self.push_frame(frame, direction)

    async def _handle_input_audio(self, frame: InputAudioRawFrame) -> None:
        if not self._session_ready or self._disconnecting or self._websocket is None:
            return
        pcm = prepare_gemini_input_pcm16(
            frame.audio,
            sample_rate=frame.sample_rate,
            num_channels=frame.num_channels,
            target_rate=META_SAMPLE_RATE,
        )
        if not pcm:
            return
        self._input_pcm_buf.extend(pcm)
        while len(self._input_pcm_buf) >= META_INPUT_CHUNK_BYTES:
            chunk = bytes(self._input_pcm_buf[:META_INPUT_CHUNK_BYTES])
            del self._input_pcm_buf[:META_INPUT_CHUNK_BYTES]
            await self._send_audio(chunk)

    async def _flush_input_audio(self) -> None:
        if not self._input_pcm_buf:
            return
        chunk = bytes(self._input_pcm_buf)
        self._input_pcm_buf.clear()
        if self._session_ready and self._websocket is not None:
            await self._send_audio(chunk)

    async def _send_audio(self, pcm: bytes) -> None:
        """Send one PCM chunk, never running ahead of real time.

        The server closes a session (1008) that receives audio much faster
        than real time. The benchmark's input transport already paces audio;
        this guard keeps a backlog (for example after an event-loop stall)
        from going out as a burst.
        """
        duration = len(pcm) / (META_SAMPLE_RATE * META_SAMPLE_WIDTH)
        now = time.monotonic()
        start = max(now, self._audio_sent_until)
        lead = start - now
        if lead > self._max_audio_lead_secs:
            await asyncio.sleep(lead - self._max_audio_lead_secs)
        self._audio_sent_until = start + duration
        await self._ws_send(
            client_event(
                "input_audio_buffer.append",
                audio=base64.b64encode(pcm).decode("ascii"),
            )
        )
        self._last_audio_send_monotonic = time.monotonic()

    def _ensure_keepalive(self) -> None:
        if self._keepalive_task is None or self._keepalive_task.done():
            self._keepalive_task = self.create_task(self._keepalive_loop())

    async def _keepalive_loop(self) -> None:
        """Send silence whenever the pipeline stops feeding audio.

        A client that sends nothing for about two minutes is dropped without a
        close frame, and the guide asks for silence between turns. The input
        transport normally provides it; this covers the gaps (startup, pauses).
        """
        try:
            while not self._disconnecting:
                await asyncio.sleep(0.1)
                if not self._session_ready or self._websocket is None:
                    continue
                if time.monotonic() - self._last_audio_send_monotonic < 0.5:
                    continue
                try:
                    await self._send_audio(self._silence_chunk)
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"{_LOG} Keepalive send failed: {exc}")
        except asyncio.CancelledError:
            pass

    def _cancel_commit_wait(self) -> None:
        if self._commit_wait_task and not self._commit_wait_task.done():
            self._commit_wait_task.cancel()
        self._commit_wait_task = None

    async def _handle_user_stopped_speaking(self) -> None:
        """End the benchmark user turn with ``input_audio_buffer.commit``."""
        if not self.manual_endpointing or not self._turn_open:
            return
        now = time.monotonic()
        if self._turn_user_audio_end_time > 0 and now < self._turn_user_audio_end_time - 0.5:
            # A local-VAD stop at a mid-utterance pause, not the end of the
            # turn's audio: committing here would split the user's turn.
            logger.debug(f"{_LOG} Ignoring UserStoppedSpeakingFrame before the turn audio ended")
            return
        if not self._session_ready or self._websocket is None:
            return
        await self._flush_input_audio()
        if self._speech_since_commit:
            await self._send_commit()
            return
        # The server reports speech only once it has processed the audio, so
        # speech_started can trail the end of a short utterance. A commit with
        # no speech in the buffer can end the session (1011): wait for it.
        self._commit_pending = True
        self._cancel_commit_wait()
        self._commit_wait_task = asyncio.create_task(self._commit_wait_expired())

    async def _commit_wait_expired(self) -> None:
        try:
            await asyncio.sleep(self._speech_grace_secs)
        except asyncio.CancelledError:
            return
        if self._commit_pending:
            self._commit_pending = False
            logger.warning(
                f"{_LOG} Not committing: the server reported no speech for this turn "
                f"within {self._speech_grace_secs:.1f}s of its end (an empty commit can "
                "end the session). The turn watchdog will retry it."
            )

    async def _send_commit(self) -> None:
        self._commit_pending = False
        self._speech_since_commit = False
        self._turn_open = False
        self._cancel_commit_wait()
        event = client_event("input_audio_buffer.commit")
        self._last_commit_event_id = event["event_id"]
        logger.info(f"{_LOG} Sending input_audio_buffer.commit")
        await self.start_ttfb_metrics()
        await self.start_processing_metrics()
        await self._ws_send(event)

    # -- turn end -------------------------------------------------------------

    def _cancel_flush_task(self) -> None:
        task = self._flush_task
        self._flush_task = None
        if task and not task.done() and task is not asyncio.current_task():
            task.cancel()

    def _schedule_finish(self, delay_secs: float, *, reason: str, force: bool) -> None:
        self._cancel_flush_task()
        self._flush_task = asyncio.create_task(
            self._delayed_finish(delay_secs, reason=reason, force=force)
        )

    def _arm_stall_timer(self) -> None:
        """Bound how long the turn can wait for the server's next event."""
        if self._delegation_open:
            self._schedule_finish(
                self._delegation_stall_timeout_secs, reason="delegation_stalled", force=True
            )
        elif self._awaiting_delegation_reply:
            self._schedule_finish(
                self._post_delegation_reply_timeout_secs,
                reason="no_reply_after_delegation",
                force=True,
            )
        else:
            self._schedule_finish(
                self._response_stall_timeout_secs, reason="response_stalled", force=True
            )

    async def _delayed_finish(self, delay_secs: float, *, reason: str, force: bool) -> None:
        try:
            if delay_secs > 0:
                await asyncio.sleep(delay_secs)
            if not force:
                # With server VAD the model can answer a mid-utterance pause:
                # never end the turn while its user audio is still playing.
                remaining = self._turn_user_audio_end_time - time.monotonic()
                if self._turn_user_audio_end_time > 0 and remaining > 0:
                    await asyncio.sleep(remaining + self._response_settle_secs)
                if (
                    self._delegation_open
                    or self._awaiting_delegation_reply
                    or self._server_response_active
                ):
                    return
            else:
                logger.warning(f"{_LOG} Ending the turn on a fallback timer ({reason})")
            await self._finish_model_response(reason=reason)
        except asyncio.CancelledError:
            pass

    async def _finish_model_response(self, *, reason: str) -> None:
        self._delegation_open = False
        self._awaiting_delegation_reply = False
        self._output_since_delegation_done = False
        self._step_tool_calls = 0
        if not (self._response_active or self._tts_active):
            return
        logger.info(f"{_LOG} Finishing model response (reason={reason})")
        await self.stop_processing_metrics()
        if self._tts_active:
            self._tts_active = False
            await self.push_frame(TTSStoppedFrame())
        if self._response_active:
            self._response_active = False
            await self.push_frame(LLMFullResponseEndFrame())
        self._text_in_aggregation = False
        self._need_text_separator = False
        self._turn_finished = True

    async def _ensure_response_started(self, *, with_tts: bool) -> None:
        if self._turn_finished:
            self._turn_finished = False
            logger.warning(
                f"{_LOG} Model output arrived after the turn was already finished; "
                "forwarding it as a further segment"
            )
        if not self._response_active:
            self._response_active = True
            await self.push_frame(LLMFullResponseStartFrame())
        if with_tts and not self._tts_active:
            self._tts_active = True
            await self.stop_ttfb_metrics()
            await self.push_frame(TTSStartedFrame())

    def _mark_model_output(self) -> None:
        if self._awaiting_delegation_reply:
            self._output_since_delegation_done = True
        self._arm_stall_timer()

    # -- server events ----------------------------------------------------------

    async def _handle_output_audio_delta(self, message: dict[str, Any]) -> None:
        data_b64 = message.get("delta")
        if not data_b64:
            return
        audio_bytes = base64.b64decode(data_b64)
        if not audio_bytes:
            return
        await self._ensure_response_started(with_tts=True)
        self._mark_model_output()
        await self.push_frame(
            TTSAudioRawFrame(
                audio=audio_bytes,
                sample_rate=META_SAMPLE_RATE,
                num_channels=META_CHANNELS,
            )
        )

    async def _push_reply_text(self, text: str) -> None:
        if not text:
            return
        await self._ensure_response_started(with_tts=False)
        self._mark_model_output()
        if self._need_text_separator:
            # Two replies share one benchmark turn (a "let me check" reply,
            # then the answer): keep their transcripts from running together.
            self._need_text_separator = False
            text = " " + text
        self._text_in_aggregation = True
        self._response_delta_chars += len(text)
        llm_text_frame = LLMTextFrame(text)
        llm_text_frame.append_to_context = False
        await self.push_frame(llm_text_frame)
        tts_text_frame = TTSTextFrame(text, aggregated_by=AggregationType.SENTENCE)
        tts_text_frame.includes_inter_frame_spaces = True
        await self.push_frame(tts_text_frame)

    async def _handle_response_done(self, message: dict[str, Any]) -> None:
        self._server_response_active = False
        response = message.get("response") or {}
        status = str(response.get("status") or "").lower()
        counts = _usage_counts(response.get("usage"))
        if counts is not None:
            totals = self.usage_totals["voice"]
            totals["input_tokens"] += counts[0]
            totals["output_tokens"] += counts[1]
            totals["total_tokens"] += counts[2]
            totals["responses"] += 1
            # The recorder keeps the last usage it sees per turn, so report the
            # running total of the voice model's replies in this turn.
            for i in range(3):
                self._turn_usage[i] += counts[i]
            await self.start_llm_usage_metrics(
                LLMTokenUsage(
                    prompt_tokens=self._turn_usage[0],
                    completion_tokens=self._turn_usage[1],
                    total_tokens=self._turn_usage[2],
                )
            )
        if status and status != "completed":
            log = logger.error if status == "failed" else logger.warning
            log(
                f"{_LOG} response.done status={status} "
                f"details={response.get('status_details')!r}"
            )

        self._need_text_separator = self._text_in_aggregation
        self._response_delta_chars = 0

        if self._delegation_open:
            # A reply that ended while the backend is still working (for
            # example "let me check"): the turn is not over.
            self._arm_stall_timer()
            return
        if self._awaiting_delegation_reply:
            if not self._output_since_delegation_done:
                # The earlier reply's response.done, arriving after the
                # delegation finished. The answer has not been spoken yet.
                self._arm_stall_timer()
                return
            self._awaiting_delegation_reply = False
        self._schedule_finish(self._response_settle_secs, reason="response_done", force=False)

    async def _execute_tool(self, call_id: str, name: str, args: dict[str, Any]) -> Any:
        """Run one tool through Pipecat and return its result.

        ``run_function_calls`` schedules the handler in the background and
        returns at once, so wait on the ``FunctionCallResultFrame`` for this
        exact ``tool_call_id``.
        """
        if not (self.has_function(name) or (None in self._functions)):
            logger.warning(f"{_LOG} Tool '{name}' is not registered")
            return {"status": "error", "message": f"Tool '{name}' is not available."}

        result_future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        tracking_id = call_id or f"anon_{id(result_future)}"
        self._pending_tool_futures[tracking_id] = result_future
        try:
            await self.run_function_calls(
                [
                    FunctionCallFromLLM(
                        context=self._context,
                        tool_call_id=tracking_id,
                        function_name=name,
                        arguments=args,
                    )
                ]
            )
            try:
                return await asyncio.wait_for(result_future, timeout=self._tool_result_timeout_secs)
            except TimeoutError:
                logger.warning(
                    f"{_LOG} Timed out after {self._tool_result_timeout_secs:.1f}s waiting for "
                    f"the result of {name} (call_id={call_id})"
                )
                return {
                    "status": "error",
                    "error_code": "TOOL_TIMEOUT",
                    "message": f"Tool '{name}' timed out after "
                    f"{self._tool_result_timeout_secs:.1f}s.",
                }
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error(f"{_LOG} Failed executing tool {name}: {exc}")
            return {"status": "error", "message": str(exc)}
        finally:
            self._pending_tool_futures.pop(tracking_id, None)

    async def broadcast_frame(self, frame_cls: type[Frame], **kwargs):
        await super().broadcast_frame(frame_cls, **kwargs)
        if frame_cls is FunctionCallResultFrame:
            tracking_id = str(kwargs.get("tool_call_id") or "")
            fut = self._pending_tool_futures.get(tracking_id)
            if fut is not None and not fut.done():
                fut.set_result(kwargs.get("result"))

    async def _send_tool_output(self, call_id: str, result: Any, *, max_tokens: int) -> None:
        text, truncated = build_tool_output_text(result, max_tokens=max_tokens)
        if truncated:
            logger.warning(
                f"{_LOG} Tool output for call_id={call_id} exceeded the "
                f"{META_MAX_ITEM_TOKENS}-token item limit and was truncated "
                f"to {len(text)} chars"
            )
        event = client_event(
            "delegation.item.create",
            item={
                "type": "function_call_output",
                "call_id": call_id,
                "output": {"type": "text", "value": text},
            },
        )
        self._sent_tool_output_events[event["event_id"]] = call_id
        await self._ws_send(event)

    async def _handle_delegation_tool_call(self, message: dict[str, Any]) -> None:
        call_id = str(message.get("call_id") or "")
        name = str(message.get("name") or "")
        args = _safe_parse_tool_args(message.get("arguments"))
        self._cancel_flush_task()
        self._delegation_open = True
        self._awaiting_delegation_reply = False
        if self._turn_finished:
            logger.warning(
                f"{_LOG} delegation.tool_call arrived after the turn was finished "
                f"(name={name}); it may be recorded against the next turn"
            )
        if not name:
            logger.warning(f"{_LOG} delegation.tool_call without a name: {message}")
            result: Any = {"status": "error", "message": "Tool call had no name."}
        else:
            logger.info(
                f"{_LOG} Executing delegated tool call: name={name}, call_id={call_id}, "
                f"delegation_id={message.get('delegation_id')}, args={args}"
            )
            result = await self._execute_tool(call_id, name, args)
        if self._disconnecting or self._websocket is None:
            return
        # The receive loop handles one event at a time, so outputs go back in
        # the order the calls arrived, as the guide requires.
        await self._send_tool_output(call_id, result, max_tokens=META_ITEM_TOKEN_BUDGET)
        self._step_tool_calls += 1
        logger.info(f"{_LOG} Sent delegation.item.create for name={name}, call_id={call_id}")
        self._arm_stall_timer()

    async def _handle_delegation_response_done(self, message: dict[str, Any]) -> None:
        status = str(message.get("status") or "completed").lower()
        output_text = message.get("output_text")
        counts = _usage_counts(message.get("usage"))
        if counts is not None:
            totals = self.usage_totals["delegation"]
            totals["input_tokens"] += counts[0]
            totals["output_tokens"] += counts[1]
            totals["total_tokens"] += counts[2]
            totals["steps"] += 1

        step_calls = self._step_tool_calls
        self._step_tool_calls = 0

        if status == "superseded":
            # A newer delegation took over; its events follow.
            logger.info(f"{_LOG} Delegation superseded by a newer one")
            self._delegation_open = True
            self._arm_stall_timer()
            return

        if status == "completed" and not output_text and step_calls > 0:
            # A tool step: every call has its output, let the backend continue.
            logger.info(
                f"{_LOG} Delegation step done with {step_calls} tool call(s); "
                "sending delegation.response.create"
            )
            self._delegation_open = True
            await self._ws_send(client_event("delegation.response.create"))
            self._arm_stall_timer()
            return

        # The delegation is over: the voice model now speaks its outcome.
        if status != "completed":
            logger.error(
                f"{_LOG} Delegation ended with status={status} error={message.get('error')!r}"
            )
        elif not output_text:
            logger.warning(f"{_LOG} Delegation completed without output_text or tool calls")
        else:
            logger.info(f"{_LOG} Delegation answered ({len(output_text)} chars); awaiting the spoken reply")
        self._delegation_open = False
        self._awaiting_delegation_reply = True
        self._output_since_delegation_done = False
        self._arm_stall_timer()

    async def _handle_safety_violation(self, message: dict[str, Any]) -> None:
        violation = str(message.get("violation_type") or "unknown")
        logger.warning(f"{_LOG} safety_violation (violation_type={violation})")
        # A blocked prompt or reply may never produce a response.done: release
        # anything held for this turn instead of waiting for it.
        self._delegation_open = False
        self._awaiting_delegation_reply = False
        self._server_response_active = False
        self._schedule_finish(self._response_settle_secs, reason="safety_violation", force=True)

    async def _handle_error_event(self, message: dict[str, Any], *, session_ready: bool) -> None:
        err = message.get("error") or {}
        if not isinstance(err, dict):
            err = {"message": str(err)}
        err_type = str(err.get("type") or "").lower()
        code = str(err.get("code") or "").lower()
        text = str(err.get("message") or "")
        param = str(err.get("param") or "")
        source_event_id = str(err.get("event_id") or "")

        is_rate_limit = err_type == "rate_limit_error" or code == "rate_limit_exceeded"
        if is_rate_limit:
            # The server closes with 1013 next: wait before opening a new session.
            logger.warning(f"{_LOG} Rate limited: {text}")
            self._reconnect_backoff_hint = max(self._reconnect_backoff_hint, 5.0)
            return

        if not session_ready:
            if err_type in _FATAL_HANDSHAKE_ERROR_TYPES:
                await self._fail_handshake(err_type, text, param)
            else:
                logger.error(
                    f"{_LOG} Error before session.created: type={err_type!r} code={code!r} "
                    f"message={text!r}"
                )
            return

        if source_event_id and source_event_id in self._sent_tool_output_events:
            await self._retry_rejected_tool_output(source_event_id, text)
            return
        if source_event_id and source_event_id == self._last_commit_event_id:
            logger.error(f"{_LOG} input_audio_buffer.commit was rejected: {text}")
            return
        # A rejected event leaves the session open.
        logger.error(
            f"{_LOG} Server error (session stays open): type={err_type!r} code={code!r} "
            f"param={param!r} event_id={source_event_id!r} message={text!r}"
        )

    async def _fail_handshake(self, err_type: str, text: str, param: str) -> None:
        if self._fatal_error:
            return
        self._fatal_error = True
        if param == "authorization.access_token":
            hint = (
                " Check META_API_KEY (or MODEL_API_KEY): the key is missing, invalid, "
                "or has no access to Muse Realtime Voice."
            )
        elif "delegation" in param:
            hint = (
                f" Check that the key can use the delegation model "
                f"'{self._delegation_model}' (META_REALTIME_DELEGATION_MODEL)."
            )
        elif param:
            hint = f" The server named the field '{param}'."
        else:
            hint = ""
        msg = (
            f"Muse Realtime Voice refused the handshake ({err_type or 'error'}): "
            f"{text.rstrip('. ')}.{hint}"
        )
        logger.error(f"{_LOG} {msg}")
        self._session_ready_event.set()  # wake anyone waiting for the session
        await self.push_error(error_msg=msg, fatal=True)

    async def _retry_rejected_tool_output(self, source_event_id: str, text: str) -> None:
        call_id = self._sent_tool_output_events.pop(source_event_id)
        if call_id in self._retried_tool_outputs:
            logger.error(
                f"{_LOG} Tool output for call_id={call_id} was rejected again: {text}"
            )
            return
        self._retried_tool_outputs.add(call_id)
        logger.error(
            f"{_LOG} Tool output for call_id={call_id} was rejected ({text}); "
            "sending a short error result so the delegation can continue"
        )
        await self._send_tool_output(
            call_id,
            {
                "status": "error",
                "message": "The tool ran, but its output could not be delivered "
                "because it was too large.",
            },
            max_tokens=META_ITEM_TOKEN_BUDGET,
        )
        if self._step_tool_calls == 0:
            # The step's delegation.response.create already went out without
            # this output; ask the backend to continue again.
            await self._ws_send(client_event("delegation.response.create"))

    async def _handle_session_created(self, message: dict[str, Any]) -> None:
        session = message.get("session") or {}
        audio_out = ((session.get("audio") or {}).get("output") or {}) if isinstance(session, dict) else {}
        self._reported_voice = audio_out.get("voice") or self._reported_voice
        responses = (
            ((session.get("delegation") or {}).get("responses") or {})
            if isinstance(session, dict)
            else {}
        )
        self._reported_delegation_model = responses.get("model") or self._reported_delegation_model
        self._sessions_opened += 1
        self._session_started_monotonic = time.monotonic()
        self._audio_sent_until = 0.0
        self._input_pcm_buf.clear()
        self._speech_since_commit = False
        logger.info(
            f"{_LOG} Session created (voice={self._reported_voice or 'unreported'}, "
            f"delegation_model={self._reported_delegation_model or self._delegation_model})"
        )
        if self._voice and self._reported_voice and self._reported_voice != self._voice:
            # An unknown voice ID falls back to the default without an error.
            logger.warning(
                f"{_LOG} Requested voice '{self._voice}' but the session uses "
                f"'{self._reported_voice}'"
            )
        self._session_ready = True
        self._session_ready_event.set()

    async def _dispatch_event(
        self, event_type: str, message: dict[str, Any], *, session_ready: bool
    ) -> None:
        if event_type == "response.output_audio.delta":
            await self._handle_output_audio_delta(message)
        elif event_type == "response.output_audio_transcript.delta":
            await self._push_reply_text(str(message.get("delta") or ""))
        elif event_type == "response.output_audio_transcript.done":
            # The full transcript; only needed if no deltas came for this reply.
            if self._response_delta_chars == 0:
                await self._push_reply_text(str(message.get("transcript") or ""))
        elif event_type == "response.created":
            self._server_response_active = True
            self._response_delta_chars = 0
            self._arm_stall_timer()
        elif event_type == "response.done":
            await self._handle_response_done(message)
        elif event_type == "input_audio_buffer.speech_started":
            self._speech_since_commit = True
            if self._commit_pending:
                await self._send_commit()
        elif event_type == "input_audio_buffer.speech_stopped":
            if not self.manual_endpointing:
                await self.start_ttfb_metrics()
                await self.start_processing_metrics()
        elif event_type == "conversation.item.input_audio_transcription.delta":
            self._user_transcript_parts.append(str(message.get("delta") or ""))
        elif event_type == "conversation.item.input_audio_transcription.completed":
            transcript = message.get("transcript") or "".join(self._user_transcript_parts)
            self._user_transcript_parts = []
            logger.info(f"{_LOG} User transcript: {transcript}")
        elif event_type == "conversation.delegation.created":
            # Informational with server-side delegation: the backend has the request.
            logger.info(f"{_LOG} Delegation started (id={message.get('delegation_id')})")
            self._delegation_open = True
            self._awaiting_delegation_reply = False
            self._arm_stall_timer()
        elif event_type == "delegation.tool_call":
            await self._handle_delegation_tool_call(message)
        elif event_type == "delegation.response.done":
            await self._handle_delegation_response_done(message)
        elif event_type == "delegation.item.created":
            logger.debug(f"{_LOG} Tool output acknowledged")
        elif event_type == "safety_violation":
            await self._handle_safety_violation(message)
        elif event_type == "error":
            await self._handle_error_event(message, session_ready=session_ready)
        else:
            # The guide asks clients to ignore event types they don't know.
            logger.debug(f"{_LOG} Ignoring event: {event_type}")

    async def _receive_task_handler(self, ws: Any, closed_event: asyncio.Event) -> None:
        session_ready = False
        try:
            async for raw in ws:
                try:
                    event = json.loads(raw)
                    message = event.get("message") or {}
                    if not isinstance(message, dict):
                        message = {}
                    event_type = str(event.get("type") or message.get("type") or "")
                    if event_type == "session.created":
                        await self._handle_session_created(message)
                        session_ready = True
                        continue
                    await self._dispatch_event(event_type, message, session_ready=session_ready)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.warning(f"{_LOG} Error processing event: {exc}")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            if not self._disconnecting:
                logger.warning(f"{_LOG} WebSocket receive loop ended: {exc}")

        closed_event.set()
        if self._disconnecting or self._websocket is not ws:
            return
        await self._handle_ws_close(ws, session_ready=session_ready)

    # -- close / reconnect ------------------------------------------------------

    async def _handle_ws_close(self, ws: Any, *, session_ready: bool) -> None:
        close_code = getattr(ws, "close_code", None)
        close_reason = getattr(ws, "close_reason", "") or ""
        self._account_session_time()
        self._session_ready = False

        if not session_ready:
            # The session never opened. _open_session() reports the failure to
            # its caller, which retries; only a refusal is settled here.
            if close_code == CLOSE_POLICY and not self._fatal_error:
                await self._fail_handshake(
                    "close 1008",
                    close_reason or "the handshake was invalid or late",
                    "",
                )
            return

        if self._fatal_error:
            return

        if close_code == CLOSE_POLICY:
            # After a good handshake, 1008 means the 60-minute limit or too
            # much audio at once. Neither can be resumed: open a new session.
            logger.warning(
                f"{_LOG} Session closed with 1008 ({close_reason!r}): session limit or "
                "audio sent too fast; opening a new session with the conversation so far"
            )
            backoff = self._reconnect_base_backoff_secs
        elif close_code == CLOSE_RATE_LIMIT:
            logger.warning(f"{_LOG} Session closed with 1013 (rate limit); waiting to reconnect")
            backoff = max(5.0, self._reconnect_backoff_hint)
        elif close_code == CLOSE_SERVER_ERROR:
            logger.warning(f"{_LOG} Session closed with 1011 (server error: {close_reason!r})")
            backoff = self._reconnect_base_backoff_secs * 2
        else:
            # Includes a drop without a close frame (idle or network).
            logger.warning(
                f"{_LOG} Session ended unexpectedly (code={close_code}, reason={close_reason!r})"
            )
            backoff = self._reconnect_base_backoff_secs
        backoff = max(backoff, self._reconnect_backoff_hint)
        self._reconnect_backoff_hint = 0.0
        await self._reconnect(backoff=backoff)

    async def _reconnect(self, *, backoff: float = 0.0, initial: bool = False) -> None:
        """Open a fresh session. Sessions cannot be resumed, so the pipeline
        hands over the conversation so far in ``on_reconnecting``."""
        self._cancel_flush_task()
        self._cancel_commit_wait()
        self._commit_pending = False
        self._turn_open = False
        self._reset_reply_state()
        self._sent_tool_output_events.clear()

        if not initial and self._on_reconnecting:
            try:
                self._on_reconnecting()
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"{_LOG} Error in on_reconnecting: {exc}")

        if initial:
            self._consecutive_reconnect_failures = 1
            backoff = max(backoff, self._reconnect_base_backoff_secs)

        while (
            not self._disconnecting
            and not self._fatal_error
            and self._consecutive_reconnect_failures < self._max_reconnect_attempts
        ):
            old_ws = self._websocket
            if old_ws is not None:
                await self._close_socket(old_ws)
            if backoff > 0:
                # Exponential backoff with jitter, as the guide recommends.
                delay = backoff * (1.0 + random.uniform(0.0, 0.25))
                logger.info(f"{_LOG} Waiting {delay:.1f}s before opening a new session")
                await asyncio.sleep(delay)
                if self._disconnecting:
                    return

            if await self._open_session():
                self._consecutive_reconnect_failures = 0
                if not initial and self._on_reconnected:
                    try:
                        self._on_reconnected()
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(f"{_LOG} Error in on_reconnected: {exc}")
                return

            self._consecutive_reconnect_failures += 1
            logger.warning(
                f"{_LOG} Session open attempt failed "
                f"({self._consecutive_reconnect_failures}/{self._max_reconnect_attempts})"
            )
            backoff = min(
                max(backoff, self._reconnect_base_backoff_secs, self._reconnect_backoff_hint) * 2,
                30.0,
            )
            self._reconnect_backoff_hint = 0.0

        if not self._disconnecting and not self._fatal_error:
            self._fatal_error = True
            msg = (
                "Muse Realtime Voice could not open a session after "
                f"{self._max_reconnect_attempts} attempts"
            )
            logger.error(f"{_LOG} {msg}")
            self._session_ready_event.set()  # wake anyone waiting for the session
            await self.push_error(error_msg=msg, fatal=True)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class MetaRealtimePipeline(RealtimePipeline):
    """Pipeline for Meta Muse Realtime Voice (``muse-realtime-voice-1.0``).

    Requires ``META_API_KEY`` (or ``MODEL_API_KEY``). Optional environment
    variables:
    - ``META_REALTIME_DELEGATION_MODEL``: backend model that runs the tools
      (default ``muse-ember-1.1``). The key must have access to it.
    - ``META_REALTIME_DELEGATION_REASONING_EFFORT``: ``low``/``medium``/
      ``high``/``xhigh``/``max`` (default: the backend model's default)
    - ``META_REALTIME_TURN_DETECTION``: ``manual_endpointing`` (default) or
      ``native_vad``; ``--disable-vad`` forces manual endpointing
    - ``META_REALTIME_ENDPOINTING_DELAY_MS``: 200/400/600/800/1000, with
      ``native_vad`` only
    - ``META_REALTIME_VOICE``: voice ID (default: the server default, ``jade``)
    - ``META_REALTIME_URL``: WebSocket URL override
    """

    requires_service = False

    def _plan_history(self) -> tuple[str, list[dict[str, str]]]:
        base_instruction = getattr(self.benchmark, "system_instruction", "") or ""
        return plan_session_history(base_instruction, self._conversation_history)

    def _create_llm(self, service_class: type | None, model: str) -> FrameProcessor:
        api_key = resolve_meta_api_key()
        base_url = resolve_meta_realtime_url()
        delegation_model = resolve_meta_delegation_model()
        reasoning_effort = resolve_meta_reasoning_effort()
        voice = resolve_meta_voice()
        turn_detection, endpointing_delay_ms = resolve_meta_turn_detection(self._disable_vad)
        tools_payload = convert_tools_schema_to_interactions(
            getattr(self.benchmark, "tools_schema", None)
        )

        # In --rehydrate mode the golden turns are the conversation so far:
        # hand them over the same way a reconnect hands over real history.
        self._seed_rehydration_history_for_reconnects()
        instructions, preseeded_history = self._plan_history()

        logger.info(
            f"Using Meta Muse Realtime Voice at {base_url} (model={model}, "
            f"delegation backend model={delegation_model}, "
            f"reasoning_effort={reasoning_effort or 'default'}, "
            f"turn_detection={turn_detection}, "
            f"endpointing_delay_ms={endpointing_delay_ms or 'default'}, "
            f"voice={voice or 'server default'}, tools={len(tools_payload)})"
        )

        return MetaRealtimeLLMService(
            api_key=api_key,
            model=model,
            system_instruction=instructions,
            tools_payload=tools_payload,
            delegation_model=delegation_model,
            reasoning_effort=reasoning_effort,
            base_url=base_url,
            voice=voice,
            turn_detection=turn_detection,
            endpointing_delay_ms=endpointing_delay_ms,
            preseeded_history=preseeded_history,
            on_reconnecting=self._on_ws_reconnecting,
            on_reconnected=self._on_ws_reconnected,
        )

    def _setup_context(self) -> None:
        # The session config travels in the handshake; this context only
        # gives Pipecat's tool execution something to attach results to.
        instructions = (
            self.llm._system_instruction
            if isinstance(self.llm, MetaRealtimeLLMService)
            else getattr(self.benchmark, "system_instruction", "") or ""
        )
        tools = getattr(self.benchmark, "tools_schema", None)
        messages: list[Any] = [{"role": "system", "content": instructions}]
        if tools is not None:
            self.context = LLMContext(messages, tools=tools)
        else:
            self.context = LLMContext(messages)
        self.context_aggregator = LLMContextAggregatorPair(self.context)

    def _setup_llm(self) -> None:
        super()._setup_llm()
        if isinstance(self.llm, MetaRealtimeLLMService) and self.context is not None:
            self.llm.set_context(self.context)

    def _build_task(self) -> None:
        super()._build_task()
        # The end-of-turn flush can arrive after BotStoppedSpeakingFrame (a
        # held delegation turn, or a fallback timer). The stock TurnGate would
        # then wait forever for another BotStoppedSpeakingFrame; this variant
        # only overrides set_pending_transcript() to handle that case, so the
        # already-wired gate can take its behaviour without a pipeline rebuild.
        if self.turn_gate is not None:
            self.turn_gate.__class__ = GeminiLiveInteractionsTurnGate

        if (
            self.paced_input is not None
            and isinstance(self.llm, MetaRealtimeLLMService)
            and self.llm.manual_endpointing
        ):
            # Manual endpointing: the input transport marks the end of each
            # turn's audio, and the service commits the buffer on that mark.
            self.paced_input._emit_user_stopped_speaking = True
            logger.info(f"{_LOG} Enabled emit_user_stopped_speaking for manual endpointing")

    def _reset_openai_manual_turn_state(self) -> None:
        # RealtimePipeline calls this hook right before it queues a turn's
        # audio (first turn, next turn and retries).
        if not isinstance(self.llm, MetaRealtimeLLMService):
            return
        audio_path = self.current_turn_audio_path or self._get_audio_path_for_turn(self.turn_idx)
        duration = self._get_audio_duration(audio_path) if audio_path else 0.0
        self.llm.begin_turn(time.monotonic() + duration)

    async def _initialize_recording_and_start_audio(self) -> None:
        if isinstance(self.llm, MetaRealtimeLLMService):
            ready = await self.llm.wait_for_session_ready(timeout=45.0)
            if self.llm.has_fatal_error:
                return
            if not ready:
                logger.warning(f"{_LOG} Proceeding without session.created confirmation")
        # The model speaks only in reply to a user turn: there is no greeting
        # to wait for.
        self._greeting_started.set()
        self._greeting_done.set()
        await super()._initialize_recording_and_start_audio()

    def _update_instructions_with_history(self):
        """Hand the conversation so far to the next session.

        A session cannot be resumed, so a reconnect opens a new one with the
        recorded turns in ``session.preseeded_history``.
        """
        if not self._conversation_history or not isinstance(self.llm, MetaRealtimeLLMService):
            return
        instructions, preseeded_history = self._plan_history()
        self.llm.set_session_history(instructions, preseeded_history)
        logger.info(
            f"{_LOG} Reconnect will carry {len(self._conversation_history)} recorded turns "
            f"({len(preseeded_history)} preseeded items, {len(instructions)} instruction chars)"
        )

    async def _cleanup_after_run(self) -> None:
        await super()._cleanup_after_run()
        self._write_run_metadata()

    def _write_run_metadata(self) -> None:
        """Record the voice model's settings, above all the delegation backend
        model, in the run's ``runtime.json``."""
        if not isinstance(self.llm, MetaRealtimeLLMService):
            return
        run_dir = getattr(self.recorder, "run_dir", None)
        if run_dir is None:
            return
        try:
            runtime_path = run_dir / "runtime.json"
            runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
            runtime["model_settings"] = self.llm.get_run_settings()
            runtime["session_usage"] = self.llm.get_session_usage()
            runtime_path.write_text(json.dumps(runtime, indent=2), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"{_LOG} Could not write run metadata: {exc}")
