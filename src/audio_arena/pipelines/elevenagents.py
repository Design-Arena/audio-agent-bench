"""ElevenLabs ElevenAgents pipeline.

ElevenAgents (ElevenLabs' conversational agent platform) is a *cascaded*
voice-agent stack: ElevenLabs STT (Scribe) -> a configurable LLM -> ElevenLabs
TTS, exposed through a single agent WebSocket. It is not a native
speech-to-speech model like ``gpt-realtime``, so results should be reported as
a separate cascaded configuration, labelled with the backing LLM.

Protocol summary (``wss://api.elevenlabs.io/v1/convai/conversation``):

- client -> server: ``conversation_initiation_client_data``,
  ``{"user_audio_chunk": <base64 pcm>}``, ``pong``, ``client_tool_result``,
  ``user_message``
- server -> client: ``conversation_initiation_metadata``, ``audio``,
  ``user_transcript``, ``agent_response``, ``agent_response_complete``,
  ``client_tool_call``, ``ping``, ``interruption``

Model naming:
    ``--model elevenagents``               -> default backing LLM
    ``--model elevenagents-<llm>``         -> ElevenLabs LLM id, e.g.
                                              ``elevenagents-gpt-4.1``,
                                              ``elevenagents-claude-sonnet-4-5``

Agents are created once per (benchmark, LLM) by
``scripts/elevenagents_setup.py`` and looked up from a local registry file (or
``ELEVENLABS_AGENT_ID``). Tools are ElevenLabs *client tools*; their results
come from the benchmark's scripted responses exactly like every other pipeline.

Usage:
    uv run python scripts/elevenagents_setup.py appointment_bench --llm gpt-4.1
    uv run audio-arena run appointment_bench --model elevenagents-gpt-4.1
"""

import asyncio
import base64
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

import aiohttp
from loguru import logger

from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    AggregationType,
    CancelFrame,
    EndFrame,
    Frame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    StartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallFromLLM, LLMService
from pipecat.utils.time import time_now_iso8601

try:
    from websockets.asyncio import client as websocket_client
except ModuleNotFoundError as e:  # pragma: no cover - websockets ships with pipecat
    raise ImportError("ElevenAgents pipeline requires the `websockets` package.") from e

from audio_arena.pipelines.realtime import RealtimePipeline

# ---------------------------------------------------------------------------
# Model naming / agent registry helpers
# ---------------------------------------------------------------------------

MODEL_PREFIX = "elevenagents"
DEFAULT_LLM = "gpt-4.1"
DEFAULT_API_BASE = "https://api.elevenlabs.io"
REGISTRY_ENV = "ELEVENAGENTS_REGISTRY"
DEFAULT_REGISTRY_FILENAME = "elevenagents_agents.json"
GREETING_TRIGGER_TEXT = "Greet the user briefly."


def parse_elevenagents_model(model: str) -> str:
    """Return the ElevenLabs LLM id encoded in an ``elevenagents[-<llm>]`` model name."""
    m = model.strip()
    lowered = m.lower()
    if lowered == MODEL_PREFIX:
        return DEFAULT_LLM
    if lowered.startswith(f"{MODEL_PREFIX}-"):
        return m[len(MODEL_PREFIX) + 1 :] or DEFAULT_LLM
    if lowered.startswith(f"{MODEL_PREFIX}:"):
        return m[len(MODEL_PREFIX) + 1 :] or DEFAULT_LLM
    raise ValueError(
        f"Model '{model}' is not an ElevenAgents model (expected '{MODEL_PREFIX}' or "
        f"'{MODEL_PREFIX}-<llm>')."
    )


def registry_path() -> Path:
    """Path of the local (gitignored) agent registry written by the setup script."""
    override = os.getenv(REGISTRY_ENV)
    return Path(override) if override else Path.cwd() / DEFAULT_REGISTRY_FILENAME


def load_registry(path: Optional[Path] = None) -> dict[str, Any]:
    path = path or registry_path()
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_agent_id(
    benchmark_name: str,
    llm: str,
    *,
    registry: Optional[dict[str, Any]] = None,
) -> str:
    """Find the ElevenLabs agent id for (benchmark, llm)."""
    explicit = os.getenv("ELEVENLABS_AGENT_ID")
    if explicit:
        return explicit
    registry = load_registry() if registry is None else registry
    entry = registry.get(benchmark_name, {}).get(llm)
    agent_id = entry.get("agent_id") if isinstance(entry, dict) else entry
    if not agent_id:
        raise EnvironmentError(
            f"No ElevenAgents agent registered for benchmark '{benchmark_name}' and LLM '{llm}'. "
            f"Run: uv run python scripts/elevenagents_setup.py {benchmark_name} --llm {llm} "
            f"(or set ELEVENLABS_AGENT_ID)."
        )
    return agent_id


def parse_pcm_sample_rate(audio_format: Optional[str], default: int = 16000) -> int:
    """``"pcm_16000"`` -> ``16000``. Non-PCM formats are not supported by this client."""
    if not audio_format:
        return default
    kind, _, rate = audio_format.partition("_")
    if kind != "pcm" or not rate.isdigit():
        raise ValueError(
            f"Unsupported ElevenLabs audio format '{audio_format}'. "
            "Configure the agent with a pcm_* format (see scripts/elevenagents_setup.py)."
        )
    return int(rate)


# ---------------------------------------------------------------------------
# LLM service (WebSocket bridge)
# ---------------------------------------------------------------------------


class ElevenAgentsLLMService(LLMService):
    """Pipecat service bridging one ElevenAgents WebSocket conversation.

    Frame contract (mirrors the Ultravox service so the shared pipeline's
    ``TurnGate`` / transcript / recording processors work unchanged):

    - input: ``InputAudioRawFrame`` -> ``user_audio_chunk``
    - output: ``LLMFullResponseStartFrame`` + ``TTSStartedFrame`` +
      ``TTSAudioRawFrame``/``TTSTextFrame`` ... ``TTSStoppedFrame`` +
      ``LLMFullResponseEndFrame``
    - tools: ``client_tool_call`` -> ``run_function_calls``; results are sent
      back as ``client_tool_result`` when the function-call result is broadcast.
    """

    #: Seconds of audio silence after ``agent_response_complete`` before the response is closed.
    COMPLETE_DRAIN_SECS = 1.0
    #: Fallback: seconds of silence before closing a response when no complete event arrives.
    IDLE_FALLBACK_SECS = 3.0
    #: Seconds to wait for ``conversation_initiation_metadata`` after connecting.
    READY_TIMEOUT_SECS = 20.0

    def __init__(
        self,
        *,
        api_key: str,
        agent_id: str,
        prompt_override: Optional[str] = None,
        greet_on_start: bool = True,
        api_base: str = DEFAULT_API_BASE,
        complete_drain_secs: Optional[float] = None,
        idle_fallback_secs: Optional[float] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._api_key = api_key
        self._agent_id = agent_id
        self._prompt_override = prompt_override
        self._greet_on_start = greet_on_start
        self._api_base = api_base.rstrip("/")
        if complete_drain_secs is not None:
            self.COMPLETE_DRAIN_SECS = complete_drain_secs
        if idle_fallback_secs is not None:
            self.IDLE_FALLBACK_SECS = idle_fallback_secs

        self._socket: Optional[websocket_client.ClientConnection] = None
        self._receive_task: Optional[asyncio.Task] = None
        self._end_response_task: Optional[asyncio.Task] = None
        self._ready = asyncio.Event()
        self._disconnecting = False

        self._input_sample_rate = 16000
        self._output_sample_rate = 16000
        self._resampler = create_stream_resampler()

        self._conversation_id: Optional[str] = None
        self._responding = False
        self._saw_agent_text = False
        self._response_complete = False
        self._pending_tool_calls: set[str] = set()
        self._last_user_id: Optional[str] = None

    # -- introspection (used by the pipeline for runtime.json) ---------------

    @property
    def conversation_id(self) -> Optional[str]:
        return self._conversation_id

    def can_generate_metrics(self) -> bool:
        return True

    # -- lifecycle -----------------------------------------------------------

    async def start(self, frame: StartFrame):
        await super().start(frame)
        try:
            url = await self._get_signed_url()
            logger.info(f"[ElevenAgents] Connecting to agent {self._agent_id}")
            self._socket = await websocket_client.connect(url, max_size=None)
            self._receive_task = self.create_task(self._receive_messages())
            await self._send_initiation_data()
            await asyncio.wait_for(self._ready.wait(), timeout=self.READY_TIMEOUT_SECS)
        except Exception as e:
            await self.push_error("Failed to connect to ElevenAgents", e, fatal=True)

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._disconnect()

    async def _disconnect(self):
        self._disconnecting = True
        self._cancel_end_response_timer()
        if self._socket:
            try:
                await self._socket.close()
            except Exception:  # pragma: no cover - best effort
                pass
            self._socket = None
        if self._receive_task:
            await self.cancel_task(self._receive_task, timeout=1.0)
            self._receive_task = None

    async def _get_signed_url(self) -> str:
        """Fetch a signed WebSocket URL (works for both public and authenticated agents)."""
        url = f"{self._api_base}/v1/convai/conversation/get-signed-url"
        async with aiohttp.ClientSession() as session:
            async with session.get(
                url,
                params={"agent_id": self._agent_id},
                headers={"xi-api-key": self._api_key},
            ) as resp:
                body = await resp.text()
                if resp.status != 200:
                    raise RuntimeError(
                        f"get-signed-url failed ({resp.status}) for agent {self._agent_id}: {body[:300]}"
                    )
                return json.loads(body)["signed_url"]

    def build_initiation_message(self) -> dict[str, Any]:
        """Build ``conversation_initiation_client_data`` (exposed for tests)."""
        message: dict[str, Any] = {"type": "conversation_initiation_client_data"}
        if self._prompt_override is not None:
            message["conversation_config_override"] = {
                "agent": {"prompt": {"prompt": self._prompt_override}}
            }
        return message

    async def _send_initiation_data(self):
        await self._send(self.build_initiation_message())

    # -- frame processing ----------------------------------------------------

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, InputAudioRawFrame):
            await self._send_user_audio(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, (UserStoppedSpeakingFrame, VADUserStoppedSpeakingFrame)):
            await self.start_ttfb_metrics()
            await self.push_frame(frame, direction)
        else:
            # Context frames are intentionally ignored: ElevenAgents keeps its own
            # conversation state server-side and tool results are delivered via
            # broadcast_frame() below.
            await self.push_frame(frame, direction)

    async def broadcast_frame(self, frame_cls, **kwargs):
        """Intercept function-call results so they can be returned to ElevenLabs."""
        if frame_cls is FunctionCallResultFrame:
            await self._send_tool_result(kwargs.get("tool_call_id"), kwargs.get("result"))
        await super().broadcast_frame(frame_cls, **kwargs)

    async def _send_user_audio(self, frame: InputAudioRawFrame):
        if not self._socket or not self._ready.is_set():
            return
        audio = frame.audio
        if frame.sample_rate != self._input_sample_rate:
            audio = await self._resampler.resample(
                audio, frame.sample_rate, self._input_sample_rate
            )
        await self._send({"user_audio_chunk": base64.b64encode(audio).decode("ascii")})

    async def _send_tool_result(self, tool_call_id: Optional[str], result: Any):
        if not tool_call_id or tool_call_id not in self._pending_tool_calls:
            return
        self._pending_tool_calls.discard(tool_call_id)
        is_error = result is None
        payload = "tool call timed out" if is_error else (
            result if isinstance(result, str) else json.dumps(result)
        )
        await self._send(
            {
                "type": "client_tool_result",
                "tool_call_id": tool_call_id,
                "result": payload,
                "is_error": is_error,
            }
        )
        # If the agent produces no speech after the tool result, still close the response.
        self._schedule_end_response()

    async def _send(self, content: dict[str, Any]):
        if self._disconnecting or not self._socket:
            return
        try:
            await self._socket.send(json.dumps(content))
        except Exception as e:
            if self._disconnecting or not self._socket:
                return
            await self.push_error("ElevenAgents websocket send error", e, fatal=True)

    # -- receive loop ----------------------------------------------------------

    async def _receive_messages(self):
        if not self._socket:
            return
        try:
            async for raw in self._socket:
                try:
                    data = json.loads(raw)
                except (TypeError, ValueError):
                    logger.debug("[ElevenAgents] Ignoring non-JSON message")
                    continue
                try:
                    await self._handle_event(data)
                except Exception as e:
                    logger.exception(f"[ElevenAgents] Error handling event {data.get('type')}: {e}")
        except Exception as e:
            if not self._disconnecting:
                await self.push_error("ElevenAgents websocket receive error", e, fatal=True)
            return

        if not self._disconnecting:
            await self.push_error(
                "ElevenAgents websocket closed unexpectedly",
                RuntimeError(f"close code={getattr(self._socket, 'close_code', None)}"),
                fatal=True,
            )

    async def _handle_event(self, data: dict[str, Any]):
        etype = data.get("type")

        if etype == "conversation_initiation_metadata":
            meta = data.get("conversation_initiation_metadata_event", {})
            self._conversation_id = meta.get("conversation_id")
            self._input_sample_rate = parse_pcm_sample_rate(meta.get("user_input_audio_format"))
            self._output_sample_rate = parse_pcm_sample_rate(meta.get("agent_output_audio_format"))
            logger.info(
                f"[ElevenAgents] Ready conversation_id={self._conversation_id} "
                f"in={self._input_sample_rate}Hz out={self._output_sample_rate}Hz"
            )
            self._ready.set()
            if self._greet_on_start:
                await self._send({"type": "user_message", "text": GREETING_TRIGGER_TEXT})
        elif etype == "ping":
            event_id = data.get("ping_event", {}).get("event_id")
            await self._send({"type": "pong", "event_id": event_id})
        elif etype == "audio":
            await self._handle_audio(data.get("audio_event", {}).get("audio_base_64"))
        elif etype == "agent_response":
            await self._handle_agent_response(data.get("agent_response_event", {}))
        elif etype == "agent_response_complete":
            self._response_complete = True
            self._schedule_end_response()
        elif etype == "agent_response_correction":
            logger.warning(f"[ElevenAgents] agent_response_correction: {data}")
        elif etype == "user_transcript":
            text = data.get("user_transcription_event", {}).get("user_transcript", "")
            await self._handle_user_transcript(text)
        elif etype == "client_tool_call":
            await self._handle_tool_call(data.get("client_tool_call", {}))
        elif etype == "interruption":
            logger.warning(f"[ElevenAgents] Unexpected interruption event: {data}")
        elif etype in ("error", "client_error"):
            logger.error(f"[ElevenAgents] Server error event: {data}")
        else:
            logger.debug(f"[ElevenAgents] Unhandled event type: {etype}")

    async def _begin_response(self):
        if self._responding:
            return
        await self.stop_ttfb_metrics()
        await self.push_frame(LLMFullResponseStartFrame())
        await self.push_frame(TTSStartedFrame())
        self._responding = True
        self._saw_agent_text = False
        self._response_complete = False

    async def _handle_audio(self, audio_b64: Optional[str]):
        if not audio_b64:
            return
        audio = base64.b64decode(audio_b64)
        if not audio:
            return
        await self._begin_response()
        await self.push_frame(TTSAudioRawFrame(audio, self._output_sample_rate, 1))
        self._schedule_end_response()

    async def _handle_agent_response(self, event: dict[str, Any]):
        text = (event.get("agent_response") or "").strip()
        if not text:
            return
        await self._begin_response()
        self._saw_agent_text = True
        # Trailing space: the transcript shim joins fragments verbatim.
        await self.push_frame(TTSTextFrame(text=f"{text} ", aggregated_by=AggregationType.SENTENCE))
        self._schedule_end_response()

    async def _handle_user_transcript(self, text: str):
        await self.push_frame(
            TranscriptionFrame(
                user_id=self._last_user_id or "",
                timestamp=time_now_iso8601(),
                result=text,
                text=text,
            ),
            FrameDirection.UPSTREAM,
        )

    async def _handle_tool_call(self, call: dict[str, Any]):
        tool_call_id = call.get("tool_call_id")
        tool_name = call.get("tool_name")
        if not tool_call_id or not tool_name:
            logger.warning(f"[ElevenAgents] Malformed client_tool_call: {call}")
            return
        self._pending_tool_calls.add(tool_call_id)
        self._cancel_end_response_timer()
        await self.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name=tool_name,
                    tool_call_id=tool_call_id,
                    arguments=call.get("parameters") or {},
                    context=None,
                )
            ]
        )

    # -- response end detection ---------------------------------------------------

    def _cancel_end_response_timer(self):
        if self._end_response_task and not self._end_response_task.done():
            self._end_response_task.cancel()
        self._end_response_task = None

    def _schedule_end_response(self):
        """(Re)start the quiet-period timer that closes the current response."""
        self._cancel_end_response_timer()
        if not self._responding or self._pending_tool_calls:
            return
        delay = self.COMPLETE_DRAIN_SECS if self._response_complete else self.IDLE_FALLBACK_SECS
        self._end_response_task = asyncio.ensure_future(self._end_response_after(delay))

    async def _end_response_after(self, delay: float):
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        await self._finish_response()

    async def _finish_response(self):
        if not self._responding:
            return
        self._responding = False
        self._response_complete = False
        await self.push_frame(TTSStoppedFrame())
        await self.push_frame(LLMFullResponseEndFrame())


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class ElevenAgentsPipeline(RealtimePipeline):
    """Pipeline for ElevenLabs ElevenAgents (ElevenLabs STT + LLM + ElevenLabs TTS).

    Reuses the realtime pipeline's paced input, VAD, turn gating, recording and
    scripted tool handling; only service construction differs.
    """

    requires_service = False  # This pipeline creates its own ElevenAgentsLLMService

    def _create_llm(self, service_class: Optional[type], model: str) -> FrameProcessor:
        api_key = os.getenv("ELEVENLABS_API_KEY")
        if not api_key:
            raise EnvironmentError("ELEVENLABS_API_KEY environment variable is required")

        llm_id = parse_elevenagents_model(model)
        benchmark_name = getattr(self.benchmark, "name", "")
        agent_id = resolve_agent_id(benchmark_name, llm_id)

        # Always send the benchmark's current system prompt as the session override so a
        # stale agent config can never silently change what is being evaluated. In
        # rehydration mode, the golden history is appended (same approach as Ultravox).
        system_instruction = getattr(self.benchmark, "system_instruction", "")
        prompt = system_instruction
        if self._rehydration_turns:
            _, suffix = self.build_rehydration_history(self._rehydration_turns)
            prompt = system_instruction + suffix
            logger.info(
                f"[Rehydration/ElevenAgents] Appended {len(self._rehydration_turns)} golden turns "
                f"to the session prompt override ({len(prompt)} chars total)"
            )

        logger.info(
            f"Using ElevenAgents agent={agent_id} benchmark={benchmark_name} llm={llm_id}"
        )
        self._agent_metadata = {
            "agent_id": agent_id,
            "llm": llm_id,
            "benchmark": benchmark_name,
            "config": (load_registry().get(benchmark_name, {}).get(llm_id) or {}).get("config"),
            "pipeline_kind": "cascaded (ElevenLabs STT -> LLM -> ElevenLabs TTS)",
        }
        self._write_agent_metadata()
        return ElevenAgentsLLMService(
            api_key=api_key,
            agent_id=agent_id,
            prompt_override=prompt,
            # Mirror the other pipelines' "Greet the user briefly." trigger, but not mid-conversation.
            greet_on_start=not self._rehydration_turns,
            api_base=os.getenv("ELEVENLABS_API_BASE", DEFAULT_API_BASE),
        )

    def _write_agent_metadata(self) -> None:
        """Persist agent/config details next to the run artifacts for reproducibility."""
        run_dir = getattr(self.recorder, "run_dir", None)
        metadata = getattr(self, "_agent_metadata", None)
        if run_dir is None or metadata is None:
            return
        try:
            (Path(run_dir) / "elevenagents_agent.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )
        except OSError as e:
            logger.warning(f"[ElevenAgents] Could not write agent metadata: {e}")

    async def _cleanup_after_run(self) -> None:
        if isinstance(self.llm, ElevenAgentsLLMService) and getattr(self, "_agent_metadata", None):
            self._agent_metadata["conversation_id"] = self.llm.conversation_id
            self._write_agent_metadata()
        await super()._cleanup_after_run()
