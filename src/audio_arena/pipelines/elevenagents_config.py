"""Pure builders for ElevenAgents tool/agent configs (no network I/O).

Used by ``scripts/elevenagents_setup.py`` and covered by unit tests.
"""

import copy
from typing import Any, Optional

# Audio is pinned to 24 kHz PCM so it matches the benchmark WAVs / recording rate
# without resampling in either direction.
AGENT_AUDIO_FORMAT = "pcm_24000"

DEFAULT_ASR_PROVIDER = "scribe_v3_live"
DEFAULT_TTS_MODEL = "eleven_v4_turbo"
DEFAULT_VOICE_ID = "cjVigY5qzO86Huf0OWal"  # ElevenLabs default voice

# Events the pipeline consumes. ``agent_response_complete`` must be explicitly enabled.
CLIENT_EVENTS = [
    "conversation_initiation_metadata",
    "ping",
    "audio",
    "interruption",
    "user_transcript",
    "agent_response",
    "agent_response_correction",
    "agent_response_complete",
    "client_tool_call",
]

# Long enough for the largest benchmark (75 turns) with margin; the platform default is 600s.
MAX_DURATION_SECONDS = 7200
# Do not let the agent re-engage the user ("Are you still there?") between benchmark turns.
DEFAULT_TURN_TIMEOUT_SECONDS = 30


def _sanitize_property(name: str, prop: dict[str, Any], warnings: list[str], path: str) -> dict[str, Any]:
    """Make a benchmark JSON-schema property acceptable to ElevenLabs.

    ElevenLabs requires LLM-provided properties to carry a description.
    """
    out = copy.deepcopy(prop)
    out.setdefault("description", name.replace("_", " "))
    ptype = out.get("type")
    if ptype == "array":
        items = out.get("items")
        if isinstance(items, dict):
            items = _sanitize_property(f"{name} item", items, warnings, f"{path}[]")
            out["items"] = items
            if items.get("type") == "object" and not items.get("properties"):
                warnings.append(
                    f"{path}: array items are objects without declared properties; "
                    "verify the schema is accepted by ElevenLabs and the model fills it correctly."
                )
    elif ptype == "object":
        nested = out.get("properties")
        if isinstance(nested, dict):
            out["properties"] = {
                key: _sanitize_property(key, value, warnings, f"{path}.{key}")
                for key, value in nested.items()
            }
    return out


def build_client_tool_config(
    function_schema,
    *,
    pre_tool_speech: str = "off",
    response_timeout_secs: int = 30,
) -> tuple[dict[str, Any], list[str]]:
    """Convert a pipecat ``FunctionSchema`` into an ElevenLabs client-tool ``tool_config``.

    Returns ``(tool_config, warnings)``.
    """
    warnings: list[str] = []
    config: dict[str, Any] = {
        "type": "client",
        "name": function_schema.name,
        "description": function_schema.description or function_schema.name,
        # The benchmark returns scripted results that the LLM must see before speaking.
        "expects_response": True,
        "response_timeout_secs": response_timeout_secs,
        # "off" keeps pre-tool filler ("let me check...") from splitting turns into extra segments.
        "pre_tool_speech": pre_tool_speech,
    }
    properties = function_schema.properties or {}
    if properties:
        config["parameters"] = {
            "type": "object",
            "properties": {
                key: _sanitize_property(key, value, warnings, f"{function_schema.name}.{key}")
                for key, value in properties.items()
            },
            "required": list(function_schema.required or []),
        }
    return config, warnings


def build_agent_config(
    *,
    name: str,
    system_instruction: str,
    llm: str,
    tool_ids: list[str],
    asr_provider: str = DEFAULT_ASR_PROVIDER,
    tts_model: str = DEFAULT_TTS_MODEL,
    voice_id: str = DEFAULT_VOICE_ID,
    turn_timeout: float = DEFAULT_TURN_TIMEOUT_SECONDS,
    temperature: Optional[float] = None,
) -> dict[str, Any]:
    """Build the body for ``POST /v1/convai/agents/create`` (also valid for PATCH)."""
    prompt: dict[str, Any] = {
        "prompt": system_instruction,
        "llm": llm,
        "tool_ids": list(tool_ids),
    }
    if temperature is not None:
        prompt["temperature"] = temperature

    return {
        "name": name,
        "conversation_config": {
            "asr": {
                "provider": asr_provider,
                "user_input_audio_format": AGENT_AUDIO_FORMAT,
            },
            "turn": {
                "turn_timeout": turn_timeout,
                "silence_end_call_timeout": -1,
            },
            "tts": {
                "model_id": tts_model,
                "voice_id": voice_id,
                "agent_output_audio_format": AGENT_AUDIO_FORMAT,
            },
            "conversation": {
                "max_duration_seconds": MAX_DURATION_SECONDS,
                "client_events": list(CLIENT_EVENTS),
            },
            "agent": {
                # The pipeline triggers the greeting itself, like the other pipelines do.
                "first_message": "",
                "language": "en",
                "prompt": prompt,
            },
        },
        "platform_settings": {
            # Signed-URL connections only.
            "auth": {"enable_auth": True},
            # The pipeline always sends the benchmark's current system prompt (plus golden
            # history in --rehydrate mode) as a session override.
            "overrides": {
                "conversation_config_override": {
                    "agent": {"prompt": {"prompt": True}},
                }
            },
        },
    }


def agent_config_snapshot(agent_config: dict[str, Any]) -> dict[str, Any]:
    """Reproducibility metadata (no prompt text) stored in the registry and run dirs."""
    cc = agent_config["conversation_config"]
    prompt = cc["agent"]["prompt"]
    return {
        "llm": prompt.get("llm"),
        "temperature": prompt.get("temperature"),
        "asr_provider": cc["asr"]["provider"],
        "tts_model": cc["tts"]["model_id"],
        "voice_id": cc["tts"]["voice_id"],
        "audio_format": cc["tts"]["agent_output_audio_format"],
        "turn_timeout": cc["turn"]["turn_timeout"],
        "tool_count": len(prompt.get("tool_ids", [])),
    }
