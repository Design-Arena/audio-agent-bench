"""Pipeline implementations for different LLM service types.

Pipelines handle the full execution of multi-turn benchmarks including:
- Creating and configuring LLM services
- Managing turn flow (queuing turns, detecting end-of-turn)
- Recording transcripts and metrics
- Handling reconnection for long-running sessions

Available pipelines:
- TextPipeline: For text-based LLM services (OpenAI, Anthropic, Google, etc.)
- RealtimePipeline: For speech-to-speech services (OpenAI Realtime, Gemini Live)
- GrokRealtimePipeline: For xAI Grok Voice Agent API
- GLMRealtimePipeline: For Zhipu AI GLM-Realtime speech-to-speech service
- NovaSonicPipeline: For AWS Nova Sonic speech-to-speech service
- BlandOatmealPipeline: For Bland AI Oatmeal 1 speech-to-speech service
- GeminiLiveInteractionsPipeline: For Gemini Live 1 & Gemini Live Duplex 1 (Live Interactions API)
- OpenAILivePipeline: For OpenAI GPT-Live (Live WebSocket API with Responses delegation)
- MetaRealtimePipeline: For Meta Muse Realtime Voice (server-side delegation for tools)
"""

from audio_arena.pipelines.base import BasePipeline
from audio_arena.pipelines.text import TextPipeline
from audio_arena.pipelines.realtime import (
    RealtimePipeline,
    GeminiLiveLLMServiceWithReconnection,
    Gemini31LiveLLMService,
)
from audio_arena.pipelines.grok_realtime import (
    GrokRealtimePipeline,
    XAIRealtimeLLMService,
)
from audio_arena.pipelines.glm_realtime import (
    GLMRealtimePipeline,
    GLMRealtimeLLMService,
)
from audio_arena.pipelines.nova_sonic import (
    NovaSonicPipeline,
    NovaSonicLLMServiceWithCompletionSignal,
    NovaSonicTurnGate,
)
from audio_arena.pipelines.bland_oatmeal import (
    BlandOatmealPipeline,
    BlandOatmealLLMService,
)
from audio_arena.pipelines.gemini_live_interactions import (
    GeminiLiveInteractionsPipeline,
    GeminiLiveInteractionsLLMService,
    GeminiLiveInteractionsTurnGate,
)
from audio_arena.pipelines.meta_realtime import (
    MetaRealtimePipeline,
    MetaRealtimeLLMService,
)
from audio_arena.pipelines.openai_live import (
    OpenAILivePipeline,
    OpenAILiveLLMService,
)

__all__ = [
    "BasePipeline",
    "TextPipeline",
    "RealtimePipeline",
    "GeminiLiveLLMServiceWithReconnection",
    "Gemini31LiveLLMService",
    "GrokRealtimePipeline",
    "XAIRealtimeLLMService",
    "GLMRealtimePipeline",
    "GLMRealtimeLLMService",
    "NovaSonicPipeline",
    "NovaSonicLLMServiceWithCompletionSignal",
    "NovaSonicTurnGate",
    "BlandOatmealPipeline",
    "BlandOatmealLLMService",
    "GeminiLiveInteractionsPipeline",
    "GeminiLiveInteractionsLLMService",
    "GeminiLiveInteractionsTurnGate",
    "OpenAILivePipeline",
    "OpenAILiveLLMService",
    "MetaRealtimePipeline",
    "MetaRealtimeLLMService",
]
