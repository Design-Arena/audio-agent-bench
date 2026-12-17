import asyncio
import json
import unittest
from types import SimpleNamespace

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.realtime import events as rt_events

from audio_arena.pipelines.glm_realtime import GLMRealtimeLLMService
from audio_arena.pipelines.grok_realtime import XAIRealtimeLLMService
from audio_arena.pipelines.openai_realtime import (
    OpenAIRealtimeLLMServiceExplicitToolResult,
)


def _wire_async_pipecat_service(service):
    """Attach minimal Pipecat frame/task hooks and capture outbound client events."""
    service._context = LLMContext([{"role": "system", "content": "Be concise."}])
    service.sent_events = []

    async def capture_frame(frame, direction=None):
        return None

    async def capture_send_client_event(event):
        service.sent_events.append(event)

    async def fake_cancel_task(task):
        task.cancel()

    service.push_frame = capture_frame
    service.send_client_event = capture_send_client_event
    service.create_task = lambda coro, **kw: asyncio.create_task(coro)
    service.cancel_task = fake_cancel_task
    return service


class RealtimeToolResultSyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_openai_realtime_awaits_async_handler_for_each_tool_call(self):
        last_result = {"status": "stale_initial"}
        service = OpenAIRealtimeLLMServiceExplicitToolResult(
            api_key="test-openai-key",
            model="gpt-realtime",
            get_last_tool_result=lambda: last_result,
        )
        _wire_async_pipecat_service(service)

        async def async_catchall(params):
            await asyncio.sleep(0.02)
            nonlocal last_result
            if params.function_name == "book_hotel":
                last_result = {"status": "not_available", "reason": "early_call"}
            else:
                last_result = {"status": "sent", "message_id": "MSG-4402"}
            await params.result_callback(last_result)

        service.register_function(None, async_catchall)

        service._pending_function_calls["call_1"] = SimpleNamespace(name="book_hotel")
        await service._handle_evt_function_call_arguments_done(
            SimpleNamespace(call_id="call_1", arguments=json.dumps({"hotel": "Manhattan"}))
        )

        service._pending_function_calls["call_2"] = SimpleNamespace(name="send_email")
        await service._handle_evt_function_call_arguments_done(
            SimpleNamespace(call_id="call_2", arguments=json.dumps({"to": "alex@example.com"}))
        )

        outputs = [
            (ev.item.call_id, json.loads(ev.item.output))
            for ev in service.sent_events
            if isinstance(ev, rt_events.ConversationItemCreateEvent)
            and ev.item.type == "function_call_output"
        ]
        self.assertEqual(
            outputs,
            [
                ("call_1", {"status": "not_available", "reason": "early_call"}),
                ("call_2", {"status": "sent", "message_id": "MSG-4402"}),
            ],
        )
        self.assertIn("call_1", service._completed_tool_calls)
        self.assertIn("call_2", service._completed_tool_calls)

    async def test_xai_grok_realtime_awaits_async_handler_in_multi_call_response_done(self):
        last_result = {"status": "stale_initial"}
        service = XAIRealtimeLLMService(
            api_key="test-xai-key",
            model="grok-realtime",
            get_last_tool_result=lambda: last_result,
        )
        _wire_async_pipecat_service(service)

        async def async_catchall(params):
            await asyncio.sleep(0.02)
            nonlocal last_result
            if params.function_name == "check_availability":
                last_result = {"slots": ["09:00", "15:15"]}
            else:
                last_result = {"booking_id": "APT-991"}
            await params.result_callback(last_result)

        service.register_function(None, async_catchall)

        await service._handle_xai_response_done(
            {
                "response": {
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "xai_1",
                            "name": "check_availability",
                            "arguments": json.dumps({"date": "2025-01-13"}),
                        },
                        {
                            "type": "function_call",
                            "call_id": "xai_2",
                            "name": "book_appointment",
                            "arguments": json.dumps({"time": "09:00"}),
                        },
                    ]
                }
            }
        )

        outputs = [
            (ev.item.call_id, json.loads(ev.item.output))
            for ev in service.sent_events
            if isinstance(ev, rt_events.ConversationItemCreateEvent)
            and ev.item.type == "function_call_output"
        ]
        self.assertEqual(
            outputs,
            [
                ("xai_1", {"slots": ["09:00", "15:15"]}),
                ("xai_2", {"booking_id": "APT-991"}),
            ],
        )
        self.assertIsInstance(service.sent_events[-1], rt_events.ResponseCreateEvent)

    async def test_glm_realtime_awaits_async_handler_for_queued_calls(self):
        last_result = {"status": "stale_initial"}
        service = GLMRealtimeLLMService(
            api_key="test-zhipu-key",
            model="glm-realtime-flash",
            get_last_tool_result=lambda: last_result,
        )
        _wire_async_pipecat_service(service)

        async def async_catchall(params):
            await asyncio.sleep(0.02)
            nonlocal last_result
            if params.function_name == "lookup_item":
                last_result = {"item_id": "SKU-12", "price": 4.99}
            else:
                last_result = {"cart_total": 4.99}
            await params.result_callback(last_result)

        service.register_function(None, async_catchall)
        service._pending_glm_function_calls.extend(
            [
                {
                    "call_id": "glm_1",
                    "name": "lookup_item",
                    "arguments": json.dumps({"query": "oats"}),
                },
                {
                    "call_id": "glm_2",
                    "name": "add_to_cart",
                    "arguments": json.dumps({"item_id": "SKU-12", "qty": 1}),
                },
            ]
        )

        await service._handle_glm_response_done({"response": {"output": []}})

        outputs = [
            (ev.item.call_id, json.loads(ev.item.output))
            for ev in service.sent_events
            if isinstance(ev, rt_events.ConversationItemCreateEvent)
            and ev.item.type == "function_call_output"
        ]
        self.assertEqual(
            outputs,
            [
                ("glm_1", {"item_id": "SKU-12", "price": 4.99}),
                ("glm_2", {"cart_total": 4.99}),
            ],
        )
        self.assertIsInstance(service.sent_events[-1], rt_events.ResponseCreateEvent)

    async def test_tool_timeout_returns_explicit_error_payload_instead_of_dropping_output(self):
        service = OpenAIRealtimeLLMServiceExplicitToolResult(
            api_key="test-openai-key",
            model="gpt-realtime",
        )
        _wire_async_pipecat_service(service)

        async def stalled_handler(params):
            await asyncio.sleep(5.0)

        service.register_function(None, stalled_handler)
        result = await service._execute_function_call_and_get_result(
            call_id="call_timeout",
            function_name="slow_tool",
            arguments={},
            timeout=0.05,
        )
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_code"], "TOOL_TIMEOUT")


if __name__ == "__main__":
    unittest.main()
