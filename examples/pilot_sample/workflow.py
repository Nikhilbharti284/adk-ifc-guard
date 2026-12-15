"""Fictional offline workflow fixture for the synthetic paid-pilot sample.

Synthetic fixture only (not a customer workflow or client audit).
Uses a scripted BaseLlm, dummy in-process tools, and temporary SQLite.
"""

from __future__ import annotations

from typing import Any, AsyncGenerator

from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types

from adk_ifc_guard import AdkIfcGuardPlugin


class ScriptedPilotLlm(BaseLlm):
    """Deterministic offline BaseLlm for synthetic pilot regression checks."""

    model: str = "scripted-pilot-sample"
    script: list[list[LlmResponse]] = []
    call_index: int = 0

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        idx = min(self.call_index, len(self.script) - 1)
        self.call_index += 1
        for resp in self.script[idx]:
            yield resp


def fn_call(name: str, args: dict[str, Any]) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_function_call(name=name, args=args)],
        )
    )


def text_reply(text: str) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=text)],
        ),
        partial=False,
        turn_complete=True,
    )


async def run_guarded_workflow(
    *,
    root_agent: LlmAgent,
    plugin: AdkIfcGuardPlugin,
    app_name: str,
    user_id: str,
    session_id: str,
    prompt: str,
) -> dict[str, Any]:
    """Run a local non-streaming workflow through real ADK Runner + plugin.guard_run()."""
    ss = InMemorySessionService()
    await ss.create_session(app_name=app_name, user_id=user_id, session_id=session_id)
    runner = Runner(
        app=App(name=app_name, root_agent=root_agent, plugins=[plugin]),
        session_service=ss,
    )
    parent_texts: list[str] = []
    final_root_responses: list[str] = []
    parent_calls: list[dict[str, Any]] = []
    try:
        async for ev in plugin.guard_run(
            runner,
            user_id=user_id,
            session_id=session_id,
            new_message=types.Content(role="user", parts=[types.Part.from_text(text=prompt)]),
        ):
            author = getattr(ev, "author", "")
            content = getattr(ev, "content", None)
            parts = getattr(content, "parts", None) or []
            if author != root_agent.name:
                continue
            ev_texts: list[str] = []
            for part in parts:
                if getattr(part, "text", None):
                    parent_texts.append(part.text)
                    ev_texts.append(part.text)
                fc = getattr(part, "function_call", None)
                if fc is not None:
                    parent_calls.append({"id": getattr(fc, "id", None), "name": getattr(fc, "name", None)})
            is_final_fn = getattr(ev, "is_final_response", None)
            is_final = bool(is_final_fn()) if callable(is_final_fn) else bool(ev_texts)
            if is_final and ev_texts:
                final_root_responses.append("".join(ev_texts))
    finally:
        await runner.close()
    return {
        "parent_texts": parent_texts,
        "final_root_response": final_root_responses[-1] if final_root_responses else None,
        "parent_calls": parent_calls,
    }
