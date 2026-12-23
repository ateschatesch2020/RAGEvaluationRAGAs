"""Compatibility shim for an upstream ragas/langchain-community version mismatch.

ragas unconditionally imports `langchain_community.chat_models.vertexai.ChatVertexAI`
at module load time, purely to register it in an internal list of supported chat
model classes. That submodule was removed from langchain-community>=0.4.0 as part of
its provider-integration sunset, so `import ragas` raises ModuleNotFoundError unless
this stub is registered first. This project never uses Vertex AI (OpenRouter is
accessed only through langchain_openai.ChatOpenAI), so a placeholder class is safe.
Import this module before importing anything from ragas.
"""

import asyncio
import sys
import types

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

if sys.platform == "win32" and hasattr(asyncio, "proactor_events"):
    _orig_proactor_close = asyncio.proactor_events._ProactorBasePipeTransport.close

    def _safe_proactor_close(self):
        try:
            _orig_proactor_close(self)
        except RuntimeError:
            pass  # "Event loop is closed" during asyncio.run() teardown

    asyncio.proactor_events._ProactorBasePipeTransport.close = _safe_proactor_close

if "langchain_community.chat_models.vertexai" not in sys.modules:
    try:
        import langchain_community.chat_models.vertexai  # noqa: F401
    except ModuleNotFoundError:
        _stub = types.ModuleType("langchain_community.chat_models.vertexai")

        class ChatVertexAI:  # placeholder, never instantiated
            pass

        _stub.ChatVertexAI = ChatVertexAI
        sys.modules["langchain_community.chat_models.vertexai"] = _stub
