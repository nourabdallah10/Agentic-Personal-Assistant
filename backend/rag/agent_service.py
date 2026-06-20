"""LangGraph ReAct agent with checkpoint memory (mirrors Node `agent.js`)."""

from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from rag.tools import search_knowledge_base

_checkpointer = MemorySaver()
_agent = None

SYSTEM_PROMPT = (
    "You are a helpful AI assistant with access to a knowledge base. When users ask questions, "
    "search the knowledge base using the available tools to find relevant information. "
    "Be concise and accurate."
)


def _get_agent():
    global _agent
    if _agent is not None:
        return _agent

    model = ChatOpenAI(model="gpt-4o", temperature=0)
    _agent = create_react_agent(
        model,
        [search_knowledge_base],
        prompt=SYSTEM_PROMPT,
        checkpointer=_checkpointer,
    )
    return _agent


def _extract_text_from_message(msg) -> str:
    content = getattr(msg, "content", "") or ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text") or "")
        return "".join(parts)
    return str(content)


def run_agent(*, message: str, session_id: str = "default") -> str:
    agent = _get_agent()
    print(f'🤖 Running agent for: "{message}"')

    result = agent.invoke(
        {"messages": [HumanMessage(content=message)]},
        config={"configurable": {"thread_id": session_id}},
    )

    messages = result.get("messages") or []
    if not messages:
        return ""

    last = messages[-1]
    if isinstance(last, AIMessage):
        out = _extract_text_from_message(last)
        print(f"✅ Agent response: {out[:100]}...")
        return out

    out = _extract_text_from_message(last)
    print(f"✅ Agent response: {out[:100]}...")
    return out
