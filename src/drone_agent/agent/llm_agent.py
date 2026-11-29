"""
LLM-powered agent using LangChain tool-calling.
Falls back to RouterAgent if LangChain is unavailable.
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class LLMAgent:
    """
    Tool-calling agent backed by LangChain.
    Requires: langchain + a provider package (langchain-openai, langchain-anthropic, etc.)
    """

    def __init__(self) -> None:
        from drone_agent.config import get_config
        self._cfg = get_config()
        self._state: Any = None
        self._agent = None
        self._history: list[dict] = []
        self._init_agent()

    def _init_agent(self) -> None:
        try:
            from langchain.agents import AgentExecutor, create_tool_calling_agent
            from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
            from langchain_core.tools import tool as lc_tool
            from langchain_core.messages import HumanMessage, AIMessage

            # Build LangChain tools wrapping our tool functions
            # (tools are bound to self._state at query time)
            self._lc_tool = lc_tool
            self._AgentExecutor = AgentExecutor
            self._create_tool_calling_agent = create_tool_calling_agent
            self._ChatPromptTemplate = ChatPromptTemplate
            self._MessagesPlaceholder = MessagesPlaceholder
            self._HumanMessage = HumanMessage
            self._AIMessage = AIMessage

            self._llm = self._get_llm()
            logger.info("LLM agent initialized with provider: %s", self._cfg.llm_provider)
        except ImportError as e:
            logger.warning("LangChain not available: %s. Falling back to router agent.", e)
            self._agent = None

    def _get_llm(self):
        provider = self._cfg.llm_provider
        model = self._cfg.llm_model

        if provider == "openai":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                api_key=self._cfg.llm_api_key,
                model=model or "gpt-4o-mini",
                temperature=0,
            )
        elif provider == "anthropic":
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(
                api_key=self._cfg.llm_api_key,
                model=model or "claude-3-haiku-20240307",
                temperature=0,
            )
        elif provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI
            return ChatGoogleGenerativeAI(
                google_api_key=self._cfg.llm_api_key,
                model=model or "gemini-1.5-flash",
                temperature=0,
            )
        raise ValueError(f"Unsupported LLM provider: {provider}")

    def set_state(self, state) -> None:
        self._state = state
        self._build_executor()

    def _build_executor(self) -> None:
        """Build the LangChain AgentExecutor with tools bound to current state."""
        if not hasattr(self, "_llm") or not self._llm:
            return

        from drone_agent.agent.tools import (
            get_alerts, get_object_history, query_by_object,
            query_by_time, recommend_actions, semantic_search, summarize_video,
        )

        state = self._state
        lc_tool = self._lc_tool

        @lc_tool
        def tool_query_by_time(from_time: str = "00:00", to_time: str = "23:59") -> str:
            """Query events by time range (HH:MM format)."""
            return str(query_by_time(state, from_time, to_time))

        @lc_tool
        def tool_query_by_object(obj_type: str = "", color: str = "", make_model: str = "") -> str:
            """Query events by object type, color, or make/model."""
            return str(query_by_object(state, obj_type or None, color or None, make_model or None))

        @lc_tool
        def tool_get_alerts(severity: str = "", rule_id: str = "") -> str:
            """Get alerts filtered by severity or rule."""
            return str(get_alerts(state, severity or None, rule_id or None))

        @lc_tool
        def tool_get_object_history(identifier: str = "truck") -> str:
            """Get full history of a tracked object by name or type."""
            return str(get_object_history(state, identifier))

        @lc_tool
        def tool_semantic_search(query: str = "") -> str:
            """Semantic search over frame descriptions."""
            return str(semantic_search(state, query))

        @lc_tool
        def tool_summarize_video() -> str:
            """Get a summary of the entire video monitoring session."""
            return str(summarize_video(state))

        @lc_tool
        def tool_recommend_actions() -> str:
            """Get recommended security actions based on detected alerts."""
            return str(recommend_actions(state))

        tools = [
            tool_query_by_time, tool_query_by_object, tool_get_alerts,
            tool_get_object_history, tool_semantic_search,
            tool_summarize_video, tool_recommend_actions,
        ]

        prompt = self._ChatPromptTemplate.from_messages([
            ("system",
             "You are a Drone Security Analyst Agent. You help security personnel "
             "analyze drone footage and telemetry data. Use the available tools to "
             "answer questions accurately. Be concise and professional."),
            self._MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
            self._MessagesPlaceholder("agent_scratchpad"),
        ])

        agent = self._create_tool_calling_agent(self._llm, tools, prompt)
        self._executor = self._AgentExecutor(
            agent=agent, tools=tools, verbose=False, max_iterations=5
        )

    def chat(self, user_message: str) -> str:
        """Process a user message and return the agent's response."""
        if not self._state:
            return "Agent state not initialized."

        if not hasattr(self, "_executor") or not self._executor:
            # Fallback to router agent
            from drone_agent.agent.router_agent import RouterAgent
            if not hasattr(self, "_fallback"):
                self._fallback = RouterAgent()
                self._fallback.set_state(self._state)
            return self._fallback.chat(user_message)

        # Build LangChain message history
        from langchain_core.messages import HumanMessage, AIMessage
        lc_history = []
        for msg in self._history:
            if msg["role"] == "user":
                lc_history.append(HumanMessage(content=msg["content"]))
            else:
                lc_history.append(AIMessage(content=msg["content"]))

        try:
            result = self._executor.invoke({
                "input": user_message,
                "chat_history": lc_history,
            })
            response = result.get("output", "No response generated.")
        except Exception as e:
            logger.error("LLM agent error: %s", e)
            response = f"Error: {e}. Please try again."

        self._history.append({"role": "user", "content": user_message})
        self._history.append({"role": "assistant", "content": response})
        return response

    def reset_history(self) -> None:
        self._history.clear()

    @property
    def history(self) -> list[dict]:
        return list(self._history)
