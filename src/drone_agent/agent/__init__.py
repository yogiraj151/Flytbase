"""
Agent package — exports router agent (offline) and LLM agent (optional).
"""
from __future__ import annotations

__all__ = ["get_agent"]


def get_agent(mode: str = "auto"):
    """
    Return the appropriate agent.
    'auto': use LLM agent if LLM_PROVIDER is set, else router agent.
    'router': always use the offline intent router.
    'llm': always try LLM agent (falls back to router if unavailable).
    """
    from drone_agent.config import get_config
    cfg = get_config()

    if mode in ("auto", "llm") and cfg.llm_enabled:
        try:
            from drone_agent.agent.llm_agent import LLMAgent
            return LLMAgent()
        except ImportError:
            pass

    from drone_agent.agent.router_agent import RouterAgent
    return RouterAgent()
