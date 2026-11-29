"""
Analyzer package — exports the get_analyzer factory.
"""
from __future__ import annotations

from drone_agent.analyzer.base import BaseAnalyzer
from drone_agent.analyzer.rule_based import RuleBasedAnalyzer


def get_analyzer(mode: str = "rule") -> BaseAnalyzer:
    """Return the appropriate analyzer based on mode."""
    if mode == "llm":
        try:
            from drone_agent.analyzer.llm_analyzer import LLMAnalyzer
            from drone_agent.config import get_config
            cfg = get_config()
            if cfg.llm_enabled:
                return LLMAnalyzer()
        except ImportError:
            pass
    return RuleBasedAnalyzer()


__all__ = ["BaseAnalyzer", "RuleBasedAnalyzer", "get_analyzer"]
