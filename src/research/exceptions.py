"""Domain exceptions for the integrated Research Orchestrator."""

from __future__ import annotations


class ResearchBotError(Exception):
    """Base error for all research orchestrator operations."""


class InputValidationError(ResearchBotError):
    """Raised when user-supplied research request fields are invalid."""


class LLMProviderError(ResearchBotError):
    """Raised when AI-Brain cannot execute or return a valid model response."""


class DispatchError(ResearchBotError):
    """Raised when dispatching a background research worker fails."""


class JobCancelledError(ResearchBotError):
    """Raised immediately when a user cancels an active research job."""
