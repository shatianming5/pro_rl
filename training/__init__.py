"""
Utilities for preference-based and reinforcement learning training loops
aimed at the Plot Critique Tree (PCT) reviewer.

This package groups data extraction helpers, dataset builders, and training
scripts so that experiments can be orchestrated with `python -m training.*`
entry points.
"""

from __future__ import annotations

__all__ = [
    "config",
    "pct_sessions",
]
