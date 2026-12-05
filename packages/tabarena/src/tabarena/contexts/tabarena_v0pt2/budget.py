"""The budget policy of TabArena-v0.2. Every number is a working value until the pilot reports."""

from __future__ import annotations

from tabarena.run import BudgetPolicy

POLICY = BudgetPolicy(a=5.0, b=0.5)
"""A fit budget of ``5 * sqrt(cells)`` seconds, held between one and ten hours.

A task of up to 518,400 train cells gets the hour, one of 51.84 million cells or more the ten hours. The
prediction has the fit budget as its own limit, set-up has 15 minutes, and a system gets four fit budgets.
"""
N_CONFIGS = 25
"""The configs of a method that every split of every task runs, counted from the default."""
