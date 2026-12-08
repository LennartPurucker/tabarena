"""The budget policy of TabArena-v0.2. Every number is a working value until the pilot reports."""

from __future__ import annotations

from tabarena.run import BudgetPolicy

LARGE_ABOVE_CELLS = 3_000_000
"""A task with more train cells runs on the large machine tier, for every method.

The 45 tasks of the dev release fall into two groups: 31 with at most 2.1 million train cells (at most 77,000
train rows) and 14 with 3.4 million or more (373,000 train rows or more). The bound is between them. On the
GPU track the large tier is the card with more memory, which the launch names.
"""
POLICY = BudgetPolicy(a=5.0, b=0.5, large_above_cells=LARGE_ABOVE_CELLS)
"""A fit budget of ``5 * sqrt(cells)`` seconds, held between one and ten hours.

A task of up to 518,400 train cells gets the hour, one of 51.84 million cells or more the ten hours. The
prediction has the fit budget as its own limit, set-up has 15 minutes, and a system gets four fit budgets.
A task above ``LARGE_ABOVE_CELLS`` is planned for the large machine tier.
"""
N_CONFIGS = 25
"""The configs of a method that every split of every task runs, counted from the default."""
