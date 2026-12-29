"""One decider with one scale: which of the plan's options runs now.

The class of a need decides first. Inside a class the score decides: how much the need
matters, how long it waits, and how probable the advisor thinks the action is. Waiting
never moves a need to another class, but goals and growth each get a turn after a few turns
of what matters more. A purchase worth saving for keeps its price from everything that
matters less.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

from .catalog import BY_ID
from .plan import WAY_STEP, Option, Plan, Rank, Saving

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from .catalog import Resource
    from .state import PolicyState

# A need gains this much for each second it waits, up to a limit. Growth gets few turns,
# so there the limit is high enough for each need to have one before any has its second.
_URGENCY_PER_SECOND = 1 / 60
_MOST_URGENCY = 0.5
_MOST_URGENCY_OF_GROWTH = 4.0
# Another need must be better by this much before the agent turns to it.
_LOYALTY = 0.15
# How often in a row one need is served while another could be. Safety gets more.
_TURNS_IN_A_ROW = 3
_TURNS_FOR_SAFETY = 4
# After this many turns of more important needs, a class that waits is served. On 2026-12-28
# the goals always had an action, so for 10 minutes nobody trained villagers. On 2026-12-29
# there were always idle villagers or too little room, so the castle that was a goal was
# possible in 41 decisions and never built.
_TURNS_BEFORE_WAITING_CLASS = 3
# A need not seen for this long starts to wait anew: its action may only be held back.
_FORGET_SECONDS = 20.0
_NO_PROBABILITIES: Mapping[str, float] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class Choice:
    """The option to run, or None to wait, and what is kept in the bank meanwhile."""

    option: Option | None
    score: float = 0.0
    # The first purchase of the need that is saved for, with the price of all of them.
    saving: Saving | None = None

    @property
    def action(self) -> str:
        return "wait" if self.option is None else self.option.action

    @property
    def saved(self) -> dict[str, int]:
        """What other purchases must leave in the bank."""
        return {} if self.saving is None else {**self.saving.cost}


@dataclass(slots=True)
class Arbiter:
    """Weighs the options, and remembers what waits and what ran last."""

    _waiting_since: dict[str, float] = field(default_factory=dict)
    _last_seen: dict[str, float] = field(default_factory=dict)
    _last_need: str = ""
    _turns: int = 0
    # Turns in a row that went to needs more important than goals, and than growth.
    _turns_without_goal: int = 0
    _turns_without_growth: int = 0

    def choose(
        self,
        plan: Plan,
        state: PolicyState,
        now: float,
        probabilities: Mapping[str, float] = _NO_PROBABILITIES,
    ) -> Choice:
        """The best option that leaves the bank what a more important purchase waits for."""
        self._note_waiting(plan, now)
        saving = self._first_saving(plan.savings, now)
        ranked = self.ranked(plan, saving, state, now, probabilities)
        if not ranked:
            return Choice(None, saving=saving)
        option, score = self._waiting_class_due(ranked) or self._with_others_served(ranked)
        return Choice(option, score, saving)

    def ranked(
        self,
        plan: Plan,
        saving: Saving | None,
        state: PolicyState,
        now: float,
        probabilities: Mapping[str, float] = _NO_PROBABILITIES,
    ) -> list[tuple[Option, float]]:
        """The options that leave the bank the price of `saving`, each with its score:
        by class, and the best of a class first."""
        scored = [
            (option, self._score(option, now) + probabilities.get(option.action, 0.0))
            for option in plan.options
            if saving is None or self._may_pay(option, saving, state, now)
        ]
        return sorted(scored, key=lambda item: (item[0].rank, -item[1]))

    def record_attempt(self, option: Option, now: float) -> None:
        """Note that `option` ran: its need stops waiting, whether it worked or not."""
        self._turns = self._turns + 1 if option.need == self._last_need else 1
        self._last_need = option.need
        self._turns_without_goal = self._turns_without_goal + 1 if option.rank < Rank.GOALS else 0
        self._turns_without_growth = (
            self._turns_without_growth + 1 if option.rank < Rank.GROW else 0
        )
        self._waiting_since[option.need] = now

    def _note_waiting(self, plan: Plan, now: float) -> None:
        for need in {item.need for item in (*plan.options, *plan.savings)}:
            if now - self._last_seen.get(need, now) > _FORGET_SECONDS:
                self._waiting_since[need] = now
            self._waiting_since.setdefault(need, now)
            self._last_seen[need] = now

    def _score(self, item: Option | Saving, now: float) -> float:
        waited = now - self._waiting_since.get(item.need, now)
        most = _MOST_URGENCY_OF_GROWTH if item.rank is Rank.GROW else _MOST_URGENCY
        urgency = min(waited * _URGENCY_PER_SECOND, most)
        loyalty = _LOYALTY if item.need == self._last_need else 0.0
        step = item.place * WAY_STEP if isinstance(item, Option) else 0.0
        return item.weight + urgency + loyalty - step

    def _first_saving(self, savings: Iterable[Saving], now: float) -> Saving | None:
        """What keeps its price: every purchase the most important waiting need leads to."""
        ordered = sorted(savings, key=lambda item: (item.rank, -self._score(item, now)))
        if not ordered:
            return None
        first = ordered[0]
        price: Counter[Resource] = Counter()
        for saving in ordered:
            if saving.need == first.need:
                price.update(saving.cost)
        return replace(first, cost=MappingProxyType(price))

    def _may_pay(self, option: Option, saving: Saving, state: PolicyState, now: float) -> bool:
        """Whether `option` matters more than `saving`, or leaves its price in the bank."""
        if (option.rank, -self._score(option, now)) < (saving.rank, -self._score(saving, now)):
            return True
        cost = Counter[str](dict(state.civilization.cost_of(BY_ID[option.action])))
        return all(
            state.uncommitted(kind) - cost[kind] >= kept
            for kind, kept in saving.cost.items()
            if cost[kind]
        )

    def _waiting_class_due(self, ranked: list[tuple[Option, float]]) -> tuple[Option, float] | None:
        """The best option for a goal, or else for growth, once more important needs had
        their turns. Safety never waits for it."""
        if ranked[0][0].rank is Rank.SURVIVE:
            return None
        waited = ((Rank.GOALS, self._turns_without_goal), (Rank.GROW, self._turns_without_growth))
        due = [rank for rank, turns in waited if turns >= _TURNS_BEFORE_WAITING_CLASS]
        return next((item for rank in due for item in ranked if item[0].rank is rank), None)

    def _with_others_served(self, ranked: list[tuple[Option, float]]) -> tuple[Option, float]:
        """The first option, unless its need had its turns and another need has one."""
        first = ranked[0]
        turns = _TURNS_FOR_SAFETY if first[0].rank is Rank.SURVIVE else _TURNS_IN_A_ROW
        if first[0].need != self._last_need or self._turns < turns:
            return first
        return next((item for item in ranked if item[0].need != self._last_need), first)


__all__ = ["Arbiter", "Choice"]
