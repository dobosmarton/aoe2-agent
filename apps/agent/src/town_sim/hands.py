"""Carries the agent's orders out in the simulated world.

Each order does what its handler in the executor does, without the mouse and the screen:
the world takes the price and does the work, and the action ledger gets the same notes, by
the same functions. The ledger then learns from the resource bar what came of it, as in a
game. An order can also fail, about as often as it did in the recorded games.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

from .. import executor
from ..executor import ActionResult
from ..players import MINE_KINDS
from ..policy.army import ArmyReading
from ..policy.candidates import new_mine, training_batch
from ..policy.catalog import BUILDINGS, BY_ID, RESEARCH, TRADE_LOT, UNITS
from ..policy.civilization import UniqueUnit
from ..policy.home_guard import soldiers_to_keep
from ..policy.shut_in import IdleVillager
from ..policy.traits import DEFENSIVE_BUILDINGS, NEEDS_TARGET, PLACES_INSIDE, WORKER_HOME
from ..policy.upkeep import WORTH_REPAIR
from ..worksites import Worksite
from .eyes import place_at
from .war import Squad, split_guard, without_siege

if TYPE_CHECKING:
    from ..entity_utils import ResourceKind
    from ..executor import ActionLedger
    from ..players import DarkPlace, EnemyColor, MapPlace, MineKind
    from ..policy.catalog import ActionSpec
    from ..policy.shut_in import Work
    from ..policy.state import PolicyState
    from .town import Building, MineState
    from .world import World

# How often an order worked in the game of 2026-12-28, for those that often did not.
_WORKED: Mapping[str, float] = MappingProxyType(
    {
        "build_farm": 0.6,
        "build_house": 0.85,
        "build_mining_camp": 0.7,
        "build_siege_workshop": 0.5,
        "build_castle": 0.6,
        "build_town_center": 0.9,
        "assign_gold": 0.8,
        "assign_stone": 0.8,
        "assign_food": 0.86,
        "reassign": 0.35,
        "defend_base": 0.9,
        "gather_army": 0.86,
        "scout": 0.6,
        "search_enemy": 0.6,
        "repair": 0.9,
        "aim_siege": 0.5,
    }
)
# How long each unit and each age takes at its building, in game seconds. The catalog has
# the times of the other researches and of the buildings.
_SECONDS: Mapping[str, float] = MappingProxyType(
    {
        "villager": 25.0,
        "militia": 21.0,
        "spearman": 22.0,
        "archer": 35.0,
        "skirmisher": 22.0,
        "scout_cavalry": 30.0,
        "knight": 30.0,
        "unique_unit": 16.0,
        "battering_ram": 36.0,
        "mangonel": 46.0,
        "scorpion": 30.0,
        "trebuchet": 50.0,
        "petard": 25.0,
        "feudal_age": 130.0,
        "castle_age": 160.0,
        "imperial_age": 190.0,
    }
)
# The game orders at most this many units at once.
_LARGEST_SELECTION = 60
# What the market gives for a lot at the start, how far each trade moves the price, and
# how far it can fall.
_SELL_SHARE = 0.7
_BUY_SHARE = 1.3
_PRICE_STEP = 0.03
_LOWEST_PRICE = 0.2
# A mine this close to the place of a camp is the one it serves.
_MINE_OF_CAMP = 0.04
_NEXT_LOOK_SECONDS = 45.0
# Where the villager stands that buildings shut in, from the Town Center.
_GAP = (2.0, 1.0)
# Any civilization's castle trains one; this one stands for all of them.
_UNIQUE_UNIT = UniqueUnit(
    name="Huszar",
    description="Unique Cavalry. Strong vs. Siege Weapons. Weak vs. Spearman-line",
    cost=(("food", 80), ("gold", 10)),
    elite_cost=(("food", 800), ("gold", 600)),
)

_Order = Mapping[str, object]


def _failed(reason: str) -> ActionResult:
    return ActionResult(False, reason)


@dataclass(slots=True)
class Hands:
    world: World
    ledger: ActionLedger
    clumsiness: float
    lost_builders: float
    now: Callable[[], float]
    # How dear each resource is at the market, against the start of the game.
    prices: dict[str, float] = field(default_factory=dict)
    # The last order a villager took that is shut in.
    _vain_work: Work | None = None

    def carry_out(self, order: _Order, state: PolicyState) -> ActionResult:
        """Do one order the policy gave for `state`."""
        kind = str(order["type"])
        handler = _HANDLERS.get(kind)
        if handler is None:
            raise ValueError(f"the simulator has no hands for {kind!r}")
        return handler(self, order, state)

    def _slips(self, action: str) -> bool:
        """Whether the order fails for a reason of its own: a spot that isn't free, a
        villager no click reaches."""
        return self.world.rng.random() < (1 - _WORKED.get(action, 1.0)) * self.clumsiness

    # ── Purchases ─────────────────────────────────────────────────────────

    def build(self, order: _Order, state: PolicyState) -> ActionResult:
        menu, key = str(order["menu"]), str(order["building_key"])
        spec = BUILDINGS[(menu, key)]
        building = spec.subject
        self.ledger.building_at = self._map_place(order, building, state)
        if self._slips(spec.id) or (building == "farm" and not self.world.town.farms_fit):
            return _failed(f"no free ground for the {building} in view")
        if not self._has_room(self.ledger.building_at):
            executor._note_no_room()
            return _failed(f"no free ground for the {building} at the mine")
        pending = executor._note_pending_placement(key, menu=menu, point=self._any_point())
        if pending is None:
            return _failed("no resource baseline")
        self.ledger.note_economic_input()
        if not self.world.town.pay(self._cost(spec)):
            return ActionResult(True, "clicked")
        founded = self._found(building, spec.seconds)
        if founded is not None:
            self._lose_the_builder(founded)
            founded.operation = pending.operation_id
            founded.mine = self._mine_near(self.ledger.building_at)
        return ActionResult(True, "clicked")

    def _found(self, building: str, seconds: float) -> Building | None:
        """Start a building; nobody comes to it when the builder is one that is shut in."""
        if self._order_shut_in_villager("building"):
            return self.world.town.found_unmanned(building, seconds)
        return self.world.town.found(building, seconds)

    def _lose_the_builder(self, founded: Building) -> None:
        """Leave some of the buildings at the edge of the base without their builder."""
        at_the_edge = founded.kind in DEFENSIVE_BUILDINGS and self.ledger.building_at is not None
        if not at_the_edge or self.world.rng.random() >= self.lost_builders:
            return
        self.world.town.idle += founded.builders
        founded.builders = 0
        founded.out_of_sight = True

    def _map_place(self, order: _Order, building: str, state: PolicyState) -> MapPlace | None:
        """The mine a camp is for, or the side of the base a building that shoots guards."""
        wanted: MineKind | None = next(
            (kind for kind in MINE_KINDS if kind == order.get("mine_kind")), None
        )
        mine = None if wanted is None else new_mine(wanted, state)
        site = mine or executor._side_to_guard(building, f"build_{building}")
        return None if site is None else site.place

    def _mine_near(self, place: MapPlace | None) -> MineState | None:
        """The mine at `place`; without a place, the nearest one to the base without a camp."""
        town = self.world.town
        around = town.place if place is None else place
        reach = math.inf if place is None else _MINE_OF_CAMP
        near = [mine for mine in town.mines if math.dist(mine.place, around) <= reach]
        free = [mine for mine in near if not mine.camp and not mine.hidden]
        return min(free, key=lambda mine: math.dist(mine.place, around), default=None)

    def _has_room(self, place: MapPlace | None) -> bool:
        """Whether a camp finds free ground at the mine at `place`, if one is there."""
        return place is None or all(
            mine.room
            for mine in self.world.town.mines
            if math.dist(mine.place, place) <= _MINE_OF_CAMP
        )

    def _any_point(self) -> tuple[int, int]:
        """A point in the view of the base; where exactly doesn't matter here."""
        return (self.world.rng.randint(1, 900), self.world.rng.randint(1, 900))

    def _cost(self, spec: ActionSpec) -> dict[ResourceKind, int]:
        return dict(self.ledger.civilization.cost_of(spec))

    def research(self, order: _Order, _state: PolicyState) -> ActionResult:
        name = str(order["tech"])
        spec = RESEARCH[name]
        if failure := self._select(spec.producer):
            return failure
        if executor._note_pending_research(name, executor._TECHS[name]) is None:
            return _failed("no resource baseline")
        self.ledger.note_economic_input()
        if self.world.town.pay(self._cost(spec)):
            self.world.town.enqueue(name, spec.producer, _SECONDS.get(name, spec.seconds))
        return ActionResult(True, "pressed")

    def queue_villager(self, _order: _Order, state: PolicyState) -> ActionResult:
        return self._train("villager", state)

    def train_unit(self, order: _Order, state: PolicyState) -> ActionResult:
        return self._train(str(order["unit"]), state)

    def _train(self, unit: str, state: PolicyState) -> ActionResult:
        spec = UNITS[unit]
        if failure := self._select(spec.producer):
            return failure
        orders = executor._note_training_orders(unit, training_batch(spec, state))
        if not orders:
            return _failed("no resource baseline")
        for _ in orders:
            self.ledger.note_economic_input()
            if self.world.town.pay(self._cost(spec)):
                self.world.town.enqueue(unit, spec.producer, _SECONDS[unit])
        return ActionResult(True, f"{len(orders)} ordered")

    def trade(self, order: _Order, _state: PolicyState) -> ActionResult:
        spec = BY_ID[str(order["trade"])]
        if failure := self._select(spec.producer):
            return failure
        lots = cast("int", order.get("lots", 1))
        paid = [self._trade_lot(spec) for _ in range(lots)]
        return ActionResult(True, "traded") if any(paid) else _failed("nothing was spent")

    def _trade_lot(self, spec: ActionSpec) -> bool:
        ((paid_with, _),) = spec.cost
        self.ledger.note_economic_input()
        buys = paid_with == "gold"
        traded = spec.subject if buys else paid_with
        price = self.prices.setdefault(traded, 1.0)
        gold = round(TRADE_LOT * price * (_BUY_SHARE if buys else _SELL_SHARE))
        self.prices[traded] = max(price + (_PRICE_STEP if buys else -_PRICE_STEP), _LOWEST_PRICE)
        if not self.world.town.pay({paid_with: gold if buys else TRADE_LOT}):
            return False
        bought = cast("ResourceKind", spec.subject)
        brought = TRADE_LOT if buys else gold
        self.world.town.bank[bought] += brought
        self.world.town.gathered[bought] += brought
        return True

    # ── Villagers ─────────────────────────────────────────────────────────

    def assign_idle(self, order: _Order, _state: PolicyState) -> ActionResult:
        kind = cast("ResourceKind", order["resource"])
        action = f"assign_{kind}"
        self.ledger.note_view_key()
        if self._order_shut_in_villager(kind):
            return ActionResult(True, "sent")
        if self._slips(action) or not self._takes_order(kind):
            self._note_empty_mine(kind)
            return executor._nothing_to_gather(kind)
        if order.get("villagers") == "all":
            while self.world.town.send_idle(kind):
                pass
        executor._note_gather_order("", kind, None)
        self.ledger.note_input()
        return ActionResult(True, "sent")

    def _takes_order(self, kind: ResourceKind) -> bool:
        """Send an idle villager to `kind`; whether the order works. What only looks like a
        farm takes it too, but the villager stands idle there."""
        town = self.world.town
        at_false_farm = kind == "food" and town.free > 0 and town.false_farms > 0
        return town.send_idle(kind) or at_false_farm

    def _order_shut_in_villager(self, work: Work) -> bool:
        """Give an order to a villager that is shut in, if the key for idle villagers
        selects one; whether it did. The agent passes those it knows."""
        town, watch = self.world.town, self.ledger.shut_in
        if not town.shut_in or self.world.rng.random() >= town.shut_in / town.idle:
            return False
        watch.note_selected(IdleVillager(_GAP, self._vain_work), self.now())
        if watch.is_shut_in(_GAP, self.now()):
            return False
        watch.note_order(work, self.now())
        self._vain_work = work
        return True

    def _note_empty_mine(self, kind: ResourceKind) -> None:
        mine = executor._mine_worked(kind)
        if mine is not None and self._mined_out(mine.place):
            executor._note_vain_look(mine)

    def _mined_out(self, place: MapPlace) -> bool:
        near = (m for m in self.world.town.mines if math.dist(m.place, place) <= _MINE_OF_CAMP)
        return all(mine.amount <= 0 for mine in near)

    def reassign(self, order: _Order, _state: PolicyState) -> ActionResult:
        source = cast("ResourceKind", order["source"])
        kind = cast("ResourceKind", order["resource"])
        if self.ledger.pending_assignment is not None:
            return _failed("the last gathering order is not settled yet")
        if self._slips("reassign") or not self.world.town.release(source):
            return _failed(f"no {source} worker a click can reach in view")
        if not self.world.town.send_idle(kind):
            self.world.town.send_idle(source)
            return _failed(f"no {kind} target in view")
        executor._note_gather_order("", kind, source)
        self.ledger.note_input()
        return ActionResult(True, "moved")

    def shelter_villagers(self, _order: _Order, _state: PolicyState) -> ActionResult:
        if failure := self._select(WORKER_HOME):
            return failure
        town = self.world.town
        town.hide(sum(town.count(kind) * places for kind, places in PLACES_INSIDE.items()))
        self.ledger.shelter.note_bell(self.now())
        return ActionResult(True, "the villagers hide")

    def call_villagers_back(self, _order: _Order, _state: PolicyState) -> ActionResult:
        self.world.town.come_out()
        self.ledger.shelter.note_call_back()
        return ActionResult(True, "the villagers go back to work")

    def repair(self, _order: _Order, _state: PolicyState) -> ActionResult:
        job = self.ledger.next_repair(self.now())
        if job is None:
            return _failed("no building to look at")
        if failure := self._select(job.building):
            return failure
        standing = [
            each for each in self.world.town.buildings if each.kind == job.building and each.stands
        ]
        passed = self.ledger.upkeep.buildings_to_pass(job.building, len(standing))
        building = standing[passed]
        self.ledger.note_selected_life(building.life, self.now())
        if building.life >= WORTH_REPAIR:
            self.ledger.upkeep.note_in_order(job.building)
            return ActionResult(True, "in order")
        self.ledger.upkeep.note_try(job.building, self.now())
        if building.has_repairer:
            return ActionResult(True, "somebody repairs it already")
        if self._slips("repair") or not self.world.town.call_villager():
            return _failed(f"no villager a click can reach near the {job.building}")
        building.has_repairer = True
        return ActionResult(True, "a villager repairs it")

    def finish_building(self, _order: _Order, _state: PolicyState) -> ActionResult:
        site = self.ledger.worksites.next_due(self.now())
        if site is None:
            return _failed("no building to look at")
        self.ledger.worksites.note_look(site, self.now() + _NEXT_LOOK_SECONDS)
        self.ledger.note_view_key()
        building = self._placed_by(site.operation_id)
        if building is None:
            return _failed(f"the {site.building} is not there")
        if building.stands:
            executor._note_site_finished(site)
            return ActionResult(True, "it stands")
        if building.out_of_sight:
            return self._send_crew_unseen(site, building)
        sent = self.world.town.call_villagers(executor._crew_missing(site, building.built))
        if not sent:
            return _failed("no villager a click can reach")
        building.builders += sent
        executor._note_crew_sent(site, sent, building.built)
        return ActionResult(True, f"{sent} more villagers complete it")

    def _send_crew_unseen(self, site: Worksite, building: Building) -> ActionResult:
        """Send villagers to a place where a click selects nothing: they see it once there."""
        if not executor._stands_unseen(site):
            return _failed(f"a click selects no {site.building}")
        sent = self.world.town.call_villagers(executor._crew_missing(site, building.built))
        building.builders += sent
        building.out_of_sight = sent == 0
        return ActionResult(sent > 0, f"{sent} villagers go to the {site.building}")

    def _placed_by(self, operation: int) -> Building | None:
        return next((b for b in self.world.town.buildings if b.operation == operation), None)

    # ── Soldiers ──────────────────────────────────────────────────────────

    def read_army(self, _order: _Order, _state: PolicyState) -> ActionResult:
        idle = sum(squad.size for squad in self.world.idle_squads())
        self.ledger.army = ArmyReading(idle > 0, self.now(), min(idle, _LARGEST_SELECTION))
        return ActionResult(True, f"{idle} soldiers are idle")

    def attack_army(self, order: _Order, state: PolicyState) -> ActionResult:
        color = cast("EnemyColor", order["color"])
        target = executor._attack_target(color)
        if isinstance(target, ActionResult):
            return target
        attackers = self.world.army if state.whole_army_free else self.world.idle_squads()
        guard, leaving = self._leave_guard(attackers, soldiers_to_keep(state))
        sent = self._send(leaving, self.world.neighbour(color).place)
        self.world.siege_aimed = False
        if sent:
            self.world.note_attack(color, sent)
        orders = replace(_orders(sent), kept=sum(squad.size for squad in guard))
        return executor._settle_attack(color, target, orders)

    def _leave_guard(self, attackers: list[Squad], guard: int) -> tuple[list[Squad], list[Squad]]:
        """Split `attackers` into the soldiers that stay at home and those that leave."""
        busy = [squad for squad in self.world.army if squad not in attackers]
        staying, leaving = split_guard(attackers, guard)
        self.world.army = [*busy, *staying, *leaving]
        return staying, leaving

    def defend_base(self, _order: _Order, state: PolicyState) -> ActionResult:
        target = self.ledger.base_watch.posture.intruder
        if target is None:
            return _failed("no enemy moved near the base in the last readings")
        if self._slips("defend_base"):
            return _failed("the soldiers did not take the order")
        self._leave_siege_behind()
        point = executor._defence_point(target)
        if state.full_defence_due:
            everyone = self._send(_fighters(self.world.army), place_at(point))
            return executor._settle_defence(point, _orders(everyone), _orders(0))
        idle = self._send(_fighters(self.world.idle_squads()), place_at(point))
        return executor._settle_defence(point, _orders(0), _orders(idle))

    def _leave_siege_behind(self) -> None:
        self.world.army = [part for squad in self.world.army for part in without_siege(squad)]

    def gather_army(self, _order: _Order, state: PolicyState) -> ActionResult:
        groups = () if self.ledger.minimap is None else self.ledger.minimap.groups
        point = executor.meeting_point(groups)
        if point is None:
            return _failed("no base or no enemy on the minimap to choose a place by")
        if self._slips("gather_army"):
            return _failed("the soldiers did not take the order")
        sent = self._send(self.world.idle_squads(), place_at(point))
        return executor._settle_gathering(point, _orders(sent), comes_home=state.army_rests_away)

    def scout(self, _order: _Order, _state: PolicyState) -> ActionResult:
        return self._send_scout("scout", self.ledger.base_watch.dark_places())

    def search_enemy(self, _order: _Order, _state: PolicyState) -> ActionResult:
        return self._send_scout("search_enemy", self.ledger.base_watch.search_places())

    def _send_scout(self, action: str, places: tuple[DarkPlace, ...]) -> ActionResult:
        target = next(iter(places), None)
        squads = [squad for squad in self.world.idle_squads() if without_siege(squad)[0].size]
        self.ledger.note_selection_input()
        if target is None or not squads or self._slips(action):
            return _failed("no idle soldier to send")
        unit = next(iter(without_siege(squads[0])[0].units))
        squads[0].units -= Counter({unit: 1})
        scout = replace(squads[0], units=Counter({unit: 1}), wounds=0.0)
        scout.march(target.place)
        self.world.army.append(scout)
        self.ledger.base_watch.scouts.note_sent(target.place, self.now())
        return ActionResult(True, "one soldier sent")

    def aim_siege(self, _order: _Order, _state: PolicyState) -> ActionResult:
        order = self.ledger.last_attack
        if order is None:
            return _failed("no enemy the army was sent to")
        self.ledger.siege.note_try(self.now())
        place = self.world.neighbour(order.color).place
        there = any(
            squad.units.keys() & NEEDS_TARGET for squad in self.world.army if squad.is_at(place)
        )
        if not there or self._slips("aim_siege"):
            return _failed("no siege unit in view at the enemy")
        self.ledger.siege.worked = self.world.siege_aimed = True
        return ActionResult(True, "a siege unit attacks a building")

    def _send(self, squads: list[Squad], place: MapPlace) -> int:
        """Order `squads` to `place`; how many soldiers go."""
        self.ledger.note_selection_input()
        for squad in squads:
            squad.march(place)
        return sum(squad.size for squad in squads)

    def read_unique_unit(self, _order: _Order, _state: PolicyState) -> ActionResult:
        if failure := self._select("castle"):
            return failure
        self.ledger.civilization = self.ledger.civilization.with_unique_unit(_UNIQUE_UNIT)
        return ActionResult(True, "read")

    # ── The "go to" keys ──────────────────────────────────────────────────

    def _select(self, building: str) -> ActionResult | None:
        """Press the key of `building`: the failure when none stands, and either way
        evidence for the ledger."""
        self.ledger.note_view_key()
        stands = self.world.town.count(building) > 0
        self.ledger.selected_unit = building if stands else "villager"
        self.ledger.selected_at_revision = self.ledger.input_revision
        rejection = executor._check_building_selected(building)
        return None if rejection is None else _failed(rejection)


def notice_finished(ledger: ActionLedger, building: Building, now: float) -> None:
    """Tell the ledger that a building stands, as a view of it does. Houses are left out:
    the ledger knows them by the room they add."""
    if building.kind == "house":
        return
    unpaid = [p for p in ledger.pending_placements if p.operation_id == building.operation]
    for pending in unpaid:
        ledger.pending_placements.remove(pending)
        executor._confirm_placement(pending)
    if not unpaid and BY_ID[f"build_{building.kind}"].counted:
        executor._note_site_finished(Worksite(building.operation, building.kind, (0, 0), now))


def _fighters(squads: list[Squad]) -> list[Squad]:
    """The squads without siege units."""
    return [squad for squad in squads if not without_siege(squad)[1].size]


def _orders(soldiers: int) -> executor._ArmyOrders:
    return executor._ArmyOrders(math.ceil(soldiers / _LARGEST_SELECTION), soldiers)


_HANDLERS: Mapping[str, Callable[[Hands, _Order, PolicyState], ActionResult]] = MappingProxyType(
    {
        "build": Hands.build,
        "research": Hands.research,
        "queue_villager": Hands.queue_villager,
        "train_unit": Hands.train_unit,
        "trade": Hands.trade,
        "assign_idle": Hands.assign_idle,
        "reassign": Hands.reassign,
        "shelter_villagers": Hands.shelter_villagers,
        "call_villagers_back": Hands.call_villagers_back,
        "repair": Hands.repair,
        "finish_building": Hands.finish_building,
        "read_army": Hands.read_army,
        "attack_army": Hands.attack_army,
        "defend_base": Hands.defend_base,
        "gather_army": Hands.gather_army,
        "scout": Hands.scout,
        "search_enemy": Hands.search_enemy,
        "aim_siege": Hands.aim_siege,
        "read_unique_unit": Hands.read_unique_unit,
    }
)

__all__ = ["Hands", "notice_finished"]
