# Actions and execution

A decision is only a name, such as "build a house". This page covers what turns it into mouse and keyboard input, and how the agent finds out whether it worked. The act loop and the LLM executor share one path: check that the action is possible, find its target on a fresh view, send the input, then watch the game for the result.

## In short

- A model names an action and never types a purchase itself: the handler checks feasibility again [right before the key that spends](#checks-before-a-spending-key).
- A click is refused when the view it was aimed from is too old, or the camera or target changed since; see [how a click finds its target](#how-a-click-finds-its-target).
- The game's own red or clear preview picks the [building spot](#building-placement), because the detector misses bushes, snowy trees and the edges of what it boxes.
- A keypress is not proof: a purchase stays pending in the [action ledger](#action-ledger-and-reconciliation) until the HUD shows the cost leaving.
- Failed actions are held back, and three failures in a row [wake the LLM executor](#how-failures-feed-recovery).

## Action types

There are 26 action types.

| Type | Fields | What the handler does |
|---|---|---|
| `build` | `menu`, `building_key`, `mine_kind` | Selects a builder, opens the menu, places, presses `h` |
| `research` | `tech` | Goes to the building, verifies the selection, presses the research key |
| `queue_villager` | none | `h`, verifies the Town Center, `q` up to 5 times |
| `train_unit` | `unit` (12 units) | Goes to the building, verifies the selection, presses the unit key up to 10 times |
| `assign_idle` | `resource`, `villagers` (`one` or `all`) | Sends an idle villager to a resource, or all of them with one order |
| `reassign` | `source`, `resource` | Moves a working villager from one resource to another |
| `attack_army` | `color` | Sends the army to that enemy's town on the minimap: all of it, or the idle soldiers while the others are needed |
| `defend_base` | none | Sends soldiers to the enemies in the base, or to its edge against a stronger group outside: the idle ones, or all of them while the base is in danger |
| `gather_army` | none | Sends idle soldiers to the meeting point beside the base |
| `scout` | none | Sends one idle soldier to the nearest unseen part of the map near the base |
| `search_enemy` | none | Sends one idle soldier to the largest unseen part of the whole map |
| `repair` | none | Looks at the building most in need of it, and sends a villager if it is damaged |
| `finish_building` | none | Looks at a paid building nobody saw finished, and sends the villagers it needs |
| `aim_siege` | none | Orders a siege unit at the enemy the army was sent to to attack a building there |
| `shelter_villagers` | none | Rings the town bell, so that the villagers hide inside buildings |
| `call_villagers_back` | none | Sends the villagers inside buildings back to work |
| `trade` | `trade`, `lots` | Goes to the market and presses the sell or buy key up to 5 times |
| `read_unique_unit`, `read_army` | none | Reads a fact from the game; see [army attacks and readings](#army-attacks-and-readings) |
| `click`, `right_click` | x/y, `target_id` or `target_class` | Left click, or a unit order with the profile's command button |
| `press` | `key`, `modifiers`, `rescan`, `selection_only` | Key or chord; optionally waits for a fresh view |
| `drag`, `scroll`, `wait`, `detect` | coordinates, clicks, `ms`, none | Raw input, a delay, or a wait for a fresh frame |

One `train_unit` order queues at most 5 units (`TRAINING_BATCH_LIMIT`), or up to 10 for each building of the kind when half of the bank pays for twice as many (`LARGE_TRAINING_BATCH`), and spends at most half of the uncommitted bank (`TRAINING_BANK_SHARE`), so it does not empty what an age advance or a building is being saved for. It always queues at least one. When several buildings of the kind stand, Ctrl+Shift+ the letter of the "go to" key selects them all after the check, and the game spreads the order over them. The screen is read again after that key, because an order counts only against a reading taken after the last key. Without an answer from the game the order stays with the one building.

Where several buildings of a kind stand, technologies take turns between them: the "go to" key is pressed once more for each building to pass. The Town Center is left out, because it also trains villagers.

`press` refuses `escape`, `esc`, `f10` and `f3`, which open the game menu or pause. An action that fails validation is dropped silently.

## Tools the LLM executor can call

The executor has 14 tools. The building, research and unit options in their descriptions are generated from the action catalog.

| Tool | Runs as |
|---|---|
| `click`, `right_click`, `drag`, `wait`, `scroll`, `detect` | The action of the same type |
| `press` | `press`, limited to [navigation keys](llm-providers.md#executor-provider) |
| `build`, `research`, `queue_villager`, `train_unit`, `assign_idle` | The action of the same type, with the same checks as the act loop |
| `send_villager`, `send_all_idle` | `assign_idle` for the resource kind of `target_class`. Both assign one villager; an unknown class is refused |

A recovery turn gets only `build`, `research`, `queue_villager`, `train_unit`, `assign_idle` and `wait`.

## How an action runs

A batch runs in order and stops at the first failure. Every action returns success or a reason, and an exception counts as a failure. After each one the cursor moves back to the window centre, because a cursor near the edge scrolls the camera.

## Checks before a spending key

The handler asks the same question as the [catalog](decision-loops.md#the-feasible-action-catalog) again: is this action possible right now? It also refuses what is already pending, paid or held back after a failure. The refusal says what is missing (`policy/block_reasons.py`), as in "refused: no archery range stands", so that the model can serve that first. Two more rules protect the key itself:

- **A baseline.** The cost can only be checked against a HUD reading taken after the last spending input. Without one the action fails with "no resource baseline".
- **The right selection.** The selected unit must match, and must have been read after the go-to key. Otherwise a go-to key that selected nothing would send the next key into the wrong panel.

## How a click finds its target

A point action becomes frame pixels, or is refused:

| Rule | Limit |
|---|---|
| Age of the detected boxes | 1.5 s. For a building, resource, herdable animal or placement, 4.0 s if the camera has not moved |
| Camera | A camera key or rescan invalidates the view until a fresh frame arrives |
| `target_id` | Refused if the input or camera revision, capture, class or centre changed since it was bound, or if only track history supports the class |
| Click point | A point of the target's box that no other object covers; refused under a HUD panel |
| Literal x/y | Refused after a camera-moving press in the same batch, since it is stale, and at `(0, 0)`, which is a placeholder |

A villager is clicked at 35% of its box height, on the body above any animal at its feet. When the handler picks the villager itself, it needs confidence 0.65 or higher and prefers one with a clear click point, then one that gathers nothing the agent is short of, then one standing still, then the nearest to the place that needs it, then the most confident. Standing still matters because a villager walks on between the view and the click. In a game that macOS slowed down, that took about 0.8 s, and 21 of the first 31 clicks at villagers hit grass. Builders at the agent's own unfinished foundations are left alone. So is a villager the panel calls `builder` after the click: it is on the way to another building.

## Building placement

The builder is an idle villager (`.`), or a detected villager when none is idle or the key selects nobody. A click on a villager can miss, because the villager walks on, and a view can be older than 1.5 s once it is read. Then the handler takes a new view and clicks another villager, 3 at most, and as many again at the Town Center. `finish_building` and `repair` select their villager in the same way, without the look at the Town Center. The event `villager_click_missed` says what a click selected instead.

An idle villager can stand in a gap between buildings. It takes every order, goes nowhere, and is the first one the key selects again. The panel gives it away: it names a villager by its last order. A villager that is idle at the same place, within 2 tiles and 30 s, under the name of the order it just got, didn't get away. It must have had 3 s to leave since its first order there: sooner than that, it is still selected. After 2 such orders to the same villager the place counts as shut for 3 minutes (`apps/agent/src/policy/shut_in.py`). The second order finds it under the name that the first one gave it. Without that check, shepherds without work beside the Town Center passed for the new villagers that had just left from there. Until then the agent presses the key again, 3 times at most, and takes a villager in view when every idle one is shut in. It also leaves that villager out of the number of idle ones, so no order is spent on it. The event is `shut_in_villager_passed`.

 After the menu and building keys, the handler lists the spots worth trying:

| Building | Candidate spots |
|---|---|
| Lumber camp, mining camp, and a mill when berries are in view | Rings 150, 210 and 270 px around the resource. A camp keeps 7 tiles from every other camp of its kind, and trees or mines within 7 tiles of one are left out |
| Castle, tower | Free ground in the view of the side the attacks come from. The spot with the most workplaces (farms, mills, camps, Town Centers) within 8 tiles comes first, because that is how far the building shoots. Of equal spots, the one nearest the middle of the view comes first |
| Everything else | Free ground anywhere in view: explored, clear of detected objects and HUD panels, not refused lately. The spot nearest the Town Center comes first, then others at least one building width apart. Ground within 6.5 tiles of a mill or Town Center comes last, because farms belong there |
| Farm | Free ground within 6.5 tiles of a mill or Town Center in view, and nowhere else. Farms are flat, so their slanted ground is compared, not the boxes around it |
| Every mill after the first | Free ground 8 to 24 tiles from the nearest mill or Town Center in view. Mills placed earlier count too, because a mill between houses is often not detected. The same is true for camps |
| Everything else, when nothing in view is free | Rings 280 to 640 px around the Town Center |

A farm, and each mill after the first, looks for its place at the base when the view shows no mill or Town Center, or when the builder is an idle villager, who can stand anywhere. A camp for a mine on the minimap always looks at that mine first. Before the view is detected for the placement, the cursor goes to the selection panel. Anywhere else the game draws the building on the cursor, and in the middle of the view that picture covers the mine, so the detector finds nothing to gather. If the view shows nothing to gather, no camp is placed. If no spot at the mine takes the camp, the mine has no room. After 2 such looks the mine counts as empty, and the next mine gets the camp. If the view shows a camp there already, the mine is noted as served and nothing is built.

A castle or a tower looks at its side of the base first (see [perception](perception.md#minimap)). Without attacks, a castle goes towards the nearest enemy. After 2 failures in a row on one side, the building takes a place at the base.

Every building but a house, a farm or one beside its resource also goes to the base when nobody could find it again. The agent can bring back 2 views: the one that a click on the minimap showed, and the one with the Town Center in the middle, which its key shows. In 6 games 19 looks at a building failed because its place was in neither. In the ninth game against the Moderate AI that was the first market, and the Castle Age came 3 minutes later.

The frame then puts the spots in order (`ground_look.py`). Smooth ground comes first and ground with strong edges comes last, because fields, bushes and rocks have edges. Water is left out. In one game a farm was accepted on smooth ground 10 of 11 times, and 107 of 130 refused spots were rough. Before this, the first hovers often went to fields the detector had missed.

Spacing the spots out means each hover tests a different place. A building's size comes from the detected Town Center, which is 4 tiles wide: 2 tiles for a house, mill or camp, 4 for a market, university, siege workshop or castle, 1 for a tower, 3 for the rest.

The game then decides. With the building on the cursor, the handler hovers up to 8 spots, captures a frame 0.15 s after each move, and clicks the first spot whose preview is drawn and not red.

```mermaid
flowchart TB
    S["Building on the cursor"] --> H["Hover the next spot"]
    H --> D{"Preview drawn and not red?"}
    D -->|yes| C["Click, then press h"]
    D -->|no, spots left| H
    D -->|no spot left| F["Fail, press h, wait 5 s"]
```

The hover frame is compared with one taken while the cursor rested on the selection panel. The thresholds were measured in live Mac games:

| Preview | Buildings | Refused when the red share rises by | Counts as drawn when this share of pixels changes |
|---|---|---|---|
| `SPRITE` | All but the farm | 0.001 | 0.08 |
| `OUTLINE` | Farm | 0.001 | not checked: an outline changes too few pixels |

Ground the game refused is remembered as an offset from the Town Center, and the agent keeps 100 px away from it for 300 s. A placement that fails before its click ("no `<building>` on the cursor" or "no valid ground in view") does not count toward suppressing the class. The closing `h` runs after a failure too, so no building is left on the cursor for the next click.

## Army attacks and readings

`attack_army` works without moving the camera, and checks the command grid's icons after each step:

1. Refuse if the minimap was last read more than 10 s ago, or shows no group of that colour.
2. While the army is at home and no enemy is near the base, or only [a few](decision-loops.md#needs-and-the-ways-to-serve-them), Shift+`,` selects up to 60 soldiers, also those that have an order. Otherwise, and for the soldiers that are left, Ctrl+`,` selects up to 60 idle ones. The Patrol icon proves that some are selected.
3. `R` arms attack-move. The cancel icon proves that it waits for a target.
4. A click on the minimap gives the order. The Stop icon proves it. If it does not appear, the handler clicks cancel, never Escape.
5. Repeat while more soldiers are idle than the guard needs, up to 4 selections. Without the first selection of the whole army nobody goes: in one game about 50 of 77 soldiers stood in a river, never counted as idle, and the 19 others went alone.

The ledger records the attack as `confirmed` when the order is given; it does not track the outcome of the fight. Later minimap readings show how much of the enemy is left.

`defend_base` and `gather_army` give their orders the same way, to another point. Against ships, and against a group outside the base, `defend_base` sends the soldiers to the edge of the base on the way to them: most soldiers can't reach a ship, and those that walk into the water stay there. `scout` and `search_enemy` select one soldier with `,` alone, which moves the camera to it, so they end with `h`. They look at up to 4 idle soldiers for one that is no siege unit.

**An army that is away.** An attack order notes that the army left, and how many soldiers the selections held. Only those it left behind and those bought after that count as the guard of the base. The army counts as home again 60 s after such an order, or after a `gather_army` order for an army that rests away.

**Every soldier defends.** While the base is in danger or needs the army back, `defend_base` selects all soldiers with Shift+`,`, also those that fight, and then the idle ones. It does so every 30 s at most, and orders in between reach the idle ones only. The game does not call all soldiers idle that only stand around. In the game lost in the evening of 2026-12-31 the army stood behind a forest beside the town for 3 minutes, each order found 0 to 3 idle soldiers of about 30, and 33 of 60 villagers died. The event `base_defence_ordered` says whether an order was for all of them (`everyone`).

**The guard stays at home.** Before an attack the agent takes the [guard of the base](decision-loops.md#needs-and-the-ways-to-serve-them) out of the selection: a Ctrl+click on a picture in the selection panel removes that one unit. It clicks the last pictures first, because the ones after a removed picture move up, and reads the panel again. If the number is wrong, the click is not tried again in that game and all soldiers go. Players describe this click, but no game of the agent has proven it yet. Events: `guard_stays`, `unit_click_failed`.

**Siege units stay out of the defence.** `army_panel.py` reads the pictures in the selection panel and knows 5 siege units by their picture. A Ctrl+Shift+click on such a picture takes all units of that kind out of the selection. If the click does not work, it is not tried again in that game.

Two actions only read the game. The [act loop](decision-loops.md#readings-the-agent-takes-itself) runs them when they are due, and a failed one is retried after 60 s.

| Action | Reads |
|---|---|
| `read_unique_unit` | The castle's unique unit, its price and its elite upgrade, from the help panel shown on hover. It clicks no button |
| `read_army` | Whether any soldier is idle, and how many, from the same Ctrl+`,` selection |

### Repair and siege units

`repair` presses the building's "go to" key and reads the life bar under its picture. With 90% or more nothing is repaired. Otherwise it selects a villager in view and right-clicks the building. Either way it then looks back at the base. Several buildings of a kind take turns, and a damaged one keeps its turn until it is repaired. A try that raised no life in 40 s is repeated, every second time with the repair key `E`, and meanwhile another damaged building gets its turn. After 3 such tries the building rests for 5 minutes. The event `repair_ordered` keeps the villager's new role from the panel.

`aim_siege` serves units that an attack-move leaves packed, such as trebuchets. From 75 s to 360 s after an attack order, and while that enemy's town shows on the minimap, it moves the view to that enemy, selects such a unit and right-clicks a building there. Until one of these orders works, only 2 such units are trained. The event is `siege_aimed`.

`finish_building` brings the place of the building into view, clicks it, and reads its name and life from the panel. A building that was placed in a view from the minimap, as each castle, tower, camp and Town Center is, gets that same view back with the same click. For the others the place is known from the Town Center they were built at. Each press of `h` shows another Town Center, so with several of them the agent looks at each one until the panel names the building.

With 97% or more the building counts as finished. Otherwise villagers get a right-click on the place, the nearest ones first, or ones from the Town Center when none is in view. The event is `building_resumed`, once for each villager. If fewer go than planned, `crew_incomplete` gives the reason. How many go depends on the work that is left (`crew_for` in `apps/agent/src/worksites.py`): one for each 40 s of it, 5 at most, and never more than a fifth of the villagers. With enough villagers, a castle gets 5 builders, a Town Center 3 and a tower 2. They don't wait for a look: the others follow as soon as the building is paid. By the rule of the game, *n* builders need 3 / (*n* + 2) of the time of one.

A click selects nothing where no own unit or building is near. So when no click selects a paid castle or tower, the crew goes to its place all the same, at each of the 3 looks. The event is `crew_sent_unseen`. A castle or a tower that somebody saw before, and that no click selects now, is gone: no crew goes there. Any other building is given up after the 3 looks. While they go on, a castle or a tower that shows in view doesn't count as the paid one: only the panel at its place does.

What live games have shown so far:

- **Looks at buildings work.** The agent reads the life of its buildings in most tries.
- **A repair was ordered once**, for a barracks at 12% of its life. No game has shown yet that the life then rises.
- **`finish_building` was weak.** In the game won on 2026-12-30 it found unfinished buildings, but 2 of its orders took a villager on the way to another building, and it never saw the castle or the towers. The view from the minimap, the check of the name and the crews came after that game, and no live game has proved them yet. In the game lost on 2026-12-31 the clicks at the first castle selected a Town Center and a stable, so it was given up, and later another building counted as that castle. The crew for a castle that no click selects came after that game.
- **`aim_siege` never worked.** Every order so far failed before the right-click, mostly because the army had no enemy to go to.

### Keys and live games

The key files of the game name every input the agent uses, and only a live game proves one. The games of 2026-12-29 proved these:

| Input | What it did |
|---|---|
| Shift+`,` | Selected all soldiers and called the army home 3 times |
| Shift+`.` | Selected all idle villagers: 13 went to work with one order |
| Ctrl+Shift+letter | Selected all buildings of a kind: several barracks trained at once |
| `B` at the Town Center | Rang the bell: 13 s later all 12 villagers had left their work. In a second game the gold miners stayed outside |
| `V` at the Town Center | Sent 9 of the 11 villagers inside back to work at once |
| `F` in the military menu | Placed the tower: 6 were completed in 3 games |

No game has shown Ctrl+Shift+click in the selection panel yet. That click and the first three inputs fall back to the older way when the panel does not show what it should. The bell keys and the tower key have no other way.

## Input on Windows and macOS

On Windows the agent focuses the game before each batch. On macOS it brings the game forward once at [startup](configuration.md#what-happens-at-startup) and never again, so switching to another app withholds all input.

| macOS behaviour | Why |
|---|---|
| Keys are remapped to the active keyboard layout | Each key must type what the game expects |
| Modifiers macOS reports as held are released before every key | A held modifier would change the key's meaning |
| Cmd+Q, Cmd+Tab, Ctrl+arrows, F11 and similar are refused | They quit, hide or leave the game |
| `scroll` is refused | The detector always sees one zoom |

To check a setup before a game, select a villager or the Town Center and run the preflight. It checks the window, HUD reading, profile and macOS permissions, clicks nothing, and exits non-zero when a blocking check fails.

```bash
uv run --package gameplay-agent python -m gameplay_agent.preflight --profile apps/agent/profiles/magyars_highland_4v4.macos.example.json
```

## Key bindings

`build` accepts only the menu keys below. The game has 2 build menus, `q` and `w`.

| Build menu | Keys |
|---|---|
| Economic, `q` | `q` house, `w` mill, `e` mining camp, `r` lumber camp, `a` farm, `s` blacksmith, `d` market, `f` monastery, `g` university, `z` Town Center |
| Military, `w` | `q` barracks, `w` archery range, `e` stable, `r` siege workshop, `f` tower, `c` castle |

| Building | Go to | Trains |
|---|---|---|
| Town Center | `h` | `q` villager. Also `z` age advance, `a` loom, `s` wheelbarrow, then hand cart |
| Barracks | Ctrl+B | `q` militia, `w` spearman |
| Archery range | Ctrl+A | `q` archer, `w` skirmisher |
| Stable | Ctrl+L | `q` scout cavalry, `w` knight |
| Siege workshop | Ctrl+K | `q` battering ram, `w` mangonel, `e` scorpion |
| Castle | Ctrl+V | `q` unique unit, `w` trebuchet, `e` petard |
| Mill, lumber camp, mining camp | Ctrl+I, Ctrl+Z, Ctrl+G | `q` for the gathering technology; at the mining camp `q` gold, `w` stone |
| Market | Ctrl+M | Sells 100: `d` food, `s` wood, `f` stone. Buys 100: `c` food, `x` wood, `v` stone |
| Blacksmith, university | Ctrl+S, Ctrl+U | Technologies only |

The upgrade keys are in the action catalog, and in the hotkey reference the LLM executor reads.

## Input lock and revisions

One lock lets a single loop type at a time. It is held for one batch or one tool call, never while a model thinks.

The ledger counts every input, and perception stamps each frame with the count. A decision made from a frame older than the last input is discarded, because the game may have changed since.

## Action ledger and reconciliation

The ledger records every purchase, order and attack of one game. A purchase moves through these statuses:

```mermaid
flowchart TB
    P["pending: input sent"] --> B["purchased: cost left the HUD"]
    B --> C["confirmed: result observed"]
    P --> F["failed: cost never left"]
    P --> U["uncertain: no proof in time"]
    B --> F2["failed: paid, never seen"]
```

A commitment interrupted before its input went out is `cancelled`. The cost of pending commitments is reserved, so two actions cannot spend the same wood.

Perception settles the ledger on every HUD reading. It compares the stock with the baseline from before the click and excludes spending already claimed by other commitments. Gathering income can hide part of a payment, so a fall somewhat short of the price still counts, by at most 25% of what is owed. A building's payment is judged only on the first 20 readings, since a later fall belongs to a later purchase.

| Commitment | Confirmed when | Fails or turns uncertain when |
|---|---|---|
| House | The population cap rises by 5 | As another building, but uncertain after 50 s, and failed if unseen 60 s after payment |
| Other building | A new entity of that class appears after its construction time plus 10 s for the walk | No fall in stock after 6 s and 3 readings: failed as refused, and the ground is remembered. Undecided after 30 s: uncertain, and failed 40 s later. Paid but unseen after 240 s, or after twice that construction time for a slow building such as a castle: failed. The clock starts again when a villager is sent to complete it |
| Technology | Never observed; stays `purchased` | At 30 s the largest fall between two readings decides: under half the price is failed and blocked for 50 s. With too few readings it is uncertain, then dropped 30 s later |
| Age advance | The HUD's age changes. A reading of the target age within 60 s is the label of the running research and is ignored | As a technology |
| Villager or unit | The villager count or population rises | Undecided after 30 s: uncertain, then dropped 15 s later |

- The next upgrade of a line is offered only once the research time of the one before it has passed since payment.
- Three missing payments in a row for one building class suppress that class for 50 s, but never a house while population is capped.
- Seeing a building does not make it count. A class seen in 3 or more frames without purchase evidence is reported to the executor as unverified, since it may belong to another player.
- An agent that joins a running game, for example after a restart, bought none of the buildings that stand. With more than 12 people at the first reading, `take_stock()` presses the "go to" key of each building once, and each one that the panel names counts. The event is `stock_taken`. A monastery has no such key, so it is not found this way.
- The number of each building comes from the purchases, and from the game itself. Ctrl+Shift with the "go to" letter selects all buildings of a kind, and the selection panel then shows one picture for each (`army_panel.py`). The agent counts them each time it orders a unit at all of them, and in `take_stock()`. The event is `building_count_corrected`. The detector does not count buildings: in one game it named other buildings so often that 1 market counted as 4.

## Gather orders

`assign_idle` presses `.`, verifies that a villager is selected, and sends it to a target in view: the one with the shortest way to a building that takes the resource in, and with none in view the one nearest to the screen centre. A villager walks to its first tree once, but to the camp with each load: on 68 views of the game of 2026-12-29 this rule brings the median way to the camp from 12.7 tiles to 8.4. For food, a free farm serves when nothing else is in view. One view cannot tell which farm is free, because farmers leave to bring the food away and other villagers walk past. So `policy/farm_watch.py` keeps the looks of the last 45 s at each farm, by its place from the Town Center. A farm (confidence 0.6 or more) is free after at least 4 looks over 15 s, with a villager on it in at most a quarter of them. A farm that a villager was sent to is not free for the next 30 s. And a farm is free only where a farmer was seen at work before in this game, on it or at most 3 tiles beside it. The detector can take other things for a farm: on 2026-12-31 it took bare trees in the snow for one from the first second on, and no real farm was built for 5 minutes. Farms side by side are often detected as one wide box, which counts as one farm. With 6 or more idle villagers and a source that has room for most of them, Shift+`.` selects them all for one order. The view is read again after that key, and only then the target is chosen: a target found before a key is refused. If none is in view, it looks at the place on the minimap, and `h` brings the camera back whatever it found. After that look the panel must still name a villager, but not for a crowd: the panel shows only pictures of several units, and until 2026-12-31 this check refused each order to a crowd that had to look elsewhere.

`reassign` clicks a villager standing by a `source` resource, and reads the selection panel, which names a working villager by its job ("Lumberjack"). Any other job gets no order. If no such villager is in view, the key of the camp for that resource shows one camp after another, 3 at most. If the new resource is not in view there, the villager is sent where a source is known, as an idle one is, and `h` brings the camera back. Until 2026-12-31 only the first view counted: food ran out beside 29 wood workers, and 22 orders to move one failed.

Only one gather order is pending at a time. It is confirmed when the HUD worker count for the resource rises and the villager left its old place: the `source` count or the idle reading fell. After 3 s without that evidence the order is `uncertain`, and the next villager gets its order. In 5 games 95% of the orders that worked showed it by then. One order in 6 never did, and with the 12 s of before, each of them kept up to 5 idle villagers waiting. The action is held back for 20 s only when neither number changed. With one of them changed, another villager took up or lost its work at the same moment.

## How failures feed recovery

- All three models see the last five failures. A `purchased` or `confirmed` outcome resets the streak, and an `uncertain` one does not count toward it.
- An action the act loop tried and failed is held for 5 s, then 10 s. From the third failure in a row it rests for 60 s, doubling up to 240 s, and [other ways to the same need](decision-loops.md#needs-and-the-ways-to-serve-them) go first. Before this, one refused action was chosen 208 times in a game. After the rest the action gets another try at its normal place. While only a success ended a rest, the camp for a new mine rested for 31 minutes, and the idle villagers all went to wood.
- Three failures in a row trigger a recovery turn of the LLM executor in the [deliberate loop](decision-loops.md#the-deliberate-loop).
- Each failed or uncertain outcome saves its screenshot to `logs/action_screenshots/action_<id>_<status>.jpg`.

## What the agent believes stands

Each time a "go to" key is pressed for a building, the selection that follows is evidence (`policy/beliefs.py`). The first wrong selection makes the building `doubtful`, a second one at least 10 s later makes it `lost`, and a right one makes it `standing` again. The event is `belief_changed`. A lost building leaves `buildings_confirmed`, so nothing is bought there and it can be built again. It returns when it is seen in view.

The ledger also counts each building that is built. A "go to" key reaches any building of its kind, so a loss shows only when the last one is gone, and until then the count can be too high.

## Game report

`just game-report logs/runs/<game>.jsonl` prints what went wrong in a game: idle villagers, missing houses, weak gold income, failures in a row, attacks on the base and lost buildings. It also prints the pace of the agent: the time per order, the orders per minute, the age of the picture at an order, and how much of the first 20 minutes the Town Center could train a villager and did not. Give it several logs to compare games.

## Offline scenario runner

The scenario runner tests this path without the game. The loops, handlers and ledger are the real ones; the input, the window, the frames and the policy's answer are scripted. The script names each action itself, so the [needs](decision-loops.md#needs-and-the-ways-to-serve-them) take no part; the [town simulator](../arena/town-sim.md) tests those. The frames hold no picture either; the [screen simulator](../arena/screen-sim.md) draws one. The one fixture plays from the Dark Age to the Imperial Age.

```yaml
steps:
  - action: queue_villager
    after: {resources: {food: 150}, population: 5, villagers: 4}
```

What follows a step (`after`) happens only when the expected spending input fires. A step fails when its action was not feasible, when no spending input was sent, or when the ledger recorded a failure.

```bash
just eval apps/agent/src/scenarios/production/castle_imperial_army.yaml
just eval-all   # every fixture
```

## Where the code lives

Paths are under `apps/agent/src/`.

| File | Holds |
|---|---|
| `executor.py` | The ledger and its settlement, coordinate resolution, macOS input, one `_handle_*` function per action type |
| `models.py` | The `Action` models and their validation |
| `policy/catalog.py`, `policy/candidates.py` | Costs, prerequisites and bindings; eligibility |
| `ground_search.py`, `ground_look.py`, `placement_rules.py`, `placement_preview.py` | Free ground in view; smooth ground and water in the frame; what a building must stand near to or apart from; reading the game's placement preview |
| `targeting.py`, `villager_roles.py` | Click points; which villager works on what |
| `command_grid.py`, `army_panel.py`, `hud_layout.py` | Command icons; the soldiers and siege units a selection holds; where the HUD panels are |
| `spend_evidence.py` | Whether a fall in stock pays for an order |
| `worksites.py`, `farms.py`, `life_bar.py` | The paid buildings to look at; the farms nobody works on; how much life a building has left |
| `providers/action_tools.py` | The LLM executor's tools |
| `keyboard_macos.py`, `window.py` | Keyboard layout; the game window and input scale |
| `preflight.py`, `scenario_runner.py` | The setup check; the offline replay |
| `game_report.py`, `pace.py` | The report on a game; how fast the agent was in it |
| `process_speed.py` | Noticing that macOS slows the agent down |
| `decision_log.py`, `decision_replay.py` | The record of each decision; the same decisions asked again |
| `town_sim/`, `scenarios/towns/` | The simulated town the decisions are tested in |
| `screen_sim/` | The drawn screen the detector, the text reader and the executor are tested on |
