# Decision loops

Three roles decide what the agent does, and all of them read the same immutable perception frames. The TypeSafe policy rates the actions that are possible right now. An LLM strategist sets goals in the background. An LLM executor acts only when the agent is stuck. Code works out what the game needs and makes the choice.

## In short

- Three asyncio loops run side by side, so a slow LLM call does not stop the agent from seeing the game or taking routine actions.
- The policy can only choose from [actions that are feasible now](#the-feasible-action-catalog), so it cannot invent one or pick one it cannot pay for.
- The agent works from [needs](#needs-and-the-ways-to-serve-them): what must become true, and what serves it now. When something is missing for a need, that becomes the next need.
- One [arbiter](#the-arbiter) picks the action. The policy's answer is a part of the score, so a late or unsure answer changes the order but never stops the agent.
- The [older decider](#the-older-decider), with its obligations and its fallback list, is still there behind `AOE2_DECIDER=ladder`.
- The LLM executor wakes [only for a recovery](#the-deliberate-loop), and the game stops after three recovery cycles without progress.

## Roles and clocks

| Role | Runs | Produces |
|---|---|---|
| Policy | On each frame, at most one request per 0.5 s | A probability for each action offered |
| Strategist | In the background, [every 25 s or sooner](#when-the-strategist-runs) | Goals and a villager allocation |
| Executor | On a recovery | Tool calls, each checked before the next |

The act loop asks the policy and makes the choice. The deliberate loop starts the strategist and runs the executor. The third loop, [perceive](perception.md), produces the frames. They share one input lock, the goals and the action ledger, and the first loop to return ends the game. Perceive also ends it when it reads the [victory or defeat screen](perception.md).

The models are in [LLM providers](llm-providers.md#wire-selection-and-model-defaults).

## One routine decision

```mermaid
sequenceDiagram
    participant P as perceive_loop
    participant A as act_loop
    participant T as TypeSafe
    participant X as executor.py
    participant L as ActionLedger
    P->>A: frame n
    A->>A: state, feasible candidates, goals
    A->>T: advise(request)
    P-->>A: frames n+1, n+2
    Note over A: give up on other input<br/>or after 2 s
    T-->>A: action, confidences
    A->>A: take input lock, arbiter chooses
    A->>X: catalog commands
    X->>L: pending operation
    P->>L: later HUD reading settles it
```

A newer frame alone never invalidates advice. The needs are worked out again on the frame that is current when the act loop takes the input lock.

The act loop works through one frame like this:

1. Skip the frame when another loop holds the input lock.
2. Build a frozen `PolicyRequest`: state, the needs, the actions that serve them, active goals, revisions and the last five failures.
3. Skip the model call when a [reading](#readings-the-agent-takes-itself) is due, or when the most urgent class has only one action.
4. Otherwise wait for advice, up to `AOE2_POLICY_TIMEOUT` (2.0 s). Give up early on shutdown or another loop's input.
5. Take the input lock and read the latest frame, after a wait of at most 1 s for a frame taken after the last input. An input the frame has not seen ends the attempt as `superseded`.
6. Work out the needs from that frame and let the [arbiter](#the-arbiter) choose.
7. Run the action. A failed one is held back for a while; see [how failures feed recovery](actions-and-execution.md#how-failures-feed-recovery).

Positions older than 5 s count as invalid here, which hides build and assign actions. The limit was 1 s until that hid them at 61% of decisions in a Mac game. The executor still takes a fresh view before it clicks.

## The feasible action catalog

The catalog has 123 entries, each with a cost, a minimum age, required buildings and key bindings.

| Kind | Entries |
|---|---|
| Buildings | 16 |
| Units | 13, `queue_villager` among them |
| Technologies | 65, the three age advances among them |
| `assign_<resource>`, `reassign_to_<resource>` | 4 each |
| `attack_<colour>` | 4: red, green, yellow, cyan |
| `sell_<resource>`, `buy_<resource>` | 3 each, for food, wood and stone against gold |
| `defend_base`, `gather_army`, `scout_dark_area`, `search_enemy`, `repair_building`, `finish_building`, `aim_siege`, `shelter_villagers`, `call_villagers_back`, `tactical_handoff`, `wait` | 1 each |

The filter judges what the game allows. `blocked_by` in `policy/candidates.py` also names the first thing that is missing, and the needs use that name.

| Kind | Eligible only when |
|---|---|
| Any but `wait` | Not pending or held back; offered by the player's civilization; age reached; required buildings confirmed; the stock minus reservations covers the price. An unread stock counts as not enough; an unread age blocks research and anything past the Dark Age |
| Build | View valid; a villager idle or in view; same class not pending; the same class not under way. Houses have no limit, and no farm is built while one is [free](actions-and-execution.md#gather-orders), unless the bank has 1,000 wood that nothing is saved from. Each mill after the first needs 8 farmers for every Town Center and mill that stands, or 3 where no farm finds room. A new mill gives farms a new try, so the next one waits until they fail again. Another building of a class that stands is possible when a goal asks for it. Without a goal there are at most 5 of a class, and the next one must defend the base (a castle), or the bank must pay for it and for 15 of its units. A house only when the room left is less than what the production buildings train while one is built. A lumber camp needs a tree in view, and each one after the first 12 more villagers on wood. A mining camp needs the Feudal Age, a mine in view or a safe free one on the minimap, and full camps at the other mines of its kind. A building that trains soldiers needs a paid Castle Age, or an attack on the base. A tower needs an attacked side of the base without a castle or tower |
| Research | Not bought or pending; the upgrade before it in the line is finished. An age advance needs 2 buildings of the current age; a castle alone is enough for the Imperial Age. That age also waits until the [base defends itself](#needs-and-the-ways-to-serve-them) |
| Train | Population read and below the cap, pending units included. At most 2 villagers pending for each Town Center, or 5 when no age advance has to wait behind them or many villagers were lost. No villager while 5 or more are idle. A soldier needs the Castle Age, or an attack on the base. A siege unit is an option only while an enemy's town shows |
| Assign | An idle villager; no gather order pending; the resource in view, a free farm for food, or a safe mine with a camp; no gold or stone in the Dark Age |
| Reassign | No gather order pending; all worker counts read; the target resource at least one villager short of its share and another at least one over; a villager and its resource in view, and a source of the target known |
| Attack | The Castle Age or later; at least 40 soldiers besides the [guard of the base](#needs-and-the-ways-to-serve-them), whatever shows of the target. A full population always attacks. The target is the enemy attacked last while its town still shows, or else the nearest one, or one at most 0.1 map widths further away. That colour's town shows on the minimap: a large group that is no raid on the base, or a small building. The army is at home with no enemy near the base, and then all of it goes but the guard. Otherwise only the idle soldiers go, and they must be enough alone, or at least 5 where the army already fights that enemy. An enemy that 2 attacks in a row left as it was gets a rest of 5 minutes, and up to 20 |
| Defend | An enemy moves near the base; soldiers exist and are not known to be busy. A large army goes at most once every 90 s. While the base is in danger, or needs back an army that is away, all soldiers go whatever they do, at most once every 30 s |
| Repair | The base is not in danger; a building with a "go to" key was last seen below 90% of its life, or was not looked at since the last danger |
| Finish | The base is not in danger; a paid building should stand by now and nobody saw it finished |
| Aim siege | The base is not in danger; a unit that needs a target was bought; the last attack order is 75 to 360 s old, and that enemy's town shows |
| Gather | No attack on the base; at least 5 soldiers bought since the idle ones last got an order, or an army away of which at least half is idle; the base and an enemy on the minimap |
| Scout | The Castle Age or later; no attack on the base; at least 2 soldiers; an unseen part of the map within 0.35 map widths of the base, with no enemy beside it; no scout sent in the last 60 s; not every soldier busy |
| Search | As a scout, but anywhere on the map and at least 0.2 map widths from the last places; an army strong enough for an attack; an enemy in the game whose town does not show, and none in view that can be attacked; at most 3 searches in 120 s |
| Trade | A market stands; the stock minus reservations and savings covers one lot |
| `tactical_handoff` | An own military unit is in view. Only the older decider offers it |

Every colour but blue counts as an enemy. The player's civilization changes the list too: what it lacks or gets free is removed, prices are adjusted, and the unique unit appears once its price has been read from the castle.

| To reach | Two of |
|---|---|
| Feudal Age | Mill, lumber camp, mining camp, barracks |
| Castle Age | Archery range, stable, blacksmith, market |
| Imperial Age | Siege workshop, monastery, university; or a castle alone |

What each action does in the game is in [actions and execution](actions-and-execution.md). What the policy is asked, and how, is in [LLM providers](llm-providers.md#typesafe-policy-client).

## Needs and the ways to serve them

A need is a fact that must become true: room for more people, an income of gold, the next age, 40 knights. `policy/needs.py` derives them from the state, from every open goal and from the danger at the base. Each need has a class:

| Class | Examples |
|---|---|
| 1. Survive | Enemies move in the base; no Town Center stands; food is almost gone and does not rise |
| 2. Unblock | No room; idle villagers; many villagers were lost; a damaged building; a building nobody finished; a lost building that a goal needs; no income of a resource that a goal needs; a resource that is almost gone and that hardly anybody gathers; villagers that walk far because the camps are full |
| 3. Goals | Everything the strategist asks for, and the next age. A first building that shoots, from the Castle Age on. Work for an army that rests away. In danger, the army as well |
| 4. Grow | Villagers up to the target, upgrades that are worth their price, more production, drop-offs, an army in peace, soldiers from a bank of 2,000 or more |
| 5. Spend | A stock that nothing else uses |

A need lists several ways, the best first. If one is possible, it becomes an option. If none is, the first thing that is missing becomes the next need, up to 4 steps deep:

| What is missing | The next need |
|---|---|
| The building it is bought at | That building. One that a goal needs and that was lost moves to class 2 |
| Resources | The income pays within 90 s (240 s for an age): save for it. Otherwise that income |
| Nothing: it failed and waits for the next try | In classes 1 and 2 its price is kept. A house that found no ground at first lost its wood to a mill, and the town had no room for 17 minutes |
| A source of a resource | A camp at the nearest safe free mine, or a farm or drop-off |
| Room, an age, an earlier upgrade | A house, that age, that upgrade |
| Soldiers for an attack, or for the age that waits for them | Training them |

So one rule covers a building that never stood, a building that was lost and a mine that ran out. No rule in these modules names a building or a unit, and a test checks that. What is special about one is a trait in `policy/traits.py`.

**Income.** The ways to gold or stone, in this order:

1. Workers go to a known mine that has a camp.
2. A camp goes up at the nearest safe free mine. Mines within 0.35 map widths of the base come first, and mines further away once the near ones end. A far mine needs more room from enemies. A mine that is nearly used up does not count as one with a camp, so the next camp stands before the mine ends.
3. When no known mine lasts, one soldier looks at the nearest unseen part of the map, from the Castle Age on. This search also starts without a shortage.
4. The market sells food and wood, when no villager can be sent to a mine: none is known and safe, or the ways to it failed 3 times. The last part of a large price is bought there first: up to a quarter of it, or up to half of it with gold that nothing else needs. Gold itself is never bought that way, because a new mine goes before a sale. Stone is bought with gold, so without gold a sale comes first. The market itself goes up while the last mine still gives.

A goal that has a way without gold never asks for gold: while there were soldiers to train for food alone, the bank stayed at 3 gold beside 12,000 wood. So a resource has a need of its own, in class 2, when the bank has less than 300 of it and fewer than a quarter of its villagers gather it. The ways are the same: villagers, a new camp, a search, and then a trade of a stock above 1,000 that nothing is saved from. All orders to send a villager go to the same mines, so when one of them keeps failing, the others don't count as a way either.

**The start of the army.** The army starts in the Castle Age (`policy/army_start.py`). Until that age is paid the agent trains no soldiers and builds no barracks, stable or archery range, and a goal for soldiers pushes the next age instead. In the second game of 2026-12-30 about 3,000 food went into soldiers of the Feudal Age, and the Castle Age came at minute 20. In the four full games against the Moderate AI no large raid came before that minute. An attack on the base, or a group of 80 or more pixels near it, starts the army in any age; a scout that looks around does not. For the same reason no mining camp goes up in the Dark Age, when nobody gathers gold or stone.

**The guard of the base.** Every enemy that is still in the game can attack while the army is away, so some soldiers stay (`policy/home_guard.py`): 6 for each enemy but the one that is attacked, which is 18 with 4 enemies, 12 with 3 and 6 with 2. The last enemy gets the whole army. Until one is out, at least one enemy counts as unseen. Nobody stays where a castle stands and the bank and the houses have enough for 10 soldiers at once, because those answer a raid. While enemies move near the base, the guard is at least what they ask for.

**A few enemies near the base.** They don't hold the army. All of it can leave, also the soldiers that chase them, while the soldiers at home are clearly more than those enemies, no villagers die, and no large raid (80 pixels) was near for 90 s (`whole_army_free` in `policy/state.py`). In the game won on 2026-12-30 a few of them held 66 to 106 soldiers at home from minute 34 to 39, because the rule asked for a base without any enemy near it. A large raid comes in waves, which followed each other within 33 to 87 s that day, so a quiet moment between two of them frees nobody.

**Which enemy goes first.** The army finishes the enemy it attacked last, and then goes to the nearest one (`policy/targets.py`). One of which less than 80 pixels show can be a few soldiers on their way, so it goes after those whose town shows. A goal of the strategist for an enemy further away waits. In the same game all 4 attacks went to the furthest enemy, and the nearest one, never attacked, won.

**The army.** The minimap hides most of a town until soldiers get there. In the second game of 2026-12-30 a far town showed 21 pixels, 23 soldiers went, and more than 500 pixels stood there. So the size of an attack doesn't follow what shows. New soldiers gather at a meeting point beside the base, on the side of the nearest enemy, until the army is strong enough for an attack. The base is in danger when the posture is `attack` and the soldiers at home are not clearly more than the enemies there, or villagers die all the same. An army that left for an attack is not at home: in one game 90 soldiers at an enemy's town counted as the guard, and nobody was trained for 5 minutes while half of the villagers died. A clearly larger guard sends soldiers to the enemies, and the attacks and the economy go on.

One unit alone covers about 20 minimap pixels, and units that stand together cover each other: 10 of them show about 80 pixels. From the pixels the agent estimates the number of units. The base needs 2 soldiers, and 3 more for each 2 units: 4 against one scout, about 17 against 10 units. In the game lost on 2026-12-30 the least was 15, so one or two scouts that harmed nobody kept the base in danger for 6 minutes, and the next age waited. Villagers that die are a danger with any guard.

The soldiers go to the enemies in the base first, also when a larger group stands outside it. For a group outside, more than 0.2 map widths from the middle of the base, they wait at the edge of the base on that side, where castles and towers help them. This holds for an army of any size, because nobody sees how many enemies stand out there. In the same game each idle soldier walked alone to a group across a ford, and 12 of 16 fell within a minute. In a later game that day the minimap showed one unit of an army, and the 21 soldiers sent there fell within 50 seconds. The 19 recorded orders to such a group cost a third of the soldiers at home on average. An attack on an enemy's town is another order, with its own size.

While the base is in danger, every soldier gets the order, whatever it does now, and again after 30 s ([how it is given](actions-and-execution.md)). In no danger only the idle ones go, so that an attack or a scout is not called back for a few enemies.

**The next age in a long alarm.** The base holds when the soldiers at home are enough for a large raid (18), and for what is near now. From then on the price of the next age goes before more soldiers, also while the posture is `attack` or villagers die: more soldiers would change little, and the age makes each of them stronger. If soldiers fall and the rest is too few, the army goes first again. Once the age is paid, the army takes its usual place. In the game lost on 2026-12-30 at minute 67 some enemy was near the base for 28 minutes. Soldiers took 11,730 gold, the Imperial Age costs 800, and it never came.

An army that is away comes home for a large raid (80 or more pixels), or for a smaller one that kills villagers while too few soldiers are at home. Otherwise new soldiers meet it. In one game a unit was taken for 5, and 3 raiders brought an army back that had just left. The army also comes home when its fight is over, so that it can go to the next enemy. That is a goal, not growth: an army that rests away attacks the next enemy it is strong enough for, and otherwise comes home at once.

Most soldiers serve every purpose. Siege units are only for an enemy's town. They are not trained without one, in danger, or before 18 soldiers can go with them, and they are not sent to defend. In one game the first soldiers against a raid were 5 petards. Units with a range come first against ships, and soldiers of any kind meet other enemies first.

**Hidden enemies.** An enemy whose town the minimap does not show cannot be attacked. Once no enemy in view is left to attack and the army is strong enough for an attack, single soldiers go to the largest unseen parts of the map until a town shows. Earlier scouts do harm: in the second game of 2026-12-30 8 of them left in the Feudal Age, and what they found drew the army away. When every known enemy is out and the game goes on, another one must hide.

**The town bell** is the very last way (`policy/shelter.py`). It stops the whole economy, and villagers that find no place inside stand idle beside the building, in the middle of the attack. So it rings only when all of this is true: enemies are in the base and 2 or more villagers died within 60 s; fewer than 5 soldiers are left anywhere; no soldier, tower or castle can be bought; every villager finds a place inside (15 in a Town Center, 20 in a castle, 5 in a tower); and it did not ring in the last 10 minutes. The villagers go back to work when the attack is over, or after 90 s at the latest. That order is given twice, from each Town Center. Events: `town_bell_rung`, `villagers_called_back`.

**Guards.** The agent counts from which side enemies come to the base. An attacked side without a castle or a tower gets one, the castle if the bank pays for it. If the building is lost, the side is open again. The first castle keeps its stone: until it stands, a tower is built only in danger, and only while the income can't bring in the price of the castle within 90 seconds. In danger the first castle goes before more soldiers if the bank pays for it. In the game lost on 2026-12-29 its price lay in the bank for 5 minutes, and each new group of soldiers died in the raid.

**Upgrades.** An upgrade is worth the share of strength it adds to every unit of its kind, the ones alive and half of the ones bought so far, against its price. The best one is offered, and the next 3 that the bank pays for.

**Idle villagers.** One villager at a time gets work where it is most needed. When 6 or more are idle, a source that has room for most of them comes first, and all go there with one order. The shares are balanced later.

**Buildings.** After an attack the agent looks at each building that has a "go to" key, the ones that defend the base first, and repairs what is damaged. While enemies stay near the base, each building gets a look every 4 minutes.

**Long walks.** A camp has trees or a mine beside it for 12 villagers. Those beyond that bring in about half. Once that loss is worth the price of another camp within 90 s, the camp is a need of class 2, the last one there. In the game lost on 2026-12-29 up to 25 woodcutters shared one lumber camp for 6 minutes, while houses and farms took the wood of the second one.

**A base that defends itself.** From the Castle Age on, a base without a castle needs one, without an alarm (`policy/strong_point.py`). A tower doesn't replace it: in the second game of 2026-12-30 a tower stood, so 3 villagers worked on stone, two more towers took 250 of it, and the castle was paid in the middle of the last raid. To gather 650 stone and to build it takes minutes, and a raid ends a base within one. A part of the villagers goes to stone as soon as the Castle Age is paid.

The Imperial Age waits for that castle, or for enough soldiers at home against a large raid (18). Only from the Castle Age on, because there is no army earlier. Until then the need for the age asks for soldiers, and nothing is saved for its price. In the game lost on 2026-12-31 the age took 1,000 food and 800 gold while no soldier was at home and the castle was not complete. The raid came 2.4 minutes later, and 44 of 63 villagers died in 1.5 minutes.

**Unfinished buildings.** A builder can die or be called away, and a finished building can hide behind others. 5 s after a paid building should stand, the agent clicks its place. The panel names the building and shows its life: a full life counts it, and less sends villagers to complete it. A site gets 3 looks that tell nothing, or 5 crews after which nothing grew. A castle or a tower gets its crew even when a look tells nothing, because the base relies on it. In danger only a castle or a tower is completed, and that goes before more soldiers.

**Large buildings.** A castle, a Town Center or a tower gets more builders as soon as it is paid, with the same action ([how many](actions-and-execution.md#repair-and-siege-units)).

**A payment nobody saw.** A placement without a payment is given up, but somebody looks at its place once before the same building is bought again. On 2026-12-30 the agent bought a second monastery 15 s after it gave up the first, which stood.

**Lost villagers.** With fewer than 75% of the most villagers there ever were, new ones move to class 2, and they weigh more the more were lost. The first villagers of each age (26, 36, 60, 60) are in class 2 as well.

**Numbers.** Villagers grow to 110, or to a goal's higher number up to 140, and the other places are the army's.

**Failures.** After 3 failures in a row a way rests for 1 to 4 minutes, and the need's other ways go first. Then it gets another try. A need that nothing can serve is told to the strategist with the reason.

## The arbiter

`policy/arbiter.py` picks one option:

1. The class decides first. Nothing moves a need to another class.
2. Inside a class the score decides: the weight of the need (a goal's priority), plus the time it has waited (1 for each minute, up to 0.5, and up to 4 in class 4, so that all growth needs get their turn), plus the policy's probability for the action.
3. The need that ran last gets 0.15 more, so the agent does not change direction at every step. After 3 turns in a row (4 in class 1) another need gets one.
4. After 3 turns in class 2, the best goal (class 3) gets one. After 3 turns in classes 2 and 3, the best need of class 4 gets one. Both wait while class 1 has an option. In a town that grows, somebody is always idle or a house is missing: on 2026-12-29 a castle that was a goal was possible in 41 decisions and never chosen.
5. The first purchase worth saving for keeps its price. A purchase that matters less can spend only what is left. While the building it waits for goes up, its price is kept as well.

Which rule wins when two disagree:

| Conflict | Rule |
|---|---|
| Defend or attack | While the base is in danger no new attack starts, and an army that is away comes home. A clearly larger guard does both. For a small raid the army away goes on, and new soldiers defend, unless villagers die and too few soldiers are there |
| Bell or any other defence | Any other defence. The bell is an option only when none is possible |
| Search or mine | Both can send a scout from the Castle Age on, and neither while the base is in danger. The search waits until no enemy in view can be attacked; the one for a mine starts when the known mines end |
| Attack or guard | The guard stays, and the attack waits until 40 soldiers are left besides it. A castle with a full bank, or a last enemy, frees the guard |
| Goal for soldiers or next age | The next age until the Castle Age is paid. An attack on the base starts the army at once |
| Goal for a far enemy or the neighbour | The neighbour, unless the army already fights the far one |
| Shares or a crowd | 6 or more idle villagers get work first, the shares come later |
| Guard or another purchase | The guard takes only what the bank pays now, so it never holds back a saving |
| New camp or other work of class 2 | The other work: nobody stands still without the camp |
| Farm or free work | An idle villager goes to free work first, when a farm would cost what a more important purchase still lacks. When food is short the farm goes first |
| Large purchase or the shares | In peace up to 30% of the villagers gather what the first castle, or else the next age and its buildings, still lack. In danger the shares of the strategist count alone |
| First castle or next age | The castle: villagers gather for it first, and the age waits until it stands or 18 soldiers are at home |
| New farm or a free one | The free one, as long as the bank has less than 1,000 wood to spare |
| First castle or a tower | The castle. A tower only in danger, while the price of the castle is still far |
| First castle or more soldiers | In danger the castle, if the bank pays for it now. After that the soldiers go first |
| Goal or work for the idle | The work, but every fourth turn is the goal's |
| Repair or fight | Repair waits until the base is out of danger, and then goes before the goals |
| Next age or army | Without a castle, the first 18 soldiers. After that, in peace the age keeps its price; in danger the army goes first, until 18 soldiers are at home and enough for what is near. Then the age goes first again |
| Lost villagers or defence | The defence. After 4 turns in a row it leaves one to another need, and lost villagers weigh the most there |
| Villagers or army | Above the villager target every free place is the army's |
| Replace or expand | Replace first, if a goal needs the lost building |
| Rebuild during an attack | It waits until the enemies are gone |
| One enemy or another | The army stays with the enemy it was sent against for 4 minutes, while something of it stands |
| New mine or market | The mine, unless all are dangerous or nobody reaches one. A search goes before the first sale. Unused gold buys up to half of a large price |
| Trade or a goal | The trade, only while the resource is almost gone, hardly anybody gathers it, and the stock that pays is larger than 1,000 |
| Attack or come home | The attack, if the army is strong enough for another enemy |
| Upgrade or more units | An upgrade counts half while the army is under 20 |
| Strategist or fixed rule | Goals cannot turn off classes 1 and 2 |
| Policy or arbiter | The policy changes the order in one class only |

The policy's probabilities count from a confidence of 0.3, and they stay valid after another input, because the options come from the newest frame. The events are `need_chosen` (the need, its class, the path to it, what is saved for and what is stuck) and `policy_advice_outcome`. Its status is `applied` with an answer from the policy, `unadvised` without one, `reading` for a reading, or `superseded`; its reason is the name of the need. `other_decider` is what the older decider would have done.

## The older decider

`AOE2_DECIDER=ladder` brings back the decider used until 2026-12-27. The next three sections describe it. The needs have beaten the Standard AI and the Moderate AI since then, so the older decider stays only as something to compare with.

### Applying or rejecting advice

The act loop takes the first match and logs `policy_advice_outcome` with the status and reason:

| Condition | Runs | Status | Reason |
|---|---|---|---|
| An obligation is overdue | The obligation | `fallback` | `obligation_overdue` |
| A reading is due | The reading | `reading` | `reading_due` |
| The policy timed out | Fallback | `timed_out` | `provider_timeout` |
| The policy failed | Fallback | `fallback` | The failure |
| Advice is for another frame | Fallback | `rejected` | `source_frame_mismatch` |
| Input, goals or age changed since | Fallback | `rejected` | `input_revision_changed`, `goal_revision_changed`, `age_changed` |
| The choice is no longer feasible | Fallback | `rejected` | `candidate_unavailable` |
| Confidence below 0.65 | Fallback | `rejected` | `low_confidence` |
| Same, but the fallback would only `wait` | The policy's choice | `applied` | `fallback_had_nothing` |
| Otherwise | The policy's choice | `applied` | `eligible_on_latest_frame` |

The threshold is `AOE2_POLICY_MIN_CONFIDENCE`. The allocation focus, which only this decider uses, is judged separately: with advice that is not stale and a focus confidence of 0.65 or more, it applies even when the action is rejected. The log event also carries the policy's own pick, its confidence and its top three actions, so a run review can compare them with what ran.

### Obligations the policy cannot decline

There are two: an idle villager, and a Town Center with nothing in production. Once one has waited 5 s and its action is feasible, it runs before the policy is asked, while it is answering, or in place of its answer.

An idle villager goes to the resource furthest below its allocation share, or builds a farm when food is wanted and none is in view. Each attempt restarts the 5 s.

### The deterministic fallback

The fallback takes the first feasible match:

1. **Stalls.** `queue_villager` when the Town Center stalled; `assign_food`, `build_farm` or `build_mill` when food did.
2. **The top unmet goal**, for villagers, food workers, an age, an enemy (attack it) or a unit (train it).
3. **An idle villager**, sent to the most-wanted resource.
4. **A house**, when housing is needed.
5. **The next age**: the advance itself, then the buildings that it needs.
6. **Villagers**, up to 30 ordered in the Dark Age and 35 in the Feudal Age, uncapped later.
7. **Army and economy**: barracks, archery range, stable, the age's units, then five economy technologies.
8. **`wait`.**

It never chooses `tactical_handoff`.

## Readings the agent takes itself

Some facts can only be read by looking them up in the game, so the act loop runs two readings that no model chooses:

| Reading | Due when |
|---|---|
| `read_unique_unit` | A castle stands and its unique unit is unread, or, in the Imperial Age, the elite upgrade's price |
| `read_army` | An order for the idle soldiers would follow: once, then every 30 s while the last look found fewer of them than an attack needs. While the base is in danger every 8 s: raiders ride on, and the soldiers sent after them stand where they were. An order for all soldiers needs no look |

## Goals

The strategist's goals steer the needs and the policy. When the goals or the allocation change, advice requested before the change is rejected. A game starts with three default goals: villagers to 10, 3 food workers, Feudal Age.

Each goal names a metric the agent can measure (`GoalMetric`, 16 names):

| Metrics | Progress |
|---|---|
| `villagers`, `population`, `military`, `<resource>_workers`, `food`, `wood`, `gold`, `stone` | Count against the target |
| `age`, `research` | Reached or bought |
| `building` | How many stand against the count, as in "2 castles"; one without a count |
| `enemy` | The share of that colour's largest minimap area that is gone |
| `unit` | Units bought this game against the count, as in "knight 40". Losses are not seen |

An unread metric keeps its last progress.

## Villager allocation

The allocation is a target villager count per resource. The strategist sets it. Until it does, these defaults count:

| Age | Food | Wood | Gold | Stone |
|---|---|---|---|---|
| Dark | 3 | 2 | 0 | 0 |
| Feudal | 2 | 2 | 1 | 0 |
| Castle | 2 | 1 | 2 | 1 |
| Imperial | 1 | 1 | 2 | 1 |

The targets are then adjusted to the moment:

- Only food and wood are gathered in the Dark Age.
- Food under 60 puts everyone on food, or food 2 and wood 1 when wood is under 80 as well.
- In the Feudal Age, gold under 200 adds one gold slot.
- A resource with more than 1,500 in the bank loses a part of its share, down to a fifth at 3,000.
- In peace a part of the villagers, at most 30%, gathers what the large purchase ahead still lacks: the first castle, or else the next age with the cheapest buildings it asks for. The part is as large as needed to bring it in within 2 minutes, so a small gap moves few. In one game 1,300 food lay unused for 6 minutes while the next age waited for 175 wood.

Idle villagers go to the resource furthest below its share. A working villager moves only when the target is at least one short and its current resource at least one over, so a move never overshoots and is never undone by the next one. When food is short of villagers and has no source left, not even in view, a villager leaves other work to build a farm. While sheep or berries are in view nobody does: a farm in the first minutes takes the wood of the first camp.

## When the strategist runs

The deliberate loop checks on every tick and never starts a second call while one is in flight.

| Condition | Runs |
|---|---|
| No run yet, or the age changed since the last plan | At once |
| Alarm | At once, at most every 10 s |
| The last run failed, or every goal is met | 5 s after the last run started |
| Otherwise | `AOE2_STRATEGIST_PERIOD` (25 s) after the last run started |

A failed run keeps the current goals, or the defaults when no plan exists yet. What the strategist reads is in [prompts and context](prompts-and-context.md#strategist-input).

## Alarms

With the needs in charge, the alarm is the posture `attack` (see [perception](perception.md#minimap)). It starts the strategist early. The act loop goes on and the LLM executor stays asleep, because the needs decide on the defence themselves.

With the older decider, three or more enemy military units in view raise the alarm. Only units in the 21 `THREAT_CLASSES`, detected at confidence 0.45 or higher and marked `ENEMY` by the ownership classifier, count. During such an alarm the act loop stands aside and drops advice in flight, the LLM executor takes over, the strategist may run early, and a priority-10 "Defend base" goal is added once.

## The deliberate loop

The deliberate loop starts the strategist when it is due and picks at most one trigger per frame:

```mermaid
flowchart TD
    F["Frame published"] --> H{"HUD-only frame?"}
    H -->|yes| N["No executor call"]
    H -->|no| A{"Alarm or tactical handoff?<br/>(older decider only)"}
    A -->|yes| ACT["provider.act<br/>14 tools"]
    A -->|no| R{"Recovery due?"}
    R -->|no| N
    R -->|yes| B{"Recovery budget left?"}
    B -->|yes| REC["provider.act_recovery<br/>6 tools, 3 actions"]
    B -->|no| S["Stop the game:<br/>essential_progress_unverified"]
```

Recovery is due after three failed actions in a row, or after 30 s without progress in food income or villager count, at most once per 30 s. A stall does not count while a villager or a gather order is still pending. The budget is three recovery cycles, and any progress resets it.

The model's tool calls take the input lock one at a time. The loop drops the rest of a response once other input has gone out, so the act loop keeps working while the model thinks. Output that is not a tool call is logged and never executed.

## Recorded decisions

Each decision of a game is written to `logs/states/<UTC start>.jsonl` with everything it was made from: the policy state, the goals, Jev's probabilities and what the arbiter remembered. Such a file asks the present code the same questions again, in about a second for a whole game:

```bash
just replay-decisions logs/states/<game>.jsonl                  # which decisions are different now
just replay-decisions logs/states/<game>.jsonl --from 40 --to 60
just replay-decisions logs/states/<game>.jsonl --at 47          # the situation at minute 47, and every choice with its score
```

A replay tells how a change alters each single decision. It doesn't tell what would have followed from it, because the next record still comes from the old game. The [town simulator](../arena/town-sim.md) does, in a modelled town.

A failure to write stops the record with the event `decision_log_stopped`, and the game goes on.

## Where the code lives

Paths are under `apps/agent/src/`.

| File | Holds |
|---|---|
| `game_loop.py`, `loops/context.py` | Starting and ending the loops; what they share |
| `loops/act.py`, `loops/deliberate.py` | The act loop and its choice; the deliberate loop and its triggers |
| `policy/catalog.py`, `policy/candidates.py`, `policy/block_reasons.py` | The actions; which are feasible; why one is refused, in words |
| `policy/needs.py`, `policy/plan.py`, `policy/arbiter.py` | The needs; from a need to an action, and what is missing; the choice |
| `policy/aims.py`, `policy/income.py`, `policy/forces.py`, `policy/traits.py` | What the goals ask for; the ways to a resource; soldiers, attacks and upgrades; what is special about a building or unit |
| `policy/strong_point.py` | The strongest building that shoots, while the base has none |
| `policy/prices.py` | How soon the villagers gather a price |
| `policy/targets.py`, `policy/reading.py` | The enemy that goes next, and those that attacks took nothing from; readings |
| `policy/army_start.py`, `policy/home_guard.py` | When the army starts; how many soldiers stay at home |
| `base_watch.py`, `policy/posture.py`, `policy/losses.py` | What the minimap shows around the base; the danger there; villagers that die |
| `worksites.py`, `farms.py` | The paid buildings to look at; the farms nobody works on |
| `policy/upkeep.py`, `policy/siege.py`, `policy/shelter.py` | The life of each building and its repair; when a siege unit gets its target; when villagers hide inside buildings |
| `policy/sites.py`, `policy/scouting.py`, `policy/frontline.py` | The mines; the unseen places a scout goes to; the attacked sides of the base and their guards |
| `policy/controller.py`, `policy/fallback.py` | The older decider: obligations and the fallback |
| `policy/allocation.py`, `goals.py` | Villager shares; goals and alarms |
| `strategist_phase.py`, `strategist_brief.py` | Running the strategist; the facts it plans from |
