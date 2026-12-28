# Game knowledge

The running agent does not use the reference database in `packages/data`. What it knows about the game, such as costs, prerequisites and hotkeys, is written into its action catalog and prompts. The package is a standalone set of unit, building and civilization data, with the scripts that build it from public sources.

## In short

- To change what the agent knows, edit the [catalog or the prompts](#where-the-agents-game-facts-live), not the database.
- No app imports `packages/data`, so nothing from it reaches a prompt.
- What each civilization lacks is generated from public data, and its unique unit is read from the game itself.
- The package holds [two separate builds](#two-separate-builds), a SQLite file and a JSON folder, that classify and filter differently, so their counts do not match.
- The `technologies` and `counters` tables are [empty](#schema): no code fills them.

## Where the agent's game facts live

Paths are under `apps/agent/src/`.

| Fact | Location |
|---|---|
| Cost, age, prerequisites and key binding of every action; age-up requirements | `policy/catalog.py` (see [decision loops](decision-loops.md#the-feasible-action-catalog)) |
| What each civilization lacks, gets free or pays differently | `policy/civilization.py` and `policy/civilizations.json` |
| The castle's unique unit and its price | Read from the game's help panel (see [actions and execution](actions-and-execution.md#army-attacks-and-readings)) |
| What a building, unit or upgrade is good for | `policy/traits.py`, read by the [needs](decision-loops.md#needs-and-the-ways-to-serve-them) |
| Building sizes, and what a building must stand near to | `executor.py` and `placement_rules.py` (see [building placement](actions-and-execution.md#building-placement)) |
| Hotkeys, build menus, per-age checklists | `prompts/hotkeys.md`, `prompts/ages/*.md` (see [prompts and context](prompts-and-context.md#prompt-files)) |
| The strategist's objective and game facts | `prompts/strategist.md` |

`civilizations.json` comes from the aoe2techtree data through `scripts/build_civilizations.py`. Free research and price changes are listed by hand in the code.

## Package contents

Paths are under `packages/data/src/`. The import name is `data`, and the package has no declared dependencies.

| Path | What it is |
|---|---|
| `aoe2.db` | SQLite database, shipped with the package |
| `game_knowledge.py` | `GameKnowledge` (schema, loader, queries) and the shared `get_db()` |
| `populate_db.py` | Rebuilds `aoe2.db` |
| `fetch_aoe2_data.py` | Rebuilds `knowledge_base/` |
| `knowledge_base/` | `units.json`, `buildings.json`, `civs.json`, `techs.json`, `counters.json`, `summary.md` |

## Two separate builds

The two scripts share only the halfon download and its schema. Neither reads the other's output.

```mermaid
flowchart TB
    H["halfon.aoe2.se"] --> P["populate_db.py"]
    P --> DB["aoe2.db"]
    H --> F["fetch_aoe2_data.py"]
    T["aoe2techtree on GitHub"] --> F
    F --> J["knowledge_base/"]
```

```bash
uv run --package data python -m data.populate_db      # delete and rebuild aoe2.db
uv run --package data python -m data.fetch_aoe2_data  # rewrite knowledge_base/
```

Both download at run time. `populate_db` deletes the existing database first, so a failed download leaves you without the shipped data; restore it from git.

### How the database is built

halfon returns units and buildings in one map, so each entry is classified by the first rule that matches:

1. Its id is one of 25 known buildings.
2. Its class is a building class (3, 11, 20, 21, 30, 51).
3. It has more than 500 hit points and no attack.
4. It has garrison capacity and more than 200 hit points.
5. Its name contains a building keyword, such as `tower` or `mill`.

The `age` column is partly a guess: known units first, then an age in the payload, then keywords in the name, then gold cost (above 50 is Castle, above 30 is Feudal), otherwise Dark. A few essential units and buildings are added by hand where halfon has none.

### How the JSON files are built

The JSON build drops entries with no display name, an `OLD-` prefix or zero hit points, and has its own building rules, with more civilization-specific names. Civilizations and technologies come from aoe2techtree. `counters.json` and most of `summary.md` are written by hand in the script.

## Schema

| Table | Columns | Rows in the shipped file |
|---|---|---|
| `units` | `id`, `name`, `localized_name`, `hit_points`, `attack`, `melee_armor`, `pierce_armor`, `range`, four costs, `train_time`, `age`, `type`, `class`, `line_of_sight` | 1291 |
| `buildings` | `id`, `name`, `localized_name`, `hit_points`, `cost_wood`, `cost_stone`, `build_time`, `age`, `type`, `garrison_capacity` | 1189 |
| `technologies` | `id`, `name`, `localized_name`, four costs, `research_time`, `age`, `building_id`, `effect_description` | 0 |
| `counters` | `unit_id`, `countered_by_id`, `effectiveness` | 0 |

The `buildings` table has no food or gold cost. The JSON files hold 1102 units, 670 buildings, 50 civilizations, 181 technologies and 10 counter entries.

## Queries

Only `populate_db` calls these today, to print samples after a rebuild.

| Method | Returns |
|---|---|
| `get_affordable_units(resources, age, limit=10)` | Units up to that age whose costs fit, highest attack first |
| `get_affordable_buildings(resources, age, limit=10)` | Buildings up to that age whose wood and stone costs fit, highest hit points first |
| `get_unit_by_name(name)` | The first unit whose name contains `name` |
| `get_counter_info(unit_name)` | A counter string from a short list in the method, not from the `counters` table |
| `get_context_for_state(age, resources, detected_entities)` | Markdown with detected entities and the top affordable units and buildings |
| `get_early_game_priorities()` | A fixed Dark Age text |

## Knowledge seed folder

`apps/agent/knowledge/seed/` holds research notes frozen in August 2026. The agent does not load them, and their rule names and thresholds may no longer match the code.

| File | Content |
|---|---|
| `findings.md` | Run-review findings by tag (`F-n`, `T-n`, `V-4`), with the constants they justified |
| `prompt_rules.md` | The strategy rules in the prompts at that time |
| `baseline.tsv` | Scores, turn counts and git SHAs for experiments `exp_0001` to `exp_0014` |
| `archive/` | Nine notes written by the [cross-game memory](prompts-and-context.md#cross-game-memory), and a README comparing them with the rules later written into code |
