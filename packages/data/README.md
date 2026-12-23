# Game reference data (`data`)

A SQLite database of AoE2 units and buildings, JSON exports that also cover civilizations, technologies and counters, and the scripts that build both. **The agent does not use it at runtime**; the facts it plays by are in `apps/agent/src/policy/` and the prompts.

## Use it

```python
from data import GameKnowledge

with GameKnowledge() as kb:
    archer = kb.get_unit_by_name("Archer")
    print(archer["cost_wood"], archer["cost_gold"])  # 25 45
```

## Rebuild it

Both commands download from public sources and overwrite the committed files:

```bash
uv run --package data python -m data.populate_db       # aoe2.db
uv run --package data python -m data.fetch_aoe2_data   # knowledge_base/
```

[Game knowledge](../../docs/agent/game-knowledge.md) covers the schema, how the two builds differ and where the agent's own game facts live.
