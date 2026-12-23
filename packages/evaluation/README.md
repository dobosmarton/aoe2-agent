# Events and world sim (`evaluation`)

The infrastructure under the synthetic arena: the live event stream, the DuckDB log, forking and the AoE2-lite economy. It does not depend on `gameplay-agent`, so code that needs both belongs in an app.

| File in `packages/evaluation/src/` | Holds |
|---|---|
| `event_broker.py` | The `EventBroker` protocol and the in-process broker |
| `redis_broker.py` | The Redis Streams broker, for watching a run from another process |
| `broker_factory.py` | `make_broker()`, the only place that reads `ARENA_BROKER_BACKEND` |
| `event_log.py` | `DuckDBEventSink` and `stream_cold`, which replays a finished run |
| `duckdb_persister.py` | Copies broker events into DuckDB |
| `fork.py` | Starts a new run from a recorded turn |
| `world_sim.py` | The economy, and `render()`, which turns a state into detector-style entities |

Import shared types from `core`; `event_log.py` re-exports them only for older code.

## Rules to keep

- **One writer per DuckDB file.** Readers open it read-only. [ADR 0001](../../docs/adr/0001-broker-first-architecture.md) explains why.
- **`Seq` orders a run's events.** Several events can share a turn number, so do not sort by `t` alone.
- **`render()` is deterministic.** It uses its own `random.Random(seed)`, never the global one.

## Read more

- [Event broker](../../docs/arena/event-broker.md)
- [Event log and replay](../../docs/arena/event-log-and-replay.md)
- [World sim](../../docs/arena/world-sim.md)
