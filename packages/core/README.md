# Shared types (`core`)

The types that cross package boundaries. It does no I/O and imports no other workspace package, which is what keeps the dependency graph free of cycles.

| File in `packages/core/src/` | Holds |
|---|---|
| `event_log.py` | `Event`, the nine `Payload` kinds, the `EventSink` protocol, `WorldStateSnapshot` |
| `world_state.py` | `WorldState`, the synthetic game state, and `AGE_SEQUENCE` |
| `entity.py` | `DetectedEntity`, produced by the detector and by the world sim |
| `json_utils.py` | Extracting a JSON object from model output |

`Event` and `Payload` are the stored format: the DuckDB log and the Redis stream both hold them, so changing a field affects old logs.

## Read more

- [Event log and replay](../../docs/arena/event-log-and-replay.md): payload kinds and the DuckDB schema
- [Event broker](../../docs/arena/event-broker.md)
- [World sim](../../docs/arena/world-sim.md)
