# Event log and replay

An arena run is recorded as an ordered list of typed events, one DuckDB row per event. The event types are in `packages/core/src/event_log.py`. The code that writes, reads and forks logs is in `packages/evaluation/src/` (`event_log.py`, `duckdb_persister.py`, `fork.py`).

## In short

- Nine event types cover a run: what the model saw, what it answered, what each action changed and what it cost ([events](#events)).
- Every `turn_start` event holds the full world state, so a run can be inspected or forked at any turn without replaying the turns before it ([forking](#forking-a-run)).
- One task writes a file, and everyone else waits until the run is finished, because DuckDB locks a file while a process writes it ([who writes the file](#who-writes-the-file)).
- Live and finished runs reach the dashboard in the same format, so it needs only one code path ([reading finished runs](#reading-finished-runs)).

## Events

An `Event` is a payload plus its context:

| Field | Meaning |
|---|---|
| `run_id` | One game loop's run, a UUID hex |
| `agent_id` | A UUID hex per game loop; the profile name on ranking metrics; empty on fork events |
| `t` | Turn number, counted from 1 |
| `payload` | One of the nine types below, told apart by `kind` |
| `ts` | Wall-clock time in UTC |
| `schema_version` | Currently 1 |

| `kind` | Fields | Emitted |
|---|---|---|
| `turn_start` | `turn_num`, `state`, `profile_name` | Every turn, with the world before the turn |
| `llm_prompt` | `state_summary` | Every turn |
| `llm_response` | `actions`, `reasoning`, `cost_usd` | Every turn |
| `action` | `index_in_turn`, `action` | Once per returned action |
| `action_result` | `index_in_turn`, `action_type`, `state_changed` | After each action |
| `metric` | `name`, `value` | `cost_usd` at the end of every turn; ratings at the end of a [ranking](ranking.md#reading-the-output) |
| `fork` | `parent_run_id`, `parent_t`, `mutation_summary` | Once, when a run is forked |
| `world_mutation` | `before_summary`, `after_summary`, `reason` | When a fork changes the state |
| `observation` | `entity_count`, `classes` | Never: defined, but nothing emits it |

The events of one turn arrive in the order of the table. `llm_prompt` stores a short summary of the state, not the exact text sent to the model, and `reasoning` stores the raw reply.

Producers write through the synchronous `EventSink` protocol, `emit(event) -> None`.

## The log file

| Writer | Path | Runs per file |
|---|---|---|
| `aoe2-arena race`, `smoke`, `rank` | `logs/arena/<YYYY-MM-DD>/<race\|smoke\|rank>-<HHMMSS>.duckdb` | Every run of the command |
| `POST /forks` | `<logs root>/<YYYY-MM-DD>/fork-<HHMMSSffffff>.duckdb` | One |

Dates and times are UTC. The CLI path is relative to the working directory. The web server reads `logs/arena`, or `ARENA_LOGS_ROOT` when set. Each file has one table:

```sql
CREATE TABLE IF NOT EXISTS events (
    run_id           VARCHAR,
    agent_id         VARCHAR,
    t                INTEGER,
    kind             VARCHAR,
    payload_json     VARCHAR,
    ts               TIMESTAMP,
    schema_version   INTEGER
)
```

There is no sequence column: order comes from `t` and the row order. A file can hold many runs, so filter on `run_id`. For example, the cost of each run:

```sql
SELECT run_id, SUM(json_extract(payload_json, '$.value')::DOUBLE) AS cost_usd
FROM events
WHERE kind = 'metric' AND json_extract_string(payload_json, '$.name') = 'cost_usd'
GROUP BY run_id;
```

## Who writes the file

```mermaid
flowchart TB
    P["synth_game_loop"] -->|events| B["EventBroker"]
    B --> W["persister"]
    W -->|INSERT| D[("DuckDB file")]
    B -->|"while the run is live"| SSE["GET /events"]
    D -->|"after it finishes"| SSE
    D -->|"state at a turn"| F["fork"]
    F -->|"new run"| P
```

The persister is an ordinary consumer of the [event broker](event-broker.md). It reads a run from the first event and stops when the broker closes the run.

| | `persist_to_duckdb` | `persist_to_duckdb_via_sink` |
|---|---|---|
| Used by | Forks | CLI commands, through `MultiRunBrokerSink` |
| Connection | Opens its own | Shares the command's connection |
| Runs per file | One | All runs of the command |

`MultiRunBrokerSink` exists because the CLI's run IDs are created inside the game loop. It opens a broker run and starts a persister the first time it sees a new `run_id`. The CLI keeps the file open until `close_all()` has drained every run.

While a CLI run is being written, `GET /runs` skips its file. `GET /events` answers 503 for a run it cannot find while some file is locked, because the locked file may hold it. With the Redis backend the run is served live from the broker instead.

## Reading finished runs

`stream_cold(db_path, run_id)` opens the file read-only and yields the same `EventEnvelope`s as the broker, numbered from 1 in `ORDER BY t, rowid` order. It always replays the whole run.

The order differs from the live stream in one case. A fork's `fork` and `world_mutation` events carry the parent's turn as `t`, while the child's own turns start at 1. Live, they come first. In a finished replay, they appear just before turn `parent_t` of the child, or at the end if the child is shorter.

## Forking a run

`fork(conn, parent_run_id, parent_t, sink, mutation_fn=None)`:

1. Reads the parent's `turn_start` at `parent_t`, and raises `ForkError` if it is missing or has no state.
2. Restores the world from it and applies `mutation_fn` if given.
3. Emits a `fork` event under a new run ID, with a `mutation_summary` such as `food=200.0→500.0`.
4. Returns `(new_run_id, forked_state)`.

It does not play the new run. The caller passes the state and run ID to `synth_game_loop`, whose turns start again at 1. The web API does this for the dashboard: see [arena web architecture](../web/architecture.md#forks) for the request and [run viewer](../web/run-viewer.md#fork-a-run) for the form.
