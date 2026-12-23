# Event broker

Every arena event travels through an `EventBroker`. Producers publish the events of a run. Consumers read them by sequence number, from the start or from any later point, and keep reading until the run closes. There are two implementations: `InProcessEventBroker` for a single process, and `RedisStreamsBroker` for producers and consumers in different processes. The code is in `packages/evaluation/src/` (`event_broker.py`, `redis_broker.py`, `broker_factory.py`).

## In short

- The broker exists because DuckDB does not let a second process read a file that is being written: live viewers read the broker, and only the persister writes the file ([who publishes and who reads](#who-publishes-and-who-reads)).
- Each event gets a per-run sequence number, so a consumer that reconnects can ask for exactly what it missed ([the protocol](#the-protocol)).
- The default in-process broker needs no services. Watching a CLI run live needs Redis, because the CLI and the web server are separate processes ([configuration](#configuration)).
- Publishers never wait for a slow consumer. The broker keeps 10,000 events per run, and a consumer that falls further behind gets an error instead of a silent gap ([backpressure](#backpressure-and-overflow)).
- **The Redis broker can lose events** when several publishes to one run overlap, so use the in-process broker when the log must be complete ([Redis](#redis)).

For background on logs, offsets and Redis Streams, read [event brokers and Redis Streams](../appendix/02-event-brokers-and-redis-streams.md).

## Who publishes and who reads

| Role | Code | Process |
|---|---|---|
| Producer: arena CLI runs | `MultiRunBrokerSink` in `duckdb_persister.py` | `aoe2-arena` |
| Producer: forks | `create_fork` and `_replay` in `apps/api/src/forks.py`, through `BrokerEventSink` | `aoe2-arena-web` |
| Consumer: DuckDB persister | `persist_to_duckdb`, `persist_to_duckdb_via_sink` | Same as the producer |
| Consumer: live event stream | `GET /events` in `apps/api/src/server.py` | `aoe2-arena-web` |
| Consumer: live run list | `GET /runs` | `aoe2-arena-web` |

The CLI and the web server each build their own broker. With the in-process backend these are unrelated, so the web server sees a CLI run only once it has finished and its DuckDB file is released. Forks run inside the web server, so they stream live with either backend.

## The protocol

`EventBroker` is a `typing.Protocol`.

| Method | Call | Does |
|---|---|---|
| `open_run(run_id, meta=None)` | sync | Starts a run. Raises `ValueError` if this process already has it open. `meta` is a `RunMeta(label, started_at)` |
| `publish(run_id, event)` | async | Appends the event and returns its `Seq`. Raises `RuntimeError` if the run is not open here, `ValueError` if `event.run_id` differs |
| `stream(run_id, from_seq=Seq(0))` | async iterator | Yields every `EventEnvelope` with `seq >= from_seq`, then follows new ones. Returns once the run is closed and everything is delivered |
| `close_run(run_id)` | sync | Marks the run finished. Open streams drain and return |
| `reap(run_id)` | sync | Drops everything kept for the run. Raises `ValueError` if it is still open |
| `is_open(run_id)` | sync | True if this process opened the run and has not closed it |
| `is_open_remote(run_id)` | async | True if the run is open in any process |
| `live_runs()` | async | Every open run as a `LiveRun(run_id, label, started_at, n_events)` |

`Seq` starts at 1 for each run and increases by one per publish. It is not `Event.t`, the turn number, which several events share. An `EventEnvelope` is `(run_id, seq, event)`: the event itself carries no sequence number, and neither does the DuckDB table.

`is_open` guards a producer's own publishes. A consumer needs `is_open_remote`: the web server uses it to choose between the live stream and the DuckDB file.

## Run lifecycle

```mermaid
stateDiagram-v2
    [*] --> Open: open_run
    Open --> Open: publish
    Open --> Closed: close_run
    Closed --> [*]: reap
    note right of Closed
        streams drain buffered events, then return
    end note
```

| Producer | Opens | Closes | Reaps |
|---|---|---|---|
| `MultiRunBrokerSink` (CLI) | On the first event of a new `run_id`, labelled `race`, `smoke` or `rank` | In `close_all()`, after waiting for pending publishes | In `close_all()`, once every persister has finished |
| `create_fork` (web API) | Before publishing the fork event, without a label | When the replay ends or fails | 30 minutes after closing, checked every 15 minutes |

The game loop emits events synchronously, and publishing is async, so both sinks start one task per event. Publishing to a closed run raises, so a producer must let those tasks finish first. `MultiRunBrokerSink` waits for all of them. The fork replay only yields to the event loop twice, which is enough for the in-process broker but does not wait for Redis round trips, so a fork's last events can be lost there.

## Two implementations

| | `InProcessEventBroker` | `RedisStreamsBroker` |
|---|---|---|
| Storage per run | A `deque` of at most 10,000 events | A Redis stream trimmed to about 10,000 entries |
| `Seq` source | A counter | `INCR`, reused as the stream ID `<seq>-0` |
| Waiting for events | An `asyncio.Event` per waiting stream | `XREAD BLOCK 100` in a loop |
| Open in another process | Not visible | The `arena:run:<id>:open` key, which expires after 6 hours |
| Needs | Nothing | The `redis` package and a Redis server |

### In-process

All state lives in dictionaries keyed by run. It is correct only while every caller shares one asyncio event loop: `publish` then runs to completion between a consumer's awaits, so `stream` needs to check for lost events only when it wakes. Moving the broker to a thread pool would break this.

### Redis

| Key | Type | Content |
|---|---|---|
| `arena:run:<id>:open` | string, 6 h TTL | JSON label and start time, or `1` when opened without them |
| `arena:run:<id>:seq` | integer | Last assigned `Seq` |
| `arena:run:<id>:events` | stream | One entry per event |

```mermaid
sequenceDiagram
    participant CLI as aoe2-arena
    participant R as Redis
    participant Web as aoe2-arena-web
    CLI->>R: SET open key
    CLI->>R: INCR seq, XADD event
    Web->>R: SCAN open keys
    Note over Web: GET /runs lists the run as running
    loop until empty read and no open key
        Web->>R: XREAD BLOCK 100 from last seq
        R-->>Web: entries
    end
    CLI->>R: DEL open key
```

> **Warning: concurrent publishes to one run can lose events.** `publish` sends `INCR` and then `XADD` as two round trips. When several publishes are in flight, a higher `Seq` can arrive first, and Redis rejects the lower ID. The game loop emits several events per turn without waiting in between, so this happens in normal use: against a local Redis, 40 events emitted four per turn left 22 or 23 rows in DuckDB, while the in-process broker kept all 40. The only sign is a log line, `Task exception was never retrieved`. The contract tests miss it because they await each publish.

Two more behaviours to know when operating it:

- **CLI runs leave keys behind.** `open_run`, `close_run` and `reap` are synchronous, so they only queue their Redis commands until the next async call. The CLI exits right after `reap`, so the `:events` and `:seq` keys of every CLI run stay, with no expiry. [Clean them up](../runbooks/redis-broker-ops.md#clean-up-leftover-run-keys).
- **A cancelled stream drops idle connections.** Cancelling a blocked `XREAD` can leave an unread reply on its connection (redis-py issue #2624), which the next command would read as its own.

## Backpressure and overflow

When a run holds 10,000 events, the next publish evicts the oldest. A stream whose next event is gone raises `BrokerOverflowError(run_id, requested_seq, available_from)`. Asking for a `from_seq` that is already gone raises the same error.

| Consumer | On overflow |
|---|---|
| `GET /events` | Sends `event: overflow` with `{"available_from": N}` and ends the response. A client can resume with `from_seq=N` and accept the gap |
| Dashboard | Ignores the `overflow` message and shows the run as complete with the events it has |
| DuckDB persister | Does not catch it, so its task fails |

## Configuration

`make_broker()` in `broker_factory.py` is the only code that reads these variables.

| Variable | Default | Effect |
|---|---|---|
| `ARENA_BROKER_BACKEND` | `inprocess` | `inprocess` or `redis`. Any other value, including an empty one, raises `ValueError` |
| `REDIS_URL` | unset | Connection URL for the Redis backend. Takes priority |
| `REDIS_PASSWORD` | unset | Without `REDIS_URL`, the URL is `redis://:<password>@localhost:6379/0`. With neither, it has no password |

The password goes into the URL unescaped, so one that contains `/`, `#`, `?` or `%` breaks the connection. Use a hex password or set `REDIS_URL`.

The justfile loads `.env`, and the `-redis` recipes (`arena-web-dev-redis`, `arena-race-redis`, `arena-rank-redis`) set the backend. The steps are in [switching the broker backend](../runbooks/switching-broker-backend.md).

## Metrics

`GET /metrics` returns `events_published`, `events_streamed`, `streams_dropped` (overflow errors) and `runs_open`. The counters belong to the web server process, so with Redis they cover its forks and streams but not CLI publishes. [Debugging a stuck fork](../runbooks/debug-stuck-fork.md) uses them.

## Tests

`tests/test_event_broker.py` runs one contract suite against both implementations, with `fakeredis` standing in for Redis. `tests/test_redis_broker_cross_process.py` needs a real Redis and is skipped without one; the nightly `arena-integration.yml` workflow runs it.

## Related

- [ADR 0001: broker-first architecture](../adr/0001-broker-first-architecture.md)
- [ADR 0002: Redis Streams for cross-process](../adr/0002-redis-streams-for-cross-process.md)
