# Arena web architecture

The arena web stack lets you browse arena runs, watch a live run turn by turn, and fork a run from any turn with a changed world state. It has a FastAPI backend in `apps/api` and a React single-page app in `apps/dashboard`. The agent and the arena CLIs do not need either: both sit on top of the [event broker](../arena/event-broker.md) and the [DuckDB event log](../arena/event-log-and-replay.md).

## In short

- The backend has no database of its own: live runs come from the broker, finished runs from the DuckDB files ([endpoints](#endpoints)).
- One Server-Sent Events endpoint serves both kinds of run in the same format, so the dashboard does not need to know which it is showing ([event stream](#event-stream)).
- A fork copies the state at one turn, applies your changes and plays on with real model calls, so it needs an API key ([forks](#forks)).
- While a fork is running, the run list and finished runs can fail with a 500, which is a known bug ([known problem](#known-problem-the-run-list-fails-during-a-fork)).
- There is no authentication, so keep the backend off untrusted networks.

To start it, see [running locally](running-locally.md). For what the pages show, see [run viewer](run-viewer.md).

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Returns `{"status": "ok"}` |
| `GET` | `/runs` | Every run: live ones first (`status: "running"`), then finished ones (`"complete"`) |
| `GET` | `/runs/summaries` | Per finished run: profile, model cost, turns, final age, population and economy (food plus wood) |
| `GET` | `/runs/series?db_path=X` | Per-turn resources and population for every run in one log file. 404 for a path outside the logs root |
| `GET` | `/events?run_id=X&from_seq=N` | The run's events as Server-Sent Events |
| `POST` | `/forks` | Starts a child run. Returns `child_run_id`, `db_path`, `profile_used` |
| `GET` | `/metrics` | [Broker counters](../arena/event-broker.md#metrics) |

Finished runs are read from `<logs root>/<date>/*.duckdb`. The logs root is `ARENA_LOGS_ROOT`, or `logs/arena` relative to the working directory. A run's label is the file name up to the first `-`, such as `rank`. A file that another process is still writing is skipped, so an unfinished CLI run shows up only through a shared Redis broker.

The app is `apps/api/src/server.py`. At startup, `lifespan` builds the broker, a registry of closed forks and the set of running fork tasks. Every 15 minutes a background task drops the broker buffers of forks that closed more than 30 minutes ago.

## Event stream

```mermaid
sequenceDiagram
    participant UI as Dashboard
    participant API as GET /events
    participant B as EventBroker
    participant L as DuckDB logs
    UI->>API: run_id=X
    API->>B: is_open_remote(X)
    alt run is open
        loop until the run closes
            B-->>API: next event
            API-->>UI: data line
        end
    else run is closed
        API->>L: find the file, read it in order
        L-->>API: all events
        API-->>UI: data lines
    end
    API-->>UI: response ends
```

Each message is `data: <payload_json>`, with a `kind` field that names the event type. There is no `id:` field.

| | Live run | Finished run |
|---|---|---|
| `from_seq` | Honoured | Ignored: always the full replay |
| Ends | When the producer closes the run | After the last row |
| Can fail with | An `event: overflow` message, if the client fell too far behind | 404 if no file holds the run, 503 if a locked file might |

## Forks

A `POST /forks` request (`ForkRequest` in `apps/api/src/forks.py`) has:

| Field | Default | Rule |
|---|---|---|
| `parent_run_id` | required | A finished run |
| `parent_t` | required | A turn the parent recorded |
| `mutation` | empty | Any of `food`, `wood`, `gold`, `stone`, `population`, `pop_cap`, `age`. Other fields are rejected |
| `n_turns` | 10 | 0 to 200 |
| `reason` | empty | Stored on the `world_mutation` event |

```mermaid
sequenceDiagram
    participant UI as Operator panel
    participant API as create_fork
    participant B as EventBroker
    participant P as persister
    participant R as replay task
    UI->>API: POST /forks
    API->>API: read parent state, apply changes
    API->>B: open run, publish fork events
    API->>P: start
    API->>R: start
    API-->>UI: child_run_id
    loop n_turns
        R->>B: publish turn events
        B-->>P: write to the child file
    end
    R->>B: close run
    P-->>R: file complete
```

The replay does not reuse the parent's profile. It always plays `DEFAULT_FORK_PROFILE`: model `gpt-6-luna` on the `openai` wire, prompt variant `strategy`, no temperature. Every turn is a real model call and needs `AOE2_LLM_API_KEY`.

Errors are 404 when the parent is not found, 422 when the turn has no recorded state or the request is invalid, and 500 for anything else. That includes a log file locked by a running CLI command: the parent lookup does not skip locked files. [Debugging a stuck fork](../runbooks/debug-stuck-fork.md) covers each case.

### Known problem: the run list fails during a fork

While a fork is replaying, the backend holds the child's DuckDB file open for writing. DuckDB then refuses a read-only connection to that file from the same process with a `ConnectionException`, and `_connect_read_only` in `server.py` catches only `IOException`. Until the fork finishes:

- `GET /runs` and `GET /runs/summaries` return 500.
- `GET /events` for a finished run, and another `POST /forks`, fail if the scan reaches the child's file before the file it needs. The scan goes newest first, so it usually does.
- The child's own live stream works, because it comes from the broker.

## Dashboard

`apps/dashboard` uses React 19, TanStack Router and Query, Tailwind CSS 4, React Aria Components and Recharts, built with Vite. The reasons are in [ADR 0005](../adr/0005-arena-ui-stack.md).

| Route file in `src/routes/` | URL | Renders |
|---|---|---|
| `index.tsx` | `/` | Redirect to `/runs` |
| `_arena.tsx` | none | The run sidebar around every page below |
| `_arena.runs.index.tsx` | `/runs` | "No run selected" |
| `_arena.runs.$runId.tsx` | `/runs/<runId>?turn=&tab=` | [Run viewer](run-viewer.md) |
| `_arena.experiments.$key.tsx` | `/experiments/<key>` | [Experiment overview](run-viewer.md#compare-the-runs-of-an-experiment) |

The sidebar groups runs that came from one command: finished runs by log file, live runs by label and start time.

## Frontend data flow

| State | Lives in | Examples |
|---|---|---|
| View state | URL search params, so a view can be linked | `?turn=`, `?tab=` |
| Server data | TanStack Query cache (`lib/queries.ts`) | `["runs"]`, `["runs","summaries"]`, `["events",runId]` |
| Drafts | Component state | Fork form, Trace filter |

- **The run list does not poll.** It refetches when the window regains focus, on reload and after a fork.
- **Opening a run always starts a new stream.** `hooks/use-events.ts` turns an `EventSource` into a TanStack Query stream and caches nothing between visits.
- **The stream never reconnects.** An `EventSource` reports a finished response and a dropped connection the same way, so the hook closes it and shows Complete either way. A connection that never opened shows Error. An overflow also shows as Complete.

## Landing site

`apps/landing` is a separate static site built with Astro, React islands and Pagefind search. It publishes every Markdown file under `docs/` and renders the Mermaid diagrams at build time. A push to `main` that touches `docs/` or `apps/landing/` deploys it to [aoe2.martondobos.com](https://aoe2.martondobos.com) through `.github/workflows/deploy-web.yml`. It does not talk to the arena API: the dashboard screenshots on its home page are captured beforehand with `just capture-screenshots`.
