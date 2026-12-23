# Arena web API (`arena-web`)

FastAPI backend that lists arena runs, streams their events over SSE and creates forks. The dashboard that uses it is a separate app in `apps/dashboard/`.

## Run it

```bash
just arena-web-dev      # backend on 127.0.0.1:8000
just arena-ui-dev       # dashboard on localhost:5173, in a second terminal
```

Open <http://localhost:5173> and pick a run. If there are none, `just arena-smoke` writes one without an API key.

## Endpoints

| Method and path | Returns |
|---|---|
| `GET /health` | `{"status": "ok"}` |
| `GET /runs` | Open runs from the broker, merged over finished runs from the DuckDB logs |
| `GET /runs/summaries` | End-of-run metrics per finished run |
| `GET /runs/series?db_path=X` | Per-turn resources for every run in one log file |
| `GET /events?run_id=X&from_seq=N` | SSE: live from the broker for an open run, replayed from DuckDB for a finished one |
| `POST /forks` | Starts a child run from a parent run's turn, with optional changes to its state |
| `GET /metrics` | This process's broker counters |

Logs are read from `ARENA_LOGS_ROOT`, by default `logs/arena`. There is no authentication, so do not expose the server to an untrusted network.

## Code

| File in `apps/api/src/` | Holds |
|---|---|
| `server.py` | The app, every endpoint and the reaper that drops closed forks from the broker |
| `forks.py` | `create_fork` and the background replay |
| `__main__.py` | The `aoe2-arena-web` command (`--host`, `--port`) |

## Before you change it

- The order of steps in `forks.py` (`create_fork` and `_replay`) matters. The docstrings say why; add a test if you reorder anything.
- Live and replayed events must serialize to the same bytes. `test_payload_roundtrip_is_byte_stable` guards this.

## Read more

- [Arena web architecture](../../docs/web/architecture.md)
- [Run viewer](../../docs/web/run-viewer.md)
- [Running locally](../../docs/web/running-locally.md): environment variables and deployment modes
- [Debugging a stuck fork](../../docs/runbooks/debug-stuck-fork.md)
