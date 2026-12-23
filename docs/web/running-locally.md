# Running the arena web stack locally

The backend (`apps/api`) runs with uv and the dashboard (`apps/dashboard`) with Bun. Both start from `justfile` recipes in the repo root.

## In short

- Two commands replay finished runs: `just arena-web-dev` and `just arena-ui-dev` ([replay finished runs](#replay-finished-runs)).
- No runs yet? `just arena-smoke` writes one without an API key.
- Watching a CLI run while it plays needs Redis, because the CLI and the backend are separate processes ([watch a CLI run live](#watch-a-cli-run-live)).
- Only forking needs `AOE2_LLM_API_KEY`; browsing does not.

## Replay finished runs

```bash
just arena-smoke          # optional: writes a run with a mock model
just arena-web-dev        # terminal 1: backend on 127.0.0.1:8000
just arena-ui-dev         # terminal 2: dashboard on localhost:5173
```

Open `http://localhost:5173`. This is also enough to watch forks you create in the dashboard, because they run inside the backend.

To check the backend without the UI:

```bash
curl -s localhost:8000/health
curl -s localhost:8000/runs | jq length
curl -sN "localhost:8000/events?run_id=<run_id>" | head -3
```

## Watch a CLI run live

Compose does not publish the Redis port, so first [add the port mapping](../runbooks/redis-broker-ops.md#reach-redis-from-the-host). Then:

```bash
just arena-infra-up          # docker compose stack, including Redis
just arena-web-dev-redis     # backend on the Redis broker
just arena-ui-dev
just arena-rank-redis        # or arena-race-redis
```

The recipes load `.env`, and the broker builds its URL from `REDIS_PASSWORD`. The sidebar does not poll: a run started after the page loaded appears on reload or when the window regains focus. Read about [lost events on Redis](../arena/event-broker.md#redis) before relying on the log of such a run.

## Recipes

| Recipe | Does |
|---|---|
| `just arena-web-dev [port]` | Starts the backend, by default on port 8000 |
| `just arena-web-dev-redis [port]` | Same, on the Redis broker |
| `just arena-ui-install` | Runs `bun install` for the dashboard and the landing site. The recipes below run it for you |
| `just arena-ui-dev` | Starts the dashboard dev server |
| `just arena-web-build` | Builds the dashboard into `apps/dashboard/dist/` |
| `just landing-dev`, `just landing-build` | Starts or builds the [landing site](architecture.md#landing-site), which needs no backend |
| `just capture-screenshots` | Takes the dashboard screenshots for the landing page, starting the backend and dashboard if needed |

`bun run typecheck` and `bun run lint` work inside `apps/dashboard`. CI runs the typecheck and the build.

## Environment variables

| Variable | Read by | Default | Effect |
|---|---|---|---|
| `ARENA_LOGS_ROOT` | backend | `logs/arena` in the working directory | Where logs are read and fork logs written |
| `ARENA_WEB_CORS_ORIGINS` | backend | `http://localhost:5173,http://localhost:8000` | Allowed browser origins, comma-separated |
| `ARENA_BROKER_BACKEND`, `REDIS_URL`, `REDIS_PASSWORD` | backend, CLIs | in-process broker | See [broker configuration](../arena/event-broker.md#configuration) |
| `AOE2_LLM_API_KEY` | backend | empty | Model calls of a fork |
| `VITE_API_BASE_URL` | dashboard | empty, meaning same origin | Backend origin for every API call. Set it in `apps/dashboard/.env.local`; Vite builds it into the bundle |
| `SITE_URL` | landing | a placeholder | Canonical URL. The deploy workflow sets it |

## Dev proxy

In development the dashboard calls the API with relative URLs, and Vite proxies `/runs`, `/events`, `/forks` and `/health` to port 8000. `/metrics` is not proxied.

`/runs` is both an API path and a page. The proxy tells them apart by the `Accept` header: a request for `text/html` gets the app, anything else goes to the backend. Without that rule, reloading a run page would show raw JSON.

## Other setups

| Setup | Backend | Dashboard |
|---|---|---|
| Backend on another host | `uv run --package arena-web aoe2-arena-web --host 0.0.0.0`, with the dashboard's origin in `ARENA_WEB_CORS_ORIGINS` | `VITE_API_BASE_URL=http://<host>:8000`, then `just arena-ui-dev` |
| Static build | Either of the above | `just arena-web-build`, then serve `apps/dashboard/dist/` from a static server |

The backend does not serve the built bundle. Either build with `VITE_API_BASE_URL` set and allow that origin, or put both behind one reverse proxy. The proxy needs the same `Accept` rule for `/runs` and a fallback to `index.html` for page URLs. The backend has no authentication, so do not expose it to an untrusted network.
