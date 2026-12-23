# Run viewer

The run viewer is the dashboard page at `/runs/<runId>`. It replays a finished run or follows a live one, lets you step through its turns, and is where you create forks and compare them with their parent. To start the dashboard, see [running locally](running-locally.md).

## In short

- Drag the timeline to any turn, and the World and Trace tabs follow; without a chosen turn the page follows the newest one ([choose a turn](#choose-a-turn)).
- The turn and tab are in the URL, so a link opens exactly what you see.
- World shows the state, Trace every event, Diff a fork beside its parent, and Operator the form that creates a fork ([the four tabs](#the-four-tabs)).
- Click a group header in the sidebar to compare all runs of a `race` or `rank` by age, population, economy and cost ([compare the runs of an experiment](#compare-the-runs-of-an-experiment)).

## Page layout

| Area | Shows |
|---|---|
| Sidebar | Every run, grouped by the command that produced it |
| Header | Run ID, total model cost, event count and stream status |
| Sibling strip | The other runs of the same command, one click away. Hidden for a single run |
| Tabs | World, Trace, Diff, Operator |
| Timeline | The turn slider. It sits outside the tabs, so the turn survives a tab switch |

The status is Connecting, Streaming, Complete or Error. Everything on the page except the sidebar and sibling strip comes from one event stream, `GET /events?run_id=<runId>`.

## Choose a turn

The URL carries `?turn=<n>` and `?tab=<world|trace|diff|operator>`. With no `turn`, the page shows the newest turn and moves forward as events arrive. Moving the slider pins a turn. Switching to another run unpins it. Dragging does not fill the browser history.

## The four tabs

| Tab | Shows | Code in `apps/dashboard/src/panels/` |
|---|---|---|
| World | Resources over time, population against cap, villagers queued, current age or turns left in an age-up, building counts | `world.tsx` |
| Trace | Every event, grouped by turn. A row expands to the full JSON payload | `trace.tsx` |
| Diff | A fork's parent, what was changed, and both states side by side | `diff.tsx` |
| Operator | The form that forks this run | `operator.tsx` |

In Trace, the filter bar switches each of the nine event kinds on or off, shows how many arrived, and doubles as the colour legend. Choosing a turn scrolls to it; new events do not.

A fork's own `fork` and `world_mutation` events move. While the child is live they are in turn 0. Once it has finished, they are at the end of the turn before the parent's fork turn, because the log [sorts them by the parent's turn number](../arena/event-log-and-replay.md#reading-finished-runs).

## Fork a run

1. Open a finished run, choose the turn to branch from, and open **Operator**.
2. Fill in the form. Choose the turn first: moving the timeline resets the form.

   | Field | Default |
   |---|---|
   | Fork at turn | The selected turn |
   | Replay N turns | 10, at most 200 |
   | Reason | Empty. Recorded only if you also change a value |
   | Food, wood, gold, stone, population, pop cap, age | Blank, which keeps the parent's value |

3. Check the mutation summary, then press **Spawn fork**. The replay makes one real model call per turn.

The child page opens and streams live. A failed request shows the server's message next to the button.

The page opens late, and the sidebar can show "Could not load runs", because the run list [fails while a fork is running](architecture.md#known-problem-the-run-list-fails-during-a-fork). Reload once the fork has finished.

## Compare a fork with its parent

The **Diff** tab of a fork shows the parent run and turn, the changed fields, and two state cards: the parent at the fork turn and the child at its first turn. **Open parent run** goes to the parent. A run that is not a fork shows an empty state.

The parent's events come over a second stream, with its own status badge. That stream can show an error while the fork is still running, for the same reason as above.

## Compare the runs of an experiment

The group header of a multi-run command opens `/experiments/<key>` (`experiment-overview.tsx`):

| Section | Shows |
|---|---|
| Leaderboard | Runs by final age, then population, then economy: the order [ranking](../arena/ranking.md#scoring-a-race) uses. Click a row to open the run |
| Comparison bars | Final population and total model cost, with the winner and the cheapest highlighted |
| Resources over time | Food, wood, gold and stone, averaged per turn across each profile's runs |

It reads finished log files only, so a command that is still running shows "No finalized metrics yet". It does not show Bradley-Terry ratings: `aoe2-arena rank` prints those in the terminal.
