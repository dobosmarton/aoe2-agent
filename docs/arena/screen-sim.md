# Screen simulator

`just screen-sim` lets the agent build a house on a drawn game screen. The capture, the detector, the text reader and the executor are the real ones; only the pictures and the answers to keys and clicks are the model's. In the game of 2026-12-29, 153 of 644 actions failed, most of them between the decision and the click, and the [town simulator](town-sim.md) leaves that part out. The code is in `apps/agent/src/screen_sim/`.

It is a small trial: one scene and one order.

## In short

- The village is drawn from the game's own sprites, at the size of a Mac game (3024x1898), and its villagers work and walk ([what is drawn](#what-is-drawn)).
- Each view reaches the agent as late as it did in a recorded game. Without that delay the faults that come from an old view would never show ([the delay](#the-delay)).
- The code that failed in that game fails here too, and the corrected code passes ([does it find faults](#does-it-find-faults)).
- No model is called that costs money, and nothing is clicked or typed on the real desktop.

## Commands

```bash
just screen-sim                               # 30 villages, about 45 s
just screen-sim --villages 60                 # more villages
just screen-sim --seed 8                      # one village, with everything the agent logs
just screen-sim --seed 8 --show tmp/village   # and a page that shows each input, for a browser
```

The command needs the detector weights (`AOE2_DETECTION_MODEL`). It ends with 1 when fewer than 90% of the orders bring a house:

```text
100% of 30 orders brought a house
  builder found with the key: 10 of 10
  builder found with a click: 20 of 20
villagers trained by mistake: 0
seconds for an order: 4.4
views too old for a click: 20% of 70
```

The page of `--show` has one picture for each key and click. Its boxes are what the agent had found by then, so an empty box beside a villager shows how far the villager walked since.

A seed gives the same village, but not the same run: the agent runs in real time, so the moment of each click differs a little.

## What is drawn

```mermaid
flowchart LR
    V["village<br/>villagers on their rounds"] --> D["drawing<br/>map, panels, resource bar"]
    D -->|picture| E["real capture, detector,<br/>text reader"]
    E --> X["real executor"]
    X -->|"keys, clicks"| S["scene<br/>selection, menu, cursor"]
    S --> V
```

- **The map**: a Town Center, a mill, two camps, nine fields, seven houses, a wood and two kinds of mines. 33 villagers fill a load, carry it to a building and walk back, at the speed measured in the recorded game. In every third village one more stands idle.
- **The panels**: the resource bar with the wood, the population and the idle badge, and the name of what is selected.
- **Keys**: `h` selects the Town Center, `.` an idle villager and nothing when nobody is idle, `q` opens the menu, picks the house or, with the Town Center selected, trains a villager.
- **Clicks**: a click selects what stands in front. A click up to 8 pixels beside a villager still selects it. A house on the cursor is white on free ground and red on taken ground, where a click does nothing.

`desktop.py` stands in for the 3 places where the agent reaches the game: the window, the screen capture and the input library.

## The delay

The detector here waits after its work, for a random time. The times are chosen so that a view is as old on arrival as in the game of 2026-12-29:

| | Recorded | Drawn screen |
|---|---|---|
| Views too old for a click (over 1.5 s) | 21% of 518 | 20% to 26% |

The last line of the output shows the share. On a computer busy with other work it rose to 36%, which makes the test harder than the game was.

## Does it find faults

The same villages were played with the code before and after the correction of the builder selection, 30 on a quiet computer and 45 on a busy one:

| Code | Builder found with the key | Builder found with a click |
|---|---|---|
| Before | 25 of 25 | 33 of 50 |
| After | 25 of 25 | 50 of 50 |

The reasons are those of the recorded game: the villager walked on before the click, or the view was too old. In that game 17 of 38 clicks for a builder selected something else or nothing.

## Limits

- It is one order in one kind of village. Fights, other ages, other buildings and a crowded base are not drawn.
- The detector finds about 3 of 4 villagers here. How that compares with a full base in a game was not measured.
- How far beside a villager a click still selects it in the game is not known. The 8 pixels are generous, so a miss here is a miss there.
- Text is drawn in another font than the game's. The scoreboard, the messages and the marks on the minimap are missing.
- A pass says that the order works on such a screen. A real game stays the last test.
