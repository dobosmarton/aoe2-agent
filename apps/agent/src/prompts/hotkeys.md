## Hotkey Reference

### Navigation & Selection
- NEVER press Escape: with nothing to cancel it OPENS the game menu and pauses
  the game. To clear an open build menu or placement ghost, press H (select
  TC) instead — switching selection cancels them.
- Coordinates go stale when the camera moves: after pressing `.`, `,` or H,
  never click x/y computed from the previous frame — name a target_class or
  target_id instead (the executor resolves it against the fresh view).
- H: Go to Town Center
- .: Select next idle villager (moves camera)
- ,: Select next idle military unit (moves camera)
- Space: Go to selected object
- Home: Go to last notification
- Shift-.: Select ALL idle villagers
- Ctrl-,: Select ALL idle military units (60 at most)
- Shift-,: Select ALL military units, also those that fight (60 at most)
- Alt-,: Select ALL military units on the screen
- Ctrl-B: Go to Barracks
- Ctrl-A: Go to Archery Range
- Ctrl-L: Go to Stable
- Ctrl-Z: Go to Lumber Camp
- Ctrl-I: Go to Mill
- Ctrl-G: Go to Mining Camp
- Ctrl-M: Go to Market
- Ctrl-Y: Go to Monastery
- Ctrl-S: Go to Blacksmith
- Ctrl-K: Go to Siege Workshop
- Ctrl-U: Go to University
- Ctrl-V: Go to Castle

### Town Center (after pressing H)
- Q: Queue Villager (50 food)
- B: Ring Town Bell. Do not press it: it stops the whole economy
- Z: Research Age Up
- A: Research Loom (50 gold)
- S: Research Wheelbarrow / Hand Cart (175 food + 50 wood, Feudal)
- V: All Back to Work (sends out the villagers of this and all nearby buildings)
- F: Go Back to Work (this building only)

### Economy technologies

Prefer the `research` composite over these presses: it goes to the building,
presses the key, and REPORTS BACK whether the cost actually left your resources.
A raw press cannot tell a working button from a greyed-out one.

Each one needs its building STANDING — the go-to key selects nothing otherwise.

| tech | building | go to | key | cost |
| --- | --- | --- | --- | --- |
| feudal_age | Town Center | H | Z | 500 food |
| castle_age | Town Center | H | Z | 800 food + 200 gold |
| imperial_age | Town Center | H | Z | 1000 food + 800 gold |
| loom | Town Center | H | A | 50 gold |
| wheelbarrow | Town Center | H | S | 175 food + 50 wood |
| hand_cart | Town Center | H | S | 300 food + 200 wood |
| horse_collar | Mill | Ctrl-I | Q | 75 food + 75 wood |
| heavy_plow | Mill | Ctrl-I | Q | 125 food + 125 wood |
| crop_rotation | Mill | Ctrl-I | Q | 250 food + 250 wood |
| double_bit_axe | Lumber Camp | Ctrl-Z | Q | 100 food + 50 wood |
| bow_saw | Lumber Camp | Ctrl-Z | Q | 150 food + 100 wood |
| two_man_saw | Lumber Camp | Ctrl-Z | Q | 300 food + 200 wood |
| gold_mining | Mining Camp | Ctrl-G | Q | 100 food + 75 wood |
| gold_shaft_mining | Mining Camp | Ctrl-G | Q | 175 food + 75 wood |
| stone_mining | Mining Camp | Ctrl-G | W | 100 food + 75 wood |
| stone_shaft_mining | Mining Camp | Ctrl-G | W | 175 food + 75 wood |

hand_cart, heavy_plow, bow_saw, gold_shaft_mining and stone_shaft_mining need the
Castle Age; crop_rotation and two_man_saw the Imperial Age. Each takes the slot of
the one before it, once that one is finished.

feudal_age needs 2 Dark-Age buildings standing (for example mill and lumber
camp; barracks and mining camp also qualify, but houses do not). castle_age
needs 2 Feudal-Age buildings standing (archery range, stable,
blacksmith, or market; the Dark-Age barracks does not count). imperial_age needs
a castle, or 2 other Castle-Age buildings standing (siege workshop, monastery,
university).

### Military, blacksmith, university and castle upgrades

Each one needs its building standing. An upgrade of a unit line (for example
long_swordsman after man_at_arms) appears in the same slot once the one before
it is finished, so buy them in order.

| tech | building | go to | key | cost | age |
| --- | --- | --- | --- | --- | --- |
| man_at_arms | Barracks | Ctrl-B | A | 100 food + 40 gold | Feudal Age |
| long_swordsman | Barracks | Ctrl-B | A | 150 food + 65 gold | Castle Age |
| two_handed_swordsman | Barracks | Ctrl-B | A | 200 food + 100 gold | Imperial Age |
| champion | Barracks | Ctrl-B | A | 650 food + 350 gold | Imperial Age |
| pikeman | Barracks | Ctrl-B | S | 160 food + 90 gold | Castle Age |
| halberdier | Barracks | Ctrl-B | S | 300 food + 600 gold | Imperial Age |
| arson | Barracks | Ctrl-B | C | 75 food + 25 gold | Castle Age |
| crossbowman | Archery Range | Ctrl-A | A | 175 food + 100 gold | Castle Age |
| arbalester | Archery Range | Ctrl-A | A | 450 food + 350 gold | Imperial Age |
| elite_skirmisher | Archery Range | Ctrl-A | S | 230 wood + 130 gold | Castle Age |
| thumb_ring | Archery Range | Ctrl-A | Z | 300 food + 250 wood | Castle Age |
| light_cavalry | Stable | Ctrl-L | A | 150 food + 50 gold | Castle Age |
| hussar | Stable | Ctrl-L | A | 500 food + 600 gold | Imperial Age |
| cavalier | Stable | Ctrl-L | S | 300 food + 300 gold | Imperial Age |
| paladin | Stable | Ctrl-L | S | 1300 food + 750 gold | Imperial Age |
| bloodlines | Stable | Ctrl-L | Z | 150 food + 100 gold | Feudal Age |
| husbandry | Stable | Ctrl-L | X | 150 food | Castle Age |
| forging | Blacksmith | Ctrl-S | Q | 150 food | Feudal Age |
| iron_casting | Blacksmith | Ctrl-S | Q | 220 food + 120 gold | Castle Age |
| blast_furnace | Blacksmith | Ctrl-S | Q | 275 food + 225 gold | Imperial Age |
| scale_mail_armor | Blacksmith | Ctrl-S | W | 100 food | Feudal Age |
| chain_mail_armor | Blacksmith | Ctrl-S | W | 200 food + 100 gold | Castle Age |
| plate_mail_armor | Blacksmith | Ctrl-S | W | 300 food + 150 gold | Imperial Age |
| scale_barding_armor | Blacksmith | Ctrl-S | E | 150 food | Feudal Age |
| chain_barding_armor | Blacksmith | Ctrl-S | E | 250 food + 150 gold | Castle Age |
| plate_barding_armor | Blacksmith | Ctrl-S | E | 350 food + 200 gold | Imperial Age |
| fletching | Blacksmith | Ctrl-S | A | 100 food + 50 gold | Feudal Age |
| bodkin_arrow | Blacksmith | Ctrl-S | A | 200 food + 100 gold | Castle Age |
| bracer | Blacksmith | Ctrl-S | A | 300 food + 200 gold | Imperial Age |
| padded_archer_armor | Blacksmith | Ctrl-S | S | 100 food | Feudal Age |
| leather_archer_armor | Blacksmith | Ctrl-S | S | 150 food + 150 gold | Castle Age |
| ring_archer_armor | Blacksmith | Ctrl-S | S | 250 food + 250 gold | Imperial Age |
| capped_ram | Siege Workshop | Ctrl-K | A | 300 food | Castle Age |
| siege_ram | Siege Workshop | Ctrl-K | A | 1000 food | Imperial Age |
| onager | Siege Workshop | Ctrl-K | S | 800 food + 500 gold | Imperial Age |
| siege_onager | Siege Workshop | Ctrl-K | S | 1450 food + 1000 gold | Imperial Age |
| heavy_scorpion | Siege Workshop | Ctrl-K | D | 800 food + 750 wood | Imperial Age |
| masonry | University | Ctrl-U | Q | 150 food + 175 wood | Castle Age |
| architecture | University | Ctrl-U | Q | 300 food + 200 wood | Imperial Age |
| treadmill_crane | University | Ctrl-U | W | 200 wood + 50 stone | Castle Age |
| ballistics | University | Ctrl-U | R | 300 wood + 175 gold | Castle Age |
| chemistry | University | Ctrl-U | T | 300 food + 200 gold | Imperial Age |
| siege_engineers | University | Ctrl-U | A | 500 food + 600 wood | Imperial Age |
| murder_holes | University | Ctrl-U | S | 200 food + 100 stone | Castle Age |
| heated_shot | University | Ctrl-U | E | 350 food + 100 gold | Castle Age |
| elite_unique_unit | Castle | Ctrl-V | A | read from its help panel | Imperial Age |
| hoardings | Castle | Ctrl-V | Z | 400 food + 400 wood | Imperial Age |
| sappers | Castle | Ctrl-V | X | 400 food + 200 wood | Imperial Age |
| conscription | Castle | Ctrl-V | C | 150 food + 150 gold | Imperial Age |

### Villager Build — Economic (select villager, press Q)
- Q: House (25 wood)
- W: Mill (100 wood)
- E: Mining Camp (100 wood)
- R: Lumber Camp (100 wood)
- A: Farm (60 wood) — ONLY when a Mill exists; without a Mill this slot is the OUTPOST (pressing A builds a tower!)
- S: Blacksmith (150 wood)
- D: Market (175 wood)
- F: Monastery (175 wood)
- G: University (200 wood, Castle Age)
- Z: Town Center (275 wood + 100 stone, Castle Age)

### Villager Build — Military (select villager, press W)
- Q: Barracks (175 wood)
- W: Archery Range (175 wood)
- E: Stable (175 wood)
- R: Siege Workshop (200 wood)
- C: Castle (650 stone, Castle Age)
- F: Tower (125 stone + 35 wood, Feudal Age)

### Unit Commands (when unit is selected)
- A: Drop Off Resources
- G: Stop
- T: Garrison into building
- E: Repair (villagers only)

### Barracks Units (after Ctrl-B)
- Q: Militia-line
- W: Spearman-line
- R: Eagle Warrior

### Archery Range Units (after Ctrl-A)
- Q: Archer-line
- W: Skirmisher
- E: Cavalry Archer
- R: Hand Cannoneer

### Stable Units (after Ctrl-L)
- Q: Scout Cavalry / Hussar
- W: Knight-line
- E: Camel Rider
- R: Battle Elephant

### Siege Workshop Units (after Ctrl-K)
- Q: Battering Ram
- W: Mangonel / Onager
- E: Scorpion
- R: Bombard Cannon
- V: Siege Tower

### Castle (after Ctrl-V)
- Q: Unique Unit (which unit, and its price, depend on the civilization; the agent reads both from the help panel)
- W: Trebuchet
- E: Petard

### Monastery (after Ctrl-Y)
- Q: Monk

### Market (after Ctrl-M)
- Q: Trade Cart
- C: Buy 100 Food
- X: Buy 100 Wood
- V: Buy 100 Stone
- D: Sell 100 Food
- S: Sell 100 Wood
- F: Sell 100 Stone

### Mill (after Ctrl-I)
- R: Reseed Farm
- T: Toggle Auto Farm Reseeding

### Military Stances (when military unit selected)
- G: Auto Scout (scout explores map automatically)
- R: Attack Move
- Q: Patrol
- D: Stand Ground
- S: Defensive stance
- A: Aggressive stance
