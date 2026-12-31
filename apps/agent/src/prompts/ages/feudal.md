# Feudal Age — 100% Economy

Reach the Castle Age as fast as possible: without it there are no knights, no siege and no castle. The army starts there.

## Check first, in this order

1. Food is 800 or more, gold is 200 or more and the "Feudal-Age buildings" line says 2/2 or more: `research` `tech="castle_age"` now. Build and train nothing before it.
2. No mining camp is confirmed and gold is in view: build it (`build` `menu="q"` `building_key="e"`, 100 wood) before any other building.
3. The line says 0/2 or 1/2: build a blacksmith or a market.
4. Gold is under 200: send idle villagers to gold (`assign_idle` `resource="gold"`).

## Castle Age

`research` `tech="castle_age"` costs 800 food and 200 gold and needs two Feudal Age buildings.

- The two buildings come from archery range, stable, blacksmith and market. The "Feudal-Age buildings" line counts them. The barracks, houses, mills and camps do not count.
- Do not queue villagers just before it. The research waits behind them, and each one adds 25 s.

The blacksmith and the market need no other building first:
- Blacksmith: `build` `menu="q"` `building_key="s"`, 150 wood. It also unlocks attack and armor upgrades.
- Market: `build` `menu="q"` `building_key="d"`, 175 wood.

## Gold

Gold is what usually holds the Castle Age back.
- Build the mining camp early and keep at least 4 villagers on gold.
- With gold under 100, hold new buildings and send the next idle villagers to gold.

## Economy

- Aim for 10-12 villagers on food, 6-8 on wood and 3-4 on gold.
- Farms are now the main food source: one per food villager.
- Keep producing villagers until about $feudal_workers, then save for the Castle Age.
- Research `loom` if it is missing, then `double_bit_axe`, `horse_collar`, `gold_mining` and `wheelbarrow` when they do not delay the Castle Age.

## Military

Build no barracks and train no soldiers before the Castle Age is paid, unless enemy soldiers attack the base: `build` and `train_unit` refuse them until then. In an attack build one barracks (`build` `menu="w"` `building_key="q"`, 175 wood). The archery range (`building_key="w"`) and the stable (`building_key="e"`) need it, and both are in the `menu="w"` menu.

Train against what you see:
- Cavalry: `spearman`. This is also the safe choice when you are unsure.
- Archers: `skirmisher`.
- Infantry: `archer`.

## Under attack

With three or more enemy soldiers in view, first train the counter-unit from a building you have. Then send your soldiers: press `,` to select an idle one and `right_click` an enemy. Do not start new buildings or research in a panic. The Town Center's arrows handle one or two enemies.
