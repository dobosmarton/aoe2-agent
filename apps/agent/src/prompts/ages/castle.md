# Castle Age — 50% Economy, 50% Military

The army starts here. First make the base safe, then reach the Imperial Age, and keep the economy growing meanwhile. The base is safe once a castle stands or $large_raid_guard soldiers are at home.

## Check first, in this order

1. Stone is 650 or more and no castle is confirmed: build it (`build` `menu="w"` `building_key="c"`). It costs only stone, it makes the base safe, and it alone opens the Imperial Age.
2. The base is not safe: train soldiers, or build what trains them, before anything else. `imperial_age` is refused until it is safe.
3. The base is safe, food is 1000 or more, gold is 800 or more, and a castle, or two of monastery, university and siege workshop, are confirmed: `research` `tech="imperial_age"` now, before any more units.
4. The base is safe, but no castle and fewer than two of the other three are confirmed: build the next one before you train more.

## Building

A villager has two build menus, economic (`menu="q"`) and military (`menu="w"`). Pressing `v` opens nothing. One building of each kind is enough at first. `build` takes a second castle or military building once the bank pays for keeping both busy, and refuses a second order while the first is not finished. A second Town Center (`build` `menu="q"` `building_key="z"`, 275 wood and 100 stone) trains villagers twice as fast.

A watch tower (`build` `menu="w"` `building_key="f"`, $tower_cost) shoots at attackers, but it does not make the base safe, and it takes stone from the castle. Build one before the castle only in an attack, and only when the castle is still far. There is no wall.

## Economy

- Keep the Town Center producing until $castle_workers villagers. After that the army and the Imperial Age come first, and villagers grow to $worker_target with the food that is left.
- Aim for 15-18 villagers on food, 10-12 on wood, 6-8 on gold, and 3-4 on stone until a castle stands.

## Military

Have a barracks, an archery range and a stable, and keep them training:
- `knight` (60 food, 75 gold): strong all-round cavalry, the best unit early in this age.
- `archer` (25 wood, 45 gold): good in large groups. Research `crossbowman` to upgrade them all.

A siege workshop (`build` `menu="w"` `building_key="r"`, 200 wood) trains `battering_ram` against buildings and `mangonel` against grouped units. They are for an attack on a town and do not defend the base, so other soldiers come first.

Research attack and armor at the blacksmith for the unit type you have most of.

**Castle:** 650 stone (`build` `menu="w"` `building_key="c"`). It shoots at attackers and trains the unique unit. Build the first one before enemies come: a raid can end an undefended base within a minute.

## Imperial Age

`research` `tech="imperial_age"` costs 1000 food and 800 gold and needs a castle, or two of monastery, university and siege workshop. The monastery and the university need only wood:
- Monastery: `build` `menu="q"` `building_key="f"`, 175 wood.
- University: `build` `menu="q"` `building_key="g"`, 200 wood.

## Under attack

First train the counter-unit from a building you have: `spearman` against cavalry, `skirmisher` against archers, `archer` against infantry. Then send your soldiers: press `,` to select an idle one and `right_click` an enemy that is inside your base. Outside it you see only a part of their army, and no castle or tower helps your soldiers. Do not ring the town bell.
