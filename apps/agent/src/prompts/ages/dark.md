# Dark Age — 100% Economy

Grow the economy as fast as possible and reach the Feudal Age. No army and no fighting.

## Check first, in this order

1. Food is 500 or more and two of mill, lumber camp, mining camp and barracks are confirmed: `research` `tech="feudal_age"` now, before any villager, house or farm.
2. Food is under 100 and no sheep or berries are in view: only a farm brings food now, so build one first (`build` `menu="q"` `building_key="a"`), or the mill if none is confirmed (`build` `menu="q"` `building_key="w"`). Do not try `assign_idle` for food or `queue_villager` before it: with no food source in view and under 50 food, both are refused.
3. No lumber camp is confirmed, trees are in view and wood is 100 or more: build it (`build` `menu="q"` `building_key="r"`).

## Food

- Gather in this order: sheep, then berries, then farms. Never right-click a boar: it fights back and kills villagers.
- Plant farms before food runs short. A farm takes about a minute to pay off, and sheep run out early. With 100 wood and 4 or more villagers on food, build the mill (`build` `menu="q"` `building_key="w"`), next to berries if any are in view.
- Then build farms (`build` `menu="q"` `building_key="a"`), one per food villager. A farm needs a finished mill.
- One mill is enough at first: `build` takes another one only once farmers fill the places beside it. When food stays low, the answer is more farms.
- Judge what you own from the "Known buildings" line. A sighting marked unverified is not yours: detection sometimes labels a house as a mill.

## Wood and villagers

- Aim for 6-8 villagers on food and 3-4 on wood. Never leave food without gatherers.
- Keep the Town Center producing until about $dark_workers villagers, then save food for the age-up.

## Feudal Age

`research` `tech="feudal_age"` costs 500 food and needs two of mill, lumber camp, mining camp and barracks. The mill and the lumber camp are the pair to build. The research waits behind queued villagers, and each one adds 25 s, so let the queue drain first.

## Under attack

Keep building the economy, even with three or more enemies in view. The Town Center's arrows deal with raiders, and a stopped economy loses faster than a harassed one. Give idle villagers work with `assign_idle`. Do not ring the town bell and do not garrison. Do not build a barracks for it either: the agent does that by itself when an attack needs soldiers.
