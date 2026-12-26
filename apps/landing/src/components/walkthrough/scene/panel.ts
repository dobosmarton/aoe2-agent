import { childOf, el } from "./labels";
import { type Command, ICONS, NEEDS_HOUSES, OBJECTS, type ObjectKind, type Selectable, type Stat } from "./selectable";

// The game's bottom panel for the selected object: the wood panel with its command
// buttons (a picture; nothing here takes a command) and the cloth panel with its name,
// portrait and values. Positions are the game's own, in units of its layout file
// (`--u` in globals.css is one of them on screen).

/** What the panel calls the player; the recorded name stays private. */
const OWNER = "AoE2 agent (Magyars)";

const DROP_OFF: Command = { icon: "drop_off", column: 0, row: 1 };

export type PanelContent = {
  selected: Selectable;
  load: { icon: string; amount: number } | null;
  /** The population is at its limit, so the Town Center's next villager waits. */
  needsHouses: boolean;
};

export type Panel = {
  /** Loads the panel's art, before it first shows. */
  preload: () => void;
  show: (content: PanelContent) => void;
  hide: () => void;
  dispose: () => void;
};

const icon = (name: string, className = ""): string => {
  const cell = ICONS.cells[name] ?? 0;

  return `<i class="wt-icon ${className}" style="--col: ${cell % ICONS.columns}; --row: ${Math.floor(cell / ICONS.columns)}"></i>`;
};

const commandButton = ({ icon: name, column, row, state }: Command): string =>
  `<span class="wt-command" style="--x: ${column}; --y: ${row}">${icon(name, state ? `is-${state}` : "")}</span>`;

const statRow = ({ icon: name, value }: Stat): string => `<li>${icon(`stat_${name}`)}<span>${value}</span></li>`;

const portrait = ({ name, icon: picture, health }: (typeof OBJECTS)[ObjectKind]): string => `
  <p class="wt-panel-name">${name}</p>
  ${icon(picture, "wt-portrait")}
  ${health > 0 ? `<span class="wt-panel-bar"></span><p class="wt-panel-health">${health}/${health}</p>` : ""}
`;

export const createPanel = (stage: HTMLElement): Panel => {
  const root = el(
    "wt-panel",
    `<div class="wt-panel-commands"></div>
    <div class="wt-panel-info">
      <div class="wt-panel-object"></div>
      <ul class="wt-panel-stats"></ul>
      <p class="wt-panel-owner"></p>
      <div class="wt-panel-status">${icon("villager_f")}<span>${NEEDS_HOUSES}</span></div>
    </div>`,
  );
  // Screen readers get the selection as one line, not every change of the values.
  const announcer = el("sr-only", "");

  root.hidden = true;
  root.setAttribute("aria-hidden", "true");
  root.style.setProperty("--columns", String(ICONS.columns));
  root.style.setProperty("--rows", String(ICONS.rows));
  announcer.setAttribute("aria-live", "polite");
  stage.append(root, announcer);

  const commands = childOf(root, ".wt-panel-commands");
  const object = childOf(root, ".wt-panel-object");
  const stats = childOf(root, ".wt-panel-stats");
  const owner = childOf(root, ".wt-panel-owner");
  const status = childOf(root, ".wt-panel-status");
  let shown = "";
  let shownKind: ObjectKind | null = null;

  const writeObject = (kind: ObjectKind, owned: boolean): void => {
    const data = OBJECTS[kind];

    object.innerHTML = portrait(data);
    owner.textContent = owned ? OWNER : "";
    root.toggleAttribute("data-owned", owned);
    announcer.textContent = `${data.name} selected`;
    shownKind = kind;
  };

  const show = ({ selected, load, needsHouses }: PanelContent): void => {
    const { kind, owned } = selected;
    const carried = load && load.amount > 0 ? load : null;
    const waiting = needsHouses && kind === "town_center";
    const key = `${kind} ${carried?.amount ?? 0} ${waiting}`;

    // The panel changes with the selection and the load, not on every frame.
    if (key === shown) {
      return;
    }

    if (kind !== shownKind) {
      writeObject(kind, owned);
    }

    const data = OBJECTS[kind];

    commands.innerHTML = [...data.commands, ...(carried ? [DROP_OFF] : [])].map(commandButton).join("");
    stats.innerHTML = [...data.stats, ...(carried ? [{ icon: carried.icon, value: String(carried.amount) }] : [])].map(statRow).join("");
    status.hidden = !waiting;
    root.hidden = false;
    stage.dataset.selected = "";
    shown = key;
  };

  const hide = (): void => {
    if (shown === "") {
      return;
    }

    delete stage.dataset.selected;
    announcer.textContent = "";
    shown = "";
    shownKind = null;
  };

  return {
    // In the layout but still see-through, the panel makes the browser load its images.
    preload: () => {
      root.hidden = false;
    },
    show,
    hide,
    dispose: () => {
      hide();
      root.remove();
      announcer.remove();
    },
  };
};
