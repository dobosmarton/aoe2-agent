/**
 * Single source of truth for the sequential reading path through docs/.
 *
 * Hand-curated rather than derived from frontmatter because the docs have
 * no frontmatter. Sections and pages follow the order of docs/index.md, and
 * titles and blurbs are taken from its tables.
 *
 * If `docs/index.md` changes, update this file. A section id is its
 * directory under docs/, a page slug is the filename without `.md`, and a
 * full slug is `<section>/<page>`.
 */

export type SectionId = "agent" | "detection" | "arena" | "web" | "autoresearch";

export interface Page {
  /** Filename under the section directory, without `.md`. */
  slug: string;
  /** Display title for the sidebar and prev/next links. */
  title: string;
  /** One-line description, shown on hover. */
  blurb: string;
}

export interface Section {
  /** Directory name under docs/. */
  id: SectionId;
  /** Full title. */
  title: string;
  pages: Page[];
}

export const SECTIONS: Section[] = [
  {
    id: "agent",
    title: "Gameplay agent",
    pages: [
      {
        slug: "overview",
        title: "Overview",
        blurb: "Roles, the three loops, where it runs, repository layout.",
      },
      {
        slug: "perception",
        title: "Perception",
        blurb: "Window capture, detection, HUD reading, unit ownership, the published frame.",
      },
      {
        slug: "tracking",
        title: "Tracking",
        blurb: "Stable object IDs across frames, camera motion, the Rust tracker.",
      },
      {
        slug: "decision-loops",
        title: "Decision loops",
        blurb: "Who decides what and when: the action catalog, needs, the arbiter, goals, recovery.",
      },
      {
        slug: "actions-and-execution",
        title: "Actions and execution",
        blurb: "From a decision to a verified result: spend checks, building placement, attacks, input, the action ledger, offline replays.",
      },
      {
        slug: "llm-providers",
        title: "LLM providers",
        blurb: "Choosing a vendor and models, the TypeSafe client, cost accounting.",
      },
      {
        slug: "prompts-and-context",
        title: "Prompts and context",
        blurb: "What each role reads per turn, prompt files, cross-game memories.",
      },
      {
        slug: "game-knowledge",
        title: "Game knowledge",
        blurb: "Where the agent's game facts live, and the separate reference database.",
      },
      {
        slug: "configuration",
        title: "Configuration and startup",
        blurb: "Environment variables, startup and run output, what happens when a dependency is missing.",
      },
    ],
  },
  {
    id: "detection",
    title: "Detection",
    pages: [
      {
        slug: "detector",
        title: "Entity detector",
        blurb: "The served YOLO26n model, its 65 classes, thresholds, pre- and postprocessing.",
      },
      {
        slug: "serving-and-evaluation",
        title: "Detector accuracy and serving",
        blurb: "Measured accuracy and its limits, the detection server, model export and registry.",
      },
      {
        slug: "training",
        title: "Training",
        blurb: "Real, synthetic and composite data, training settings, promotion.",
      },
      {
        slug: "labeling",
        title: "Labeling",
        blurb: "Capturing and reviewing real frames, the independent test set.",
      },
      {
        slug: "sprite-extraction",
        title: "Sprite extraction",
        blurb: "Decoding .sld sprites into PNGs for the synthetic generators.",
      },
    ],
  },
  {
    id: "arena",
    title: "Synthetic arena",
    pages: [
      {
        slug: "overview",
        title: "Overview",
        blurb: "The aoe2-arena commands, profiles, how a variant plays, the Docker stack.",
      },
      {
        slug: "world-sim",
        title: "World sim",
        blurb: "The AoE2-lite economy model and what the arena model sees.",
      },
      {
        slug: "town-sim",
        title: "Town simulator",
        blurb: "The agent's real decisions in a modelled town: scenarios, checks, limits.",
      },
      {
        slug: "screen-sim",
        title: "Screen simulator",
        blurb: "The agent's real eyes and hands on a drawn screen: what it draws, what it measures, limits.",
      },
      {
        slug: "ranking",
        title: "Ranking",
        blurb: "Round-robin play over scenarios, Bradley-Terry ratings, bootstrap intervals.",
      },
      {
        slug: "event-broker",
        title: "Event broker",
        blurb: "The EventBroker protocol, in-process and Redis Streams backends, backpressure.",
      },
      {
        slug: "event-log-and-replay",
        title: "Event log and replay",
        blurb: "Event types, the DuckDB log, forking a run.",
      },
    ],
  },
  {
    id: "web",
    title: "Arena web",
    pages: [
      {
        slug: "architecture",
        title: "Architecture",
        blurb: "Endpoints, live and replayed event streams, forks, dashboard routes.",
      },
      {
        slug: "run-viewer",
        title: "Run viewer",
        blurb: "Using the run page: timeline, panels, forking.",
      },
      {
        slug: "running-locally",
        title: "Running locally",
        blurb: "just recipes, the Vite proxy, environment variables, deployment modes.",
      },
    ],
  },
  {
    id: "autoresearch",
    title: "Autoresearch",
    pages: [
      {
        slug: "overview",
        title: "Overview",
        blurb: "Playing and scoring real games, the experiment ledger and merge gate, the prompt tournament.",
      },
      {
        slug: "mutation-and-memory",
        title: "Mutation and memory",
        blurb: "PromptMutator and MemoryChain.",
      },
    ],
  },
];

export interface FlatPage {
  fullSlug: string;
  section: Section;
  page: Page;
}

export const FLAT_PAGES: FlatPage[] = SECTIONS.flatMap((section) =>
  section.pages.map((page) => ({
    fullSlug: `${section.id}/${page.slug}`,
    section,
    page,
  })),
);

const BY_SLUG = new Map(FLAT_PAGES.map((p) => [p.fullSlug, p]));

export function getPage(fullSlug: string): FlatPage | undefined {
  return BY_SLUG.get(fullSlug);
}

export function prevPage(fullSlug: string): FlatPage | undefined {
  const i = FLAT_PAGES.findIndex((p) => p.fullSlug === fullSlug);
  return i > 0 ? FLAT_PAGES[i - 1] : undefined;
}

export function nextPage(fullSlug: string): FlatPage | undefined {
  const i = FLAT_PAGES.findIndex((p) => p.fullSlug === fullSlug);
  return i >= 0 && i < FLAT_PAGES.length - 1 ? FLAT_PAGES[i + 1] : undefined;
}

export function sectionFor(fullSlug: string): Section | undefined {
  return getPage(fullSlug)?.section;
}

/** The docs start page: docs/index.md, the map of every page. */
export const DOCS_HOME = "/docs";

export interface ReferenceGroup {
  title: string;
  /** Pages outside the reading path; `slug` is the full slug. */
  pages: { slug: string; title: string }[];
}

/** Pages to look things up in, below the guide in the sidebar. */
export const REFERENCE_GROUPS: ReferenceGroup[] = [
  {
    title: "Runbooks",
    pages: [
      { slug: "runbooks/deployment", title: "Deployment" },
      { slug: "runbooks/windows-vm-agent-bringup", title: "Start the agent on the Windows VM" },
      { slug: "runbooks/retrain-detector", title: "Retrain the detector" },
      { slug: "runbooks/baseline-experiments", title: "Record a scored game" },
      { slug: "runbooks/redis-broker-ops", title: "Redis broker operations" },
      { slug: "runbooks/switching-broker-backend", title: "Switching the broker backend" },
      { slug: "runbooks/debug-stuck-fork", title: "Debugging a stuck fork" },
    ],
  },
  {
    title: "Decisions",
    pages: [
      { slug: "adr/0001-broker-first-architecture", title: "0001 Broker-first event architecture" },
      { slug: "adr/0002-redis-streams-for-cross-process", title: "0002 Redis Streams for cross-process events" },
      { slug: "adr/0003-basedpyright", title: "0003 basedpyright" },
      { slug: "adr/0004-bradley-terry-ranking", title: "0004 Bradley-Terry ranking" },
      { slug: "adr/0005-arena-ui-stack", title: "0005 Arena UI stack" },
    ],
  },
  {
    title: "Background",
    pages: [
      { slug: "appendix/01-yolo-and-object-detection", title: "YOLO and object detection" },
      { slug: "appendix/02-event-brokers-and-redis-streams", title: "Event brokers and Redis Streams" },
      { slug: "appendix/03-bradley-terry-and-bootstrap", title: "Bradley-Terry and the bootstrap" },
      { slug: "tracker-benchmark", title: "Tracker benchmark" },
      { slug: "glossary", title: "Glossary" },
    ],
  },
];

/** The reference group a page belongs to, if it is not a guide page. */
export function referenceGroupFor(fullSlug: string): ReferenceGroup | undefined {
  return REFERENCE_GROUPS.find((group) => group.pages.some((page) => page.slug === fullSlug));
}
