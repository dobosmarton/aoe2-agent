// What the agent has reached so far, for the "Current state" section of the home page.
// To update it, add a milestone with its date and set the next one. An age counts when
// the screen first showed it in a game that the agent played from the start.

export type Milestone = { name: string; date: string; isWin?: boolean };

export const MILESTONES: Milestone[] = [
  { name: "Dark Age", date: "2026-03-18" },
  { name: "Feudal Age", date: "2026-04-25" },
  { name: "Castle Age", date: "2026-11-13" },
  { name: "Imperial Age", date: "2026-12-12" },
  { name: "First win", date: "2026-12-24", isWin: true },
];

export const NEXT_MILESTONE = "Beat a harder AI";

type Fact = { label: string; value: string; note: string };

export const FACTS: Fact[] = [
  { label: "First win", value: "44 minutes", note: "Alone against four computer players" },
  { label: "Fastest Imperial Age", value: "25 minutes", note: "From the start of the game" },
  { label: "Plays against", value: "Easy AI", note: "Harder levels come next" },
];
