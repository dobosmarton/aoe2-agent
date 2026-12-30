// What the agent has reached so far, for the "Current state" section of the home page.
// To update it, add a milestone with its date and set the next one. An age counts when
// the screen first showed it in a game that the agent played from the start, and a win
// counts once for each level of the computer players.

export type Milestone = { name: string; date: string; isWin?: boolean };

export const MILESTONES: Milestone[] = [
  { name: "Dark Age", date: "2026-03-18" },
  { name: "Feudal Age", date: "2026-04-25" },
  { name: "Castle Age", date: "2026-11-13" },
  { name: "Imperial Age", date: "2026-12-12" },
  { name: "Beat Easy AI", date: "2026-12-24", isWin: true },
  { name: "Beat Standard AI", date: "2026-12-28", isWin: true },
  { name: "Beat Moderate AI", date: "2026-12-30", isWin: true },
];

export const NEXT_MILESTONE = "Beat Hard AI";

type Fact = { label: string; value: string; note: string };

export const FACTS: Fact[] = [
  { label: "First win against Moderate AI", value: "49 minutes", note: "Alone against four computer players" },
  { label: "Fastest Imperial Age", value: "21 minutes", note: "From the start of the game" },
  { label: "Next level", value: "Hard AI", note: "Not beaten yet" },
];
