const WORDS_PER_MINUTE = 230;

/** Reading time of a markdown source, in whole minutes. */
export const readMinutes = (markdown: string): number => {
  const words = markdown.split(/\s+/).filter(Boolean).length;

  return Math.max(1, Math.round(words / WORDS_PER_MINUTE));
};
