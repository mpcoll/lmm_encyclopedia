/**
 * "Check your understanding" questions, one file per section in src/data/quizzes/<section>.ts, keyed by page
 * slug. Each question has 3 or 4 options, exactly one correct, and every option says why it is right or wrong.
 * Pages show them with <Quiz /> (placed just before "Key references").
 */
export interface QuizOption {
  text: string;
  correct?: boolean;
  /** Why this option is right or wrong: one or two sentences. */
  why: string;
}

export interface QuizItem {
  q: string;
  options: QuizOption[];
}

export type SectionQuizzes = Record<string, QuizItem[]>;

const modules = import.meta.glob<{ default: SectionQuizzes }>('./quizzes/*.ts', { eager: true });

/** All questions keyed by topic id, e.g. 'analysis/glm-intro'. */
export const quizzes: Record<string, QuizItem[]> = Object.fromEntries(
  Object.entries(modules).flatMap(([path, mod]) => {
    const section = path.split('/').pop()!.replace(/\.ts$/, '');
    return Object.entries(mod.default).map(([slug, items]) => [`${section}/${slug}`, items]);
  }),
);
