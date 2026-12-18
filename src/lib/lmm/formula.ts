/**
 * Parser for lme4-style model formulas, e.g.
 *   rt ~ cond * group + (1 + cond | subj) + (1 | item)
 *   y ~ x + (1 | school/class)
 *   Reaction ~ Days + (Days || Subject)
 *
 * Supported, with R's meaning: + - * : / and parentheses, 1 / 0 / -1 for the intercept, random-effect terms
 * (lhs | g) and (lhs || g), grouping by g1:g2 (interaction) and g1/g2 (nesting). Not supported: functions of
 * variables (log(x), I(x^2), poly()), ^, %in%, offsets. Create transformed columns in the data instead.
 */

/** A model term: the variables it multiplies, e.g. ['A', 'B'] for A:B. The empty term is the intercept. */
export type Term = string[];

export interface TermSet {
  intercept: boolean;
  /** Non-intercept terms, in R's order: by interaction order, then by first appearance. */
  terms: Term[];
}

export interface RandomTerm {
  /** The left-hand side: which effects vary between levels of the grouping factor. */
  lhs: TermSet;
  /** Grouping variables, combined by interaction, e.g. ['class', 'school'] for class:school. */
  group: string[];
  /** Name used in output, as lme4 writes it: 'subj', 'class:school'. */
  groupName: string;
}

export interface ParsedFormula {
  response: string;
  fixed: TermSet;
  random: RandomTerm[];
  /** Every variable in the formula, in order of first appearance (used to order variables inside terms). */
  variables: string[];
}

type Tok = { type: 'id' | 'num' | 'op'; value: string };

function tokenize(src: string): Tok[] {
  const out: Tok[] = [];
  let i = 0;
  while (i < src.length) {
    const ch = src[i];
    if (/\s/.test(ch)) {
      i++;
    } else if (/[A-Za-z._]/.test(ch)) {
      let j = i + 1;
      while (j < src.length && /[A-Za-z0-9._]/.test(src[j])) j++;
      out.push({ type: 'id', value: src.slice(i, j) });
      i = j;
    } else if (ch === '`') {
      const j = src.indexOf('`', i + 1);
      if (j < 0) throw new Error('Formula: unclosed backtick');
      out.push({ type: 'id', value: src.slice(i + 1, j) });
      i = j + 1;
    } else if (/[0-9]/.test(ch)) {
      let j = i + 1;
      while (j < src.length && /[0-9.]/.test(src[j])) j++;
      out.push({ type: 'num', value: src.slice(i, j) });
      i = j;
    } else if (ch === '|' && src[i + 1] === '|') {
      out.push({ type: 'op', value: '||' });
      i += 2;
    } else if ('~+-*:/|()'.includes(ch)) {
      out.push({ type: 'op', value: ch });
      i++;
    } else {
      throw new Error(`Formula: unexpected character "${ch}" (functions of variables are not supported; add a column instead)`);
    }
  }
  return out;
}

/** Intermediate value while evaluating a formula expression. */
interface Expr {
  terms: Term[];
  /** true: contains '1'; false: contains '0' or '-1'; undefined: says nothing. */
  intercept?: boolean;
}

const key = (t: Term) => [...t].sort().join(':');

function union(a: Term[], b: Term[]): Term[] {
  const seen = new Set(a.map(key));
  const out = [...a];
  for (const t of b) if (!seen.has(key(t))) (seen.add(key(t)), out.push(t));
  return out;
}

function interact(a: Term[], b: Term[]): Term[] {
  const out: Term[] = [];
  for (const ta of a) for (const tb of b) out.push([...new Set([...ta, ...tb])]);
  return union([], out);
}

class Parser {
  private pos = 0;
  readonly random: { lhs: Expr; groups: string[][] }[] = [];
  readonly vars: string[] = [];
  constructor(private toks: Tok[]) {}

  private peek(): Tok | undefined {
    return this.toks[this.pos];
  }
  private next(): Tok {
    const t = this.toks[this.pos++];
    if (!t) throw new Error('Formula: unexpected end');
    return t;
  }
  private expect(v: string) {
    const t = this.next();
    if (t.value !== v) throw new Error(`Formula: expected "${v}", found "${t.value}"`);
  }
  private isOp(v: string) {
    const t = this.peek();
    return t?.type === 'op' && t.value === v;
  }
  private addVar(v: string) {
    if (!this.vars.includes(v)) this.vars.push(v);
  }

  parseFormula(): { response: string; rhs: Expr } {
    const r = this.next();
    if (r.type !== 'id') throw new Error('Formula: the left-hand side must be one variable name');
    this.addVar(r.value);
    this.expect('~');
    const rhs = this.sum(true);
    if (this.pos < this.toks.length) throw new Error(`Formula: unexpected "${this.peek()!.value}"`);
    return { response: r.value, rhs };
  }

  /** sum := ['-'] prod (('+' | '-') prod)* */
  sum(top = false): Expr {
    let acc: Expr = { terms: [] };
    let sign = 1;
    if (this.isOp('-')) (this.next(), (sign = -1));
    for (;;) {
      const e = this.prod(top);
      acc = sign > 0 ? addExpr(acc, e) : subExpr(acc, e);
      if (this.isOp('+')) (this.next(), (sign = 1));
      else if (this.isOp('-')) (this.next(), (sign = -1));
      else return acc;
    }
  }

  /** prod := colon (('*' | '/') colon)* */
  prod(top: boolean): Expr {
    let acc = this.colon(top);
    for (;;) {
      if (this.isOp('*')) {
        this.next();
        const b = this.colon(top);
        acc = { terms: union(union(acc.terms, b.terms), interact(acc.terms, b.terms)), intercept: acc.intercept ?? b.intercept };
      } else if (this.isOp('/')) {
        this.next();
        const b = this.colon(top);
        const all = [[...new Set(acc.terms.flat())]];
        acc = { terms: union(acc.terms, interact(all, b.terms)), intercept: acc.intercept };
      } else return acc;
    }
  }

  /** colon := atom (':' atom)* */
  colon(top: boolean): Expr {
    let acc = this.atom(top);
    while (this.isOp(':')) {
      this.next();
      acc = { terms: interact(acc.terms, this.atom(top).terms) };
    }
    return acc;
  }

  atom(top: boolean): Expr {
    const t = this.next();
    if (t.type === 'id') {
      this.addVar(t.value);
      return { terms: [[t.value]] };
    }
    if (t.type === 'num') {
      if (t.value === '1') return { terms: [], intercept: true };
      if (t.value === '0') return { terms: [], intercept: false };
      throw new Error(`Formula: unexpected number ${t.value}`);
    }
    if (t.value === '(') {
      if (top && this.hasBar()) return this.bar();
      const e = this.sum();
      this.expect(')');
      return e;
    }
    throw new Error(`Formula: unexpected "${t.value}"`);
  }

  /** Is there a | or || at depth 0 before the parenthesis just opened closes? */
  private hasBar(): boolean {
    let depth = 0;
    for (let i = this.pos; i < this.toks.length; i++) {
      const v = this.toks[i].value;
      if (this.toks[i].type !== 'op') continue;
      if (v === '(') depth++;
      else if (v === ')') {
        if (depth === 0) return false;
        depth--;
      } else if ((v === '|' || v === '||') && depth === 0) return true;
    }
    return false;
  }

  /** A random-effects term; the opening parenthesis has been read. Returns an empty fixed-effect contribution. */
  private bar(): Expr {
    const lhs = this.sum();
    const op = this.next().value;
    if (op !== '|' && op !== '||') throw new Error('Formula: expected | in random-effects term');
    // Grouping: g (':' g)* ('/' g (':' g)*)*   — '/' nests, ':' interacts.
    const chain: string[][] = [];
    let cur: string[] = [];
    for (;;) {
      const g = this.next();
      if (g.type !== 'id') throw new Error('Formula: grouping factors must be variable names');
      this.addVar(g.value);
      cur.push(g.value);
      if (this.isOp(':')) this.next();
      else if (this.isOp('/')) (this.next(), chain.push(cur), (cur = []));
      else break;
    }
    chain.push(cur);
    this.expect(')');
    // a/b/c -> a, b:a, c:b:a (lme4's naming: inner level first)
    const groups: string[][] = [];
    let outer: string[] = [];
    for (const part of chain) {
      outer = [...part, ...outer];
      groups.push(outer);
    }
    const lhsSets: Expr[] = [];
    if (op === '||') {
      // lme4's expandDoubleVerts: (1 + x + z || g) -> (1 | g) + (0 + x | g) + (0 + z | g)
      if (lhs.intercept !== false) lhsSets.push({ terms: [], intercept: true });
      for (const t of lhs.terms) lhsSets.push({ terms: [t], intercept: false });
    } else lhsSets.push(lhs);
    for (const l of lhsSets) this.random.push({ lhs: l, groups });
    return { terms: [] };
  }
}

function addExpr(a: Expr, b: Expr): Expr {
  return { terms: union(a.terms, b.terms), intercept: b.intercept ?? a.intercept };
}

function subExpr(a: Expr, b: Expr): Expr {
  const drop = new Set(b.terms.map(key));
  return { terms: a.terms.filter((t) => !drop.has(key(t))), intercept: b.intercept === true ? false : a.intercept };
}

function toTermSet(e: Expr, order: string[]): TermSet {
  const idx = (v: string) => order.indexOf(v);
  const terms = e.terms.map((t) => [...t].sort((a, b) => idx(a) - idx(b)));
  // R: terms sorted by order (number of variables), stable within an order.
  const sorted = terms.map((t, i) => ({ t, i })).sort((a, b) => a.t.length - b.t.length || a.i - b.i).map((x) => x.t);
  return { intercept: e.intercept !== false, terms: sorted };
}

export function parseFormula(formula: string): ParsedFormula {
  const p = new Parser(tokenize(formula));
  const { response, rhs } = p.parseFormula();
  const random: RandomTerm[] = [];
  for (const r of p.random) {
    for (const g of r.groups) random.push({ lhs: toTermSet(r.lhs, p.vars), group: g, groupName: g.join(':') });
  }
  return { response, fixed: toTermSet(rhs, p.vars), random, variables: p.vars };
}

/** Name of a term as R prints it, e.g. 'A:B'. */
export function termName(t: Term): string {
  return t.join(':');
}
