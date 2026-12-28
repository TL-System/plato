// Proves that the new pages lost nothing. It does not look at the Markdown or at the
// migration: it reads the built pages of both sites, as a reader sees them, and compares
// settings with their defaults, code blocks, table rows, links, anchors and sentences.
// A difference in either direction is an error.
//
//   ./docs/build.sh            (from the repository root) builds docs/site with MkDocs
//   bun run build              builds dist/client
//   bun scripts/migrate/check.ts
import { existsSync, readFileSync } from 'node:fs';
import { join, posix } from 'node:path';
import { attr, type Element, elements, find, hasClass, isElement, type Node, text } from '../html';
import { allPages, type Page } from './pages';

const root = join(import.meta.dirname, '../..');
const base = process.env.DOCS_BASE ?? '/plato/docs/';
const pages = allPages();

const KINDS = ['settings', 'boxes', 'code', 'rows', 'links', 'anchors', 'sentences'] as const;
type Facts = Record<(typeof KINDS)[number], string[]> & { booleans: string[] };

const clean = (value: string) => value.replace(/\s+/g, ' ').trim();
const BLOCKS = new Set(
  'address article blockquote dd details div dl dt figure h1 h2 h3 h4 h5 h6 hr li ol p pre section summary table tbody td th thead tr ul'.split(
    ' ',
  ),
);
const SETTING = /^[a-z][a-z0-9_]*(?: \/ [a-z][a-z0-9_]*)?(?: \(\w+\))?$|^\w+\(\)$/;

/** The TeX source of a formula, from both ways to write one. */
function formula(node: Element): string | undefined {
  if (hasClass(node, 'arithmatex')) return clean(text(node).replace(/^\\[([]|\\[)\]]$/g, ''));
  if (hasClass(node, 'katex')) {
    for (const item of elements(node)) if (item.tagName === 'annotation') return clean(text(item));
    throw new Error('A formula has no TeX source.');
  }
}

/** The text of every block, one entry for each, without code blocks. */
function blocks(article: Element, skip: (node: Element) => boolean): string[] {
  const out: string[] = [];
  let line = '';
  const flush = () => {
    if (clean(line)) out.push(clean(line));
    line = '';
  };
  const walk = (node: Node) => {
    if ('value' in node) line += node.value;
    if (!isElement(node) || skip(node) || node.tagName === 'pre') return;
    const tex = formula(node);
    if (tex !== undefined) {
      line += `$${tex}$`;
      return;
    }
    const block = BLOCKS.has(node.tagName);
    if (block) flush();
    node.childNodes.forEach(walk);
    if (block) flush();
  };
  article.childNodes.forEach(walk);
  flush();
  return out;
}

const sentences = (list: string[]) =>
  list
    .flatMap((item) => item.split(/(?<=[.!?]) +(?=[^a-z])/))
    .map((item) => (item.startsWith('Default value: ') ? item.replace(/\.$/, '') : item));
const BOOLEAN = 'Valid values: true or false';

/** Rows and code are the same in both sites. */
function common(article: Element) {
  const code: string[] = [];
  const rows: string[] = [];
  const anchors: string[] = [];
  for (const node of elements(article)) {
    if (node.tagName === 'pre') code.push(text(node).replace(/\s+$/, ''));
    if (node.tagName === 'tr') {
      const cells = node.childNodes
        .filter(isElement)
        .map((cell) => blocks(cell, () => false).join(' '));
      rows.push(cells.join(' | '));
    }
    const id = attr(node, 'id');
    if (id && (/^h[1-6]$/.test(node.tagName) || node.tagName === 'a')) anchors.push(id);
  }
  return { code, rows, anchors };
}

function readOld(page: Page): Facts {
  const file = page.old.replace(/\.md$/, '').replace(/(^|\/)index$/, '');
  const article = find(
    readFileSync(join(root, 'site', file, 'index.html'), 'utf8'),
    (node) => node.tagName === 'article',
  );
  if (!article) throw new Error(`No text in the old page ${page.old}`);

  const settings: string[] = [];
  const boxes: string[] = [];
  const booleans: string[] = [];
  const links: string[] = [];
  const taken = new Set<Element>();
  for (const node of elements(article)) {
    const title = node.childNodes.filter(isElement)[0];
    if (node.tagName === 'details' && title) boxes.push(clean(text(title)));
    if (hasClass(node, 'admonition') && title) {
      taken.add(title);
      const name = clean(text(title));
      if (hasClass(node, 'example') && SETTING.test(name)) {
        let initial = '';
        for (const child of node.childNodes.filter(isElement)) {
          const line = clean(text(child));
          if (line === BOOLEAN) booleans.push(name);
          if (child.tagName !== 'p' || !line.startsWith('Default value: ') || initial) continue;
          initial = (sentences([line])[0] ?? '').slice('Default value: '.length);
        }
        settings.push(`${name} = ${initial}`);
      } else boxes.push(name);
    }
    if (node.tagName === 'a' && !hasClass(node, 'headerlink')) {
      const href = attr(node, 'href');
      if (href) links.push(`${clean(text(node))} -> ${oldTarget(page, href)}`);
    }
  }
  const lines = blocks(article, (node) => taken.has(node) || hasClass(node, 'headerlink'));
  const { code, rows, anchors } = common(article);
  const titleId = [...elements(article)].find((node) => node.tagName === 'h1');
  return {
    settings,
    boxes,
    code,
    rows,
    links,
    anchors: anchors.filter((id) => id !== (titleId && attr(titleId, 'id'))),
    booleans,
    sentences: sentences(
      page.slug === '' ? lines.flatMap((line) => line.split(' - ')) : lines,
    ).filter((item) => item !== BOOLEAN),
  };
}

function oldTarget(page: Page, href: string): string {
  if (/^[a-z]+:/.test(href)) return href;
  const [path = '', hash] = decodeURI(href).split('#');
  const folder = page.old.replace(/\.md$/, '/').replace(/(^|\/)index\/$/, '$1');
  const file = path
    ? posix.join('/', folder, path).replace(/^\/|\/$/g, '')
    : folder.replace(/\/$/, '');
  const found = pages.find((item) => item.old.replace(/\.md$/, '').replace(/^index$/, '') === file);
  if (!found) throw new Error(`${page.old}: ${href} is not a page of the old site.`);
  return `/${found.slug}${hash ? `#${hash}` : ''}`;
}

function readNew(page: Page): Facts {
  const article = find(
    readFileSync(join(root, 'dist/client', page.slug, 'index.html'), 'utf8'),
    (node) => attr(node, 'id') === 'nd-page',
  );
  if (!article) throw new Error(`No text in the new page ${page.slug}`);

  const settings: string[] = [];
  const boxes: string[] = [];
  const booleans: string[] = [];
  const links: string[] = [];
  const skip = new Set<Element>();
  const facts: string[] = [];
  for (const [index, node] of article.childNodes.filter(isElement).entries()) {
    // The way to this page above the title, and the links to its neighbours below.
    if (index === 0 && node.tagName !== 'h1') skip.add(node);
    if (index > 1 && !hasClass(node, 'prose') && node.tagName !== 'h1') skip.add(node);
  }
  const outside = (node: Element) =>
    [...skip].some((item) => item === node || [...elements(item)].includes(node));
  for (const node of elements(article)) {
    const children = node.childNodes.filter(isElement);
    if (hasClass(node, 'entry')) {
      const [name, list] = children;
      if (!name) continue;
      skip.add(name);
      let initial = '';
      if (list?.tagName === 'dl') {
        skip.add(list);
        for (const row of list.childNodes.filter(isElement)) {
          const [term, value] = row.childNodes.filter(isElement);
          if (!term || !value) continue;
          if (text(term) === 'Default') initial = clean(text(value));
          if (text(term) === 'Values') facts.push(`Valid values: ${clean(text(value))}`);
          if (text(value) === 'boolean') booleans.push(clean(text(name)));
        }
      }
      if (initial) facts.push(`Default value: ${initial}`);
      settings.push(`${clean(text(name))} = ${initial}`);
    }
    if (node.tagName === 'summary') boxes.push(clean(text(node)));
    // The title of a box is the first of two parts next to its icon.
    if ((attr(node, 'style') ?? '').includes('--callout-color')) {
      const title = children.at(-1)?.childNodes.filter(isElement)[0];
      if (title?.tagName === 'p') {
        boxes.push(clean(text(title)));
        skip.add(title);
      }
    }
    if (node.tagName === 'a' && attr(node, 'data-card') !== '' && !outside(node)) {
      const href = attr(node, 'href');
      const card = children.find((child) => child.tagName === 'h3');
      if (href) links.push(`${clean(text(card ?? node))} -> ${newTarget(page, href)}`);
    }
    if (
      node.tagName === 'a' &&
      children.some((child) => child.tagName === 'h3') &&
      !outside(node)
    ) {
      const card = children.find((child) => child.tagName === 'h3');
      const href = attr(node, 'href');
      if (attr(node, 'data-card') === '' && card && href)
        links.push(`${clean(text(card))} -> ${newTarget(page, href)}`);
    }
  }
  const { code, rows, anchors } = common(article);
  const names = new Set(settings.map((item) => item.split(' = ')[0]));
  return {
    settings,
    boxes,
    code,
    rows,
    links,
    anchors: anchors.filter(
      (id) => ![...names].some((name) => name && slug(name) === id.split('.').pop()),
    ),
    booleans,
    sentences: sentences([...blocks(article, (node) => skip.has(node)), ...facts]),
  };
}

const slug = (name: string) =>
  name
    .replace(/[^a-zA-Z0-9_.]+/g, '-')
    .replace(/-$/, '')
    .toLowerCase();

function newTarget(page: Page, href: string): string {
  if (href.startsWith('#')) return `/${page.slug}${href}`;
  if (!href.startsWith(base)) return href;
  return `/${href.slice(base.length)}`.replace(/\/(?=#|$)/, '') || '/';
}

/** What is in `a` and not in `b`, counting repeats. */
function missing(a: string[], b: string[]): string[] {
  const left = [...b];
  return a.filter((item) => {
    const at = left.indexOf(item);
    if (at >= 0) left.splice(at, 1);
    return at < 0;
  });
}

for (const folder of ['site', 'dist/client'])
  if (!existsSync(join(root, folder))) throw new Error(`Build docs/${folder} first.`);

const total = Object.fromEntries(KINDS.map((kind) => [kind, 0]));
let problems = 0;
for (const page of pages) {
  const before = readOld(page);
  const after = readNew(page);
  if (page.slug === '') {
    // The boxes of the start page became sections. Their titles are headings or text now.
    const now = new Set([...after.sentences.map((item) => item.replace(/\.$/, ''))]);
    const titles = new Set(before.boxes.filter((item) => now.has(item)));
    before.boxes = before.boxes.filter((item) => !titles.has(item));
    after.sentences = after.sentences.filter(
      (item) => before.sentences.includes(item) || !titles.has(item.replace(/\.$/, '')),
    );
  }
  for (const name of missing(before.booleans, after.booleans)) {
    problems++;
    console.log(`LOST values true and false of ${name} in ${page.old}`);
  }
  for (const kind of KINDS) {
    total[kind] = (total[kind] ?? 0) + before[kind].length;
    for (const [word, list] of [
      ['LOST', missing(before[kind], after[kind])],
      ['NEW', missing(after[kind], before[kind])],
    ] as const)
      for (const item of list) {
        problems++;
        console.log(`${word} ${kind} in ${page.old}: ${JSON.stringify(item.slice(0, 220))}`);
      }
  }
}
console.log(
  `${pages.length} old pages: ${KINDS.map((kind) => `${total[kind]} ${kind}`).join(', ')}.`,
);
console.log(problems ? `${problems} differences.` : 'Nothing lost, nothing added.');
process.exit(problems ? 1 : 0);
