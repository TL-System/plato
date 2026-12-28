// Checks the files of the built site without a browser: every page is there, every
// address in it leads to a file, every anchor exists, and nothing loads from another
// domain. The prerenderer of TanStack only logs its errors, so this is what fails.
//
//   bun run build && bun scripts/check-build.ts
import { existsSync, globSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { type DefaultTreeAdapterTypes, parse } from 'parse5';

type Node = DefaultTreeAdapterTypes.ChildNode;
type Element = DefaultTreeAdapterTypes.Element;
const attr = (node: Element, name: string) => node.attrs.find((item) => item.name === name)?.value;
function* elements(node: { childNodes: Node[] }): Generator<Element> {
  for (const child of node.childNodes) {
    if (!('tagName' in child)) continue;
    yield child;
    yield* elements(child);
  }
}

const root = join(import.meta.dirname, '..');
const build = join(root, 'dist/client');
const base = process.env.DOCS_BASE ?? '/plato/docs/';
/** Files of the group site that this one uses or links to. */
const OUTSIDE = [base.replace(/[^/]+\/$/, ''), '/plato/fonts/'];

for (const file of ['404.html', 'search.json'])
  if (!existsSync(join(build, file))) throw new Error(`${file} is missing: the build failed.`);

const problems: string[] = [];
const pages = globSync('**/*.html', { cwd: build });
const sources = globSync('content/docs/**/*.mdx', { cwd: root });
if (pages.length !== sources.length + 1)
  problems.push(`${sources.length} pages and 404.html were written as ${pages.length} files.`);

// A page without a text has no anchors yet. Links to them wait until it is written.
const unwritten = new Set(
  sources
    .filter((file) => readFileSync(join(root, file), 'utf8').includes('{/* to be written */}'))
    .map((file) => file.replace(/^content\/docs\//, '').replace(/(\/?index)?\.mdx$/, '/index.html'))
    .map((file) => file.replace(/^\//, '')),
);
const waiting = new Set<string>();

const outside = (path: string) =>
  path === OUTSIDE[0] || (path.startsWith(OUTSIDE[1] ?? '') && path.endsWith('.woff2'));

const ids = new Map<string, Set<string>>();
const links: [page: string, path: string, hash: string][] = [];
for (const page of pages) {
  const html = readFileSync(join(build, page), 'utf8');
  const own = new Set<string>();
  if (/ hidden(="")? id="S:|<!--\$[!?]-->/.test(html))
    problems.push(
      `${page}: the page has an error, or a part needs JavaScript. Braces in text are \\{ and \\}.`,
    );
  for (const node of elements(parse(html))) {
    const id = attr(node, 'id');
    if (id && own.has(id) && !node.namespaceURI.endsWith('svg'))
      problems.push(`${page}: #${id} is there twice.`);
    if (id) own.add(id);
    const link = node.tagName === 'a' ? attr(node, 'href') : undefined;
    const load = node.tagName === 'link' ? attr(node, 'href') : attr(node, 'src');
    if (load && !load.startsWith(base) && !load.startsWith('data:'))
      problems.push(`${page}: loads ${load}`);
    for (const address of [link, load]) {
      if (!address || /^(https?|mailto|data):/.test(address)) continue;
      const [path = '', hash = ''] = address.split('#');
      if (path && !path.startsWith('/')) problems.push(`${page}: ${address} is relative.`);
      links.push([page, path, decodeURIComponent(hash)]);
    }
  }
  ids.set(page, own);
}

for (const [page, path, hash] of links) {
  let file = page;
  if (path) {
    if (outside(path)) continue;
    file = `${path.slice(base.length)}${path.endsWith('/') ? 'index.html' : ''}`;
    if (!path.startsWith(base) || !existsSync(join(build, file))) {
      problems.push(`${page}: ${path} leads nowhere.`);
      continue;
    }
  }
  if (!hash || ids.get(file)?.has(hash)) continue;
  if (unwritten.has(file)) waiting.add(`${path}#${hash}`);
  else problems.push(`${page}: ${path}#${hash} has no anchor.`);
}

for (const css of globSync('assets/*.css', { cwd: build }))
  for (const [, , address = ''] of readFileSync(join(build, css), 'utf8').matchAll(
    /url\((["']?)([^)"']+)\1\)/g,
  )) {
    const local = address.startsWith(base) && existsSync(join(build, address.slice(base.length)));
    if (!local && !outside(address) && !address.startsWith('data:'))
      problems.push(`${css}: ${address} leads nowhere.`);
  }

// Söhne must not enter this public repository, nor its built site.
for (const font of globSync('{public,src,content,dist/client}/**/*[Ss]ohne*', { cwd: root }))
  problems.push(`${font} is a file of a commercial font.`);

const size = (file: string) => statSync(join(build, file)).size / 1000;
const html = pages.map(size);
console.log(
  `${pages.length} HTML files, ${links.length} addresses. HTML ${Math.round(Math.min(...html))} to ` +
    `${Math.round(Math.max(...html))} kB, search index ${Math.round(size('search.json'))} kB, uncompressed.`,
);
if (unwritten.size)
  console.log(
    `${unwritten.size} pages are to be written. Other pages link to these anchors in them:\n` +
      [...waiting]
        .sort()
        .map((link) => `  ${link}\n`)
        .join(''),
  );
for (const problem of [...new Set(problems)]) console.error(problem);
console.log(problems.length ? `${problems.length} problems.` : 'No problems.');
process.exit(problems.length ? 1 : 0);
