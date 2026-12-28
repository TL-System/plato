import { existsSync, globSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { remarkHeading } from 'fumadocs-core/mdx-plugins';
import type { Heading, Paragraph, PhrasingContent, Root, RootContent } from 'mdast';
import type { MdxJsxFlowElement } from 'mdast-util-mdx-jsx';
import { toString as plain } from 'mdast-util-to-string';
import type { Transformer } from 'unified';
import { visit } from 'unist-util-visit';
import { VFile } from 'vfile';

/** The sections of a configuration file. The index of all settings has the same order. */
const SECTIONS = [
  'general',
  'clients',
  'server',
  'data',
  'trainer',
  'algorithm',
  'parameters',
  'evaluation',
  'results',
];
const PAGES = 'content/docs';
const SOURCE = 'https://github.com/TL-System/plato/tree/main/';

/** One line in the index of all settings. */
export interface IndexEntry {
  name: string;
  href: string;
  type: string;
  initial: string;
  /** The method that reads it, if it is not a setting of Plato itself. */
  method?: string;
}

interface PageData {
  title?: string;
  section?: string;
}

/**
 * Writes the parts of a page that have a fixed form. docs/README.md shows how to use them.
 *
 *   <Setting name="ping_interval" type="number of seconds" default="25"> ... </Setting>
 *   <Method name="configure()"> ... </Method>
 *   <MethodInfo code="examples/async/fedasync" paper="..." link="https://..."> ... </MethodInfo>
 *   <SettingsIndex />
 *
 * The name of a setting or method becomes a real heading, so it has an anchor, stands in
 * "On this page" and is found by the search. The index is made from the settings of all
 * pages, so nobody has to keep a second list.
 */
export function remarkSettings(): Transformer<Root, Root> {
  return (tree, file) => {
    const page = (file.data.frontmatter ?? {}) as PageData;
    writeEntries(tree, page);

    visit(tree, 'mdxJsxFlowElement', (node, index, parent) => {
      if (node.name === 'MethodInfo') methodInfo(node);
      if (node.name !== 'SettingsIndex' || !parent || index === undefined) return;
      const { _getProcessor: getProcessor, _compiler: compiler } = file.data;
      if (!getProcessor) throw new Error('The index of settings needs the processor of Fumadocs.');
      const sections = settingsIndex(
        (text) => getProcessor('mdx').parse(text),
        (path) => compiler?.addDependency(path),
      );
      parent.children.splice(index, 1, ...sections);
      return index + sections.length;
    });
  };
}

/** Writes the heads of all settings and methods of a page, and returns the settings. */
function writeEntries(tree: Root, page: PageData) {
  const found: { name: string; id: string; method: string; type: string; initial: string }[] = [];
  const used = new Set<string>();
  // On a page of methods, each one has a heading of the second level.
  let method = page.title ?? '';
  visit(tree, 'heading', (heading) => {
    const id = heading.data?.hProperties?.id;
    if (typeof id === 'string') used.add(id);
  });

  const walk = (nodes: RootContent[], depth: number, parents: string[]) => {
    let level = depth;
    let above = '';
    for (const node of nodes) {
      if (node.type === 'heading') {
        level = node.depth;
        above = String(node.data?.hProperties?.id ?? '');
        if (level === 2) method = plain(node);
      }
      const setting = node.type === 'mdxJsxFlowElement' && node.name === 'Setting';
      if (setting || (node.type === 'mdxJsxFlowElement' && node.name === 'Method')) {
        const name = attribute(node, 'name');
        if (!name) throw new Error(`A <${node.name}> has no name.`);
        // The path of a setting in the file, such as personalization.epochs.
        const path = setting ? [...parents, name] : [name];
        const full = [...(setting && page.section ? [page.section] : []), ...path].join('.');
        const own = slug(path.join('.'));
        // Two methods on one page may read the same setting.
        const id = used.has(own) && above ? `${above}.${own}` : own;
        if (used.has(id)) throw new Error(`The anchor #${id} is on this page twice.`);
        used.add(id);
        const next = Math.min(level + 1, 6) as Heading['depth'];
        if (setting) found.push({ name: full, id, method, ...check(node, full) });
        walk(node.children as RootContent[], next, path);
        node.children.unshift(head(name, id, next, full), ...(setting ? settingFacts(node) : []));
        node.attributes = [];
      } else if ('children' in node) {
        walk(node.children as RootContent[], level, parents);
      }
    }
  };
  walk(tree.children, 1, []);
  return found;
}

/** Every setting says what it is and what happens without it. */
function check(node: MdxJsxFlowElement, name: string) {
  if (!SECTIONS.includes(name.split('.')[0] ?? ''))
    throw new Error(`Write the setting ${name} with its section, such as server.${name}.`);
  const type = attribute(node, 'type');
  if (!type) throw new Error(`The setting ${name} has no type.`);
  const initial = has(node, 'required') ? 'required' : attribute(node, 'default');
  if (!initial && type !== 'table')
    throw new Error(`The setting ${name} needs default="...", default="none" or required.`);
  return { type, initial: initial ?? '' };
}

function settingFacts(node: MdxJsxFlowElement) {
  const initial = attribute(node, 'default');
  return facts([
    ['Type', words(attribute(node, 'type'))],
    ['Values', code(attribute(node, 'values'))],
    ['Default', has(node, 'required') ? words('none, you must set it') : code(initial)],
  ]);
}

/** The head of a federated learning method: the command inside it, then where it comes from. */
function methodInfo(node: MdxJsxFlowElement) {
  if (!node.children.some((child) => child.type === 'code'))
    throw new Error('A <MethodInfo> needs the command that runs the method, as a code block.');
  const paper = attribute(node, 'paper');
  const link = attribute(node, 'link');
  const source = attribute(node, 'code');
  const settings = attribute(node, 'settings');
  if (paper && !link) throw new Error(`The paper "${paper}" has no link.`);
  if (!source || !existsSync(join('..', source)))
    throw new Error(`<MethodInfo code="${source}"> is not in the repository.`);
  const anchor = (url: string, children: PhrasingContent[]): PhrasingContent[] => [
    { type: 'link', url, children },
  ];
  node.children.push(
    ...facts([
      ['Paper', paper && link ? anchor(link, words(paper)) : []],
      ['Code', anchor(SOURCE + source, [{ type: 'inlineCode', value: source }])],
      [
        'Also uses',
        (settings?.split(/,\s*/) ?? []).flatMap((name, index) => {
          const [section = '', ...path] = name.split('.');
          if (!SECTIONS.includes(section) || !path.length)
            throw new Error(`"${name}" is not a setting, such as server.synchronous.`);
          const url = `/configuration/${section}#${slug(path.join('.'))}`;
          return [
            ...(index ? words(', ') : []),
            ...anchor(url, [{ type: 'inlineCode', value: name }]),
          ];
        }),
      ],
    ]),
  );
  node.attributes = [];
}

/** An error in the settings of a page names that page, not the one with the index. */
function inFile<T>(path: string, work: () => T): T {
  try {
    return work();
  } catch (error) {
    throw new Error(`${path}: ${error instanceof Error ? error.message : error}`);
  }
}

/** A table for each section of the configuration file, from the settings of all pages. */
function settingsIndex(parse: (text: string) => Root, uses: (path: string) => void) {
  const all: IndexEntry[] = [];
  for (const path of globSync(`${PAGES}/**/*.mdx`).sort()) {
    uses(join(process.cwd(), path));
    const [, front = '', text = ''] =
      /^---\n([\s\S]*?)\n---\n([\s\S]*)$/.exec(readFileSync(path, 'utf8')) ?? [];
    const value = (key: string) => new RegExp(`^${key}: *(["']?)(.+?)\\1 *$`, 'm').exec(front)?.[2];
    const page: PageData = { title: value('title'), section: value('section') };
    const tree = parse(text);
    visit(tree, 'mdxJsxTextElement', ({ name }) => {
      if (name === 'Setting') throw new Error(`${path}: put <Setting> on a line of its own.`);
    });
    // The anchors of the headings, as on the page itself.
    remarkHeading()(tree, new VFile(), () => {});
    const address = path
      .replaceAll('\\', '/')
      .slice(PAGES.length)
      .replace(/(\/index)?\.mdx$/, '');
    for (const { id, method, ...setting } of inFile(path, () => writeEntries(tree, page)))
      all.push({
        ...setting,
        href: `${address}#${id}`,
        ...(page.section ? {} : { method }),
      });
  }
  // First the settings of Plato in the order of their page, then those of single methods.
  return SECTIONS.flatMap((section): RootContent[] => {
    const entries = all
      .filter(({ name }) => name.startsWith(`${section}.`))
      .sort((a, b) => Number('method' in a) - Number('method' in b));
    if (!entries.length) return [];
    return [
      head(`[${section}]`, `all-${section}`, 3, `All settings in [${section}]`),
      {
        type: 'mdxJsxFlowElement',
        name: 'SettingsTable',
        attributes: [{ type: 'mdxJsxAttribute', name: 'entries', value: JSON.stringify(entries) }],
        children: [],
      } as RootContent,
    ];
  });
}

function attribute(node: MdxJsxFlowElement, name: string): string | undefined {
  for (const item of node.attributes) {
    if (item.type !== 'mdxJsxAttribute' || item.name !== name) continue;
    if (typeof item.value === 'string') return item.value;
    throw new Error(`<${node.name} ${name}> must be a string in quotes.`);
  }
}

function has(node: MdxJsxFlowElement, name: string): boolean {
  return node.attributes.some((item) => item.type === 'mdxJsxAttribute' && item.name === name);
}

function slug(name: string): string {
  return name
    .toLowerCase()
    .replace(/[^a-z0-9_.]+/g, '-')
    .replace(/^-|-$/g, '');
}

function head(name: string, id: string, depth: Heading['depth'], search: string): Heading {
  return {
    type: 'heading',
    depth,
    data: { hProperties: { id }, _string: search } as Heading['data'],
    children: [{ type: 'inlineCode', value: name }],
  };
}

/** A small list of names and values. Empty values are left out. */
function facts(rows: [string, PhrasingContent[]][]): Paragraph[] {
  const element = (tag: string, children: unknown[]) =>
    ({ type: 'fact', data: { hName: tag }, children }) as unknown as Paragraph;
  const full = rows.filter(([, value]) => value.length);
  if (!full.length) return [];
  return [
    element(
      'dl',
      full.map(([term, value]) =>
        element('div', [element('dt', words(term)), element('dd', value)]),
      ),
    ),
  ];
}

function words(value = ''): PhrasingContent[] {
  return value ? [{ type: 'text', value }] : [];
}

/** A value is code. With backticks it is a sentence, as in default="same as `port`". */
function code(value = ''): PhrasingContent[] {
  if (!value || value === 'none') return words(value);
  if (!value.includes('`')) return [{ type: 'inlineCode', value }];
  return value.split('`').flatMap((part, index): PhrasingContent[] => {
    if (!part) return [];
    return index % 2 ? [{ type: 'inlineCode', value: part }] : words(part);
  });
}
