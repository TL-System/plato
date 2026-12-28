import type { Heading, Paragraph, PhrasingContent, Root, RootContent } from 'mdast';
import type { MdxJsxFlowElement } from 'mdast-util-mdx-jsx';
import type { Transformer } from 'unified';
import { visit } from 'unist-util-visit';

const ENTRIES = new Set(['Setting', 'Method']);

/**
 * Writes the head of every `<Setting>`:
 *
 *   <Setting name="ping_interval" type="number" default="25">
 *   The time in seconds between two pings.
 *   </Setting>
 *
 * The name becomes a real heading, so each setting has an anchor, stands in "On this
 * page" and is found by the search. `values` and `default` are code, unless they
 * contain backticks: then they are a sentence, as in default="same as `port`".
 * `<Method name="configure()">` is the same for a function of a class.
 */
export function remarkSettings(): Transformer<Root, Root> {
  return (tree, file) => {
    const { section } = (file.data.frontmatter ?? {}) as { section?: string };
    const used = new Set<string>();
    visit(tree, 'heading', (heading) => {
      const id = heading.data?.hProperties?.id;
      if (typeof id === 'string') used.add(id);
    });

    const walk = (nodes: RootContent[], depth: number, parent: string | undefined) => {
      let level = depth;
      for (const node of nodes) {
        if (node.type === 'heading') level = node.depth;
        if (node.type === 'mdxJsxFlowElement' && ENTRIES.has(node.name ?? '')) {
          const name = attribute(node, 'name');
          if (!name) throw new Error(`A <${node.name}> has no name.`);
          const own = slug(name);
          const ids = parent ? [own, `${parent}.${own}`] : [own];
          const id = ids.find((candidate) => !used.has(candidate));
          if (!id) throw new Error(`The anchor #${own} is on this page twice.`);
          used.add(id);
          const next = Math.min(level + 1, 6) as Heading['depth'];
          walk(node.children as RootContent[], next, own);
          // The search shows and finds server.port, the way the other pages write it. Only for
          // settings of the section itself: one inside another may be in a table of its own.
          const full = section && !parent ? `${section}.${name}` : undefined;
          node.children.unshift(head(name, id, next, full), ...facts(node));
          node.attributes = [];
        } else if ('children' in node) {
          walk(node.children as RootContent[], level, parent);
        }
      }
    };
    walk(tree.children, 1, undefined);
  };
}

function attribute(node: MdxJsxFlowElement, name: string): string | undefined {
  for (const item of node.attributes) {
    if (item.type !== 'mdxJsxAttribute' || item.name !== name) continue;
    if (typeof item.value === 'string') return item.value;
    throw new Error(`<Setting ${name}> must be a string in quotes.`);
  }
}

function slug(name: string): string {
  return name
    .toLowerCase()
    .replace(/[^a-z0-9_.]+/g, '-')
    .replace(/^-|-$/g, '');
}

function head(name: string, id: string, depth: Heading['depth'], search = name): Heading {
  return {
    type: 'heading',
    depth,
    data: { hProperties: { id }, _string: search } as Heading['data'],
    children: [{ type: 'inlineCode', value: name }],
  };
}

function facts(node: MdxJsxFlowElement): Paragraph[] {
  const rows: [string, PhrasingContent[]][] = [];
  const type = attribute(node, 'type');
  const values = attribute(node, 'values');
  const initial = attribute(node, 'default');
  if (type) rows.push(['Type', [{ type: 'text', value: type }]]);
  if (values) rows.push(['Values', code(values)]);
  if (initial) rows.push(['Default', code(initial)]);
  if (!rows.length) return [];

  const element = (tag: string, children: unknown[]) =>
    ({
      type: 'settingFact',
      data: { hName: tag },
      children,
    }) as unknown as Paragraph;
  return [
    element(
      'dl',
      rows.map(([term, value]) =>
        element('div', [element('dt', [{ type: 'text', value: term }]), element('dd', value)]),
      ),
    ),
  ];
}

function code(value: string): PhrasingContent[] {
  if (!value.includes('`')) return [{ type: 'inlineCode', value }];
  return value
    .split('`')
    .map(
      (part, index): PhrasingContent => ({
        type: index % 2 ? 'inlineCode' : 'text',
        value: part,
      }),
    )
    .filter((part) => 'value' in part && part.value);
}
