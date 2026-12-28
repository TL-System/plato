// Turns one page of the MkDocs site into MDX. It changes the form only: no sentence is
// written, removed or moved, except that a default value goes into the head of its setting.
import { dirname, posix } from 'node:path';
import Slugger from 'github-slugger';
import type { Page } from './pages';
import { settingTypes } from './setting-types';

export interface Converted {
  title: string;
  mdx: string;
}

const CALLOUTS: Record<string, string> = {
  example: 'info',
  info: 'info',
  note: 'info',
  success: 'success',
  tip: 'idea',
  warning: 'warn',
};
const FENCE = /^(\s*)(`{3,}|~{3,})/;
const ADMONITION = /^(\s*)(!!!|\?\?\?\+?)\s+(\w+)(?:\s+"(.*)")?\s*$/;
/** A setting is called like a key, maybe two of them, maybe with its trainer. */
const SETTING = /^[a-z][a-z0-9_]*(?: \/ [a-z][a-z0-9_]*)?(?: \(\w+\))?$/;

/** A function of a class that a user can write. */
const METHOD = /^\w+\(\)$/;

export function convert(page: Page, text: string, pages: Page[]): Converted {
  let lines = text.replace(/\s+$/, '').split('\n');
  let title = page.nav;
  const first = lines.findIndex((line) => line.trim());
  const heading = /^# (.+)$/.exec(lines[first] ?? '');
  if (heading?.[1]) {
    title = heading[1].trim();
    lines = lines.slice(first + 1);
  }
  if (page.slug === '') lines = startPage(lines);
  lines = headings(lines);

  const target = (link: string) => resolveLink(page, link, pages);
  const body = squeeze(blocks(lines, page, target))
    .join('\n')
    .trim();
  const front = [`title: ${JSON.stringify(title)}`];
  if (title !== page.nav) front.push(`navTitle: ${JSON.stringify(page.nav)}`);
  // A page of settings is called like its section of the configuration file.
  const section = /^configurations\/(\w+)$/.exec(page.slug)?.[1];
  if (section && section !== 'overview') front.push(`section: ${section}`);
  return { title, mdx: `---\n${front.join('\n')}\n---\n\n${body}\n` };
}

/** One empty line between blocks, but code keeps all of its lines. */
function squeeze(lines: string[]): string[] {
  let fence = '';
  return lines.filter((line, index) => {
    const mark = FENCE.exec(line)?.[2];
    if (mark) fence = fence ? (line.trim() === fence ? '' : fence) : mark;
    return fence || line.trim() || lines[index - 1]?.trim();
  });
}

/** The boxes of the start page become sections with cards. */
function startPage(lines: string[]): string[] {
  const out: string[] = [];
  let section = '';
  let lead = '';
  const flush = () => {
    if (lead) out.push(`**${lead}**`);
    lead = '';
  };
  for (const line of lines) {
    const box = ADMONITION.exec(line);
    if (box) {
      lead = box[4] === section ? '' : (box[4] ?? '');
      continue;
    }
    const text = line.replace(/^ {4}/, '');
    if (/^## /.test(text)) section = text.slice(3);
    if (lead && text.trim()) {
      if (text.startsWith('- ')) flush();
      else {
        out.push(`**${lead}.** ${text}`);
        lead = '';
        continue;
      }
    }
    out.push(text);
  }
  return out;
}

/** Python-Markdown and Fumadocs build anchors differently. The old ones stay valid. */
function headings(lines: string[]): string[] {
  const at: number[] = [];
  let fence = '';
  lines.forEach((line, index) => {
    const mark = FENCE.exec(line)?.[2];
    if (mark) fence = fence ? (line.trim() === fence ? '' : fence) : mark;
    else if (!fence && /^#{1,6} /.test(line)) at.push(index);
  });
  // The title of the page is the only heading of the first level.
  const shift = 2 - Math.min(...at.map((index) => (lines[index] ?? '').indexOf(' ')));
  const slugger = new Slugger();
  const used = new Map<string, number>();
  const out = [...lines];
  for (const index of at) {
    const [, marks = '', text = ''] = /^(#+) (.*?)\s*#*$/.exec(lines[index] ?? '') ?? [];
    const plain = text
      .replace(/`/g, '')
      .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
      .replace(/\*\*?/g, '');
    let old = plain
      .normalize('NFKD')
      .replace(/\P{ASCII}/gu, '')
      .replace(/[^\w\s-]/g, '')
      .trim()
      .toLowerCase()
      .replace(/[-\s]+/g, '-');
    const count = used.get(old) ?? 0;
    used.set(old, count + 1);
    if (count) old = `${old}_${count}`;
    const anchor = slugger.slug(plain) === old ? '' : ` [#${old}]`;
    out[index] = `${'#'.repeat(marks.length + shift)} ${text}${anchor}`;
  }
  return out;
}

type Target = (link: string) => string;

function blocks(lines: string[], page: Page, target: Target): string[] {
  const out: string[] = [];
  let text: string[] = [];
  const flush = () => {
    if (text.length) out.push(...prose(text.join('\n'), target).split('\n'));
    text = [];
  };

  for (let index = 0; index < lines.length; index++) {
    const line = lines[index] ?? '';
    const fence = FENCE.exec(line);
    if (fence) {
      flush();
      out.push(line);
      while (++index < lines.length) {
        out.push(lines[index] ?? '');
        if ((lines[index] ?? '').trim() === fence[2]) break;
      }
      continue;
    }
    const box = ADMONITION.exec(line);
    if (box) {
      flush();
      const pad = box[1] ?? '';
      const body: string[] = [];
      while (index + 1 < lines.length) {
        const next = lines[index + 1] ?? '';
        if (next.trim() && !next.startsWith(`${pad}    `)) break;
        body.push(next.slice(pad.length + 4));
        index++;
      }
      const element = admonition(box[2] ?? '', box[3] ?? '', box[4], body, page, target);
      out.push('', ...element.map((item) => (item ? pad + item : '')), '');
      continue;
    }
    text.push(line);
  }
  flush();
  return page.slug === '' ? cards(out) : out;
}

function admonition(
  mark: string,
  kind: string,
  heading: string | undefined,
  body: string[],
  page: Page,
  target: Target,
): string[] {
  const inner = (lines: string[]) => blocks(lines, page, target);
  // Some names of methods are bold: the new head has its own style.
  const title = heading?.replace(/^\*\*(.*)\*\*$/, '$1');
  if (kind === 'example' && title && SETTING.test(title)) {
    const { attributes, rest } = facts(title, body, page, target);
    return [`<Setting ${attributes.join(' ')}>`, '', ...inner(rest), '', '</Setting>'];
  }
  if (kind === 'example' && title && METHOD.test(title))
    return [`<Method ${quote('name', title)}>`, '', ...inner(body), '', '</Method>'];
  const type = CALLOUTS[kind];
  if (!type) throw new Error(`Unknown admonition: ${kind}`);
  const name = title ?? kind[0]?.toUpperCase() + kind.slice(1);
  if (/[`*[$]/.test(name) && !mark.startsWith('???'))
    return [
      `<CalloutContainer type="${type}">`,
      `<CalloutTitle>${prose(name, target)}</CalloutTitle>`,
      '<CalloutDescription>',
      '',
      ...inner(body),
      '',
      '</CalloutDescription>',
      '</CalloutContainer>',
    ];
  const [open, close] = mark.startsWith('???')
    ? [`<Fold ${quote('title', name)}>`, '</Fold>']
    : [`<Callout type="${type}" ${quote('title', name)}>`, '</Callout>'];
  return [open, '', ...inner(body), '', close];
}

/** Takes "Default value: ..." and "Valid values: ..." out of the text of a setting. */
function facts(name: string, body: string[], page: Page, target: Target) {
  const paragraphs = split(body);
  let initial: string | undefined;
  let values: string | undefined;
  const rest: string[] = [];
  for (const paragraph of paragraphs) {
    // An indented paragraph belongs to a setting inside this one.
    const text = /^\s/.test(paragraph[0] ?? '') ? '' : paragraph.join(' ').trim();
    const def = /^Default value: (.+)$/.exec(text)?.[1];
    if (def && initial === undefined) {
      // One value, then other sentences: they stay in the text.
      const [, value, more] = /^(`[^`]+`)\.?(?:\s+([A-Z].*))?$/.exec(def) ?? [];
      initial = value ?? def.replace(/\.$/, '');
      if (more) rest.push(more, '');
      continue;
    }
    const valid = /^Valid values: (.+)$/.exec(text)?.[1];
    if (valid && values === undefined) {
      values = valid;
      continue;
    }
    rest.push(...paragraph, '');
  }
  const bare = /^`([^`]+)`$/.exec(initial ?? '')?.[1];
  const type =
    settingTypes[page.slug]?.[name] ??
    (values === '`true` or `false`' || /^(true|false)$/.test(bare ?? '')
      ? 'boolean'
      : /^-?[\d.]+(e-?\d+)?$/.test(bare ?? '')
        ? 'number'
        : undefined);
  const attributes = [quote('name', name)];
  if (type) attributes.push(quote('type', type));
  if (values && type !== 'boolean') attributes.push(quote('values', values));
  if (initial) attributes.push(quote('default', bare ?? links(initial, target)));
  return { attributes, rest };
}

/** Paragraphs; a fence, a box and an indented block belong to the one before them. */
function split(body: string[]): string[][] {
  const out: string[][] = [];
  let current: string[] = [];
  let fence = '';
  for (const line of body) {
    const mark = FENCE.exec(line)?.[2];
    if (mark) fence = fence ? (line.trim() === fence ? '' : fence) : mark;
    if (!line.trim() && !fence) {
      if (current.length) out.push(current);
      current = [];
    } else current.push(line);
  }
  if (current.length) out.push(current);
  return out;
}

function quote(name: string, value: string): string {
  const escaped = value.replace(/&/g, '&amp;');
  return escaped.includes('"')
    ? `${name}='${escaped.replace(/'/g, '&apos;')}'`
    : `${name}="${escaped}"`;
}

/** `- **[Title](link)** - text` */
function cards(lines: string[]): string[] {
  const out: string[] = [];
  let open = false;
  for (const line of lines) {
    const [, title, href, text] =
      /^- \*\*\[([^\]]+)\]\(([^)]+)\)\*\*(?: - (.+))?$/.exec(line) ?? [];
    if (title && href) {
      if (!open) out.push('<Cards>');
      open = true;
      const attributes = `${quote('title', title)} ${quote('href', href)}`;
      out.push(text ? `  <Card ${attributes}>${text}</Card>` : `  <Card ${attributes} />`);
      continue;
    }
    if (open) out.push('</Cards>');
    open = false;
    out.push(line);
  }
  if (open) out.push('</Cards>');
  return out;
}

/** Everything outside code: links, and the characters that MDX reads as code. */
function prose(text: string, target: Target): string {
  // Code and formulas stay as they are. An anchor is the only HTML of the old pages.
  const keep =
    /(`+)(?:(?!\1)[\s\S])+?\1(?!`)|\$\$[\s\S]+?\$\$|\$[^$\n](?:[^$]*[^$\s])?\$|<a id="[^"]+"><\/a>/g;
  let out = '';
  let last = 0;
  const linked = links(text, target).replace(/(?<!\\)\\\(([^\n]+?)\\\)/g, '$$$1$$');
  for (const match of linked.matchAll(keep)) {
    out += escapeText(linked.slice(last, match.index)) + match[0];
    last = match.index + match[0].length;
  }
  return out + escapeText(linked.slice(last));
}

function escapeText(text: string): string {
  return text
    .replace(/<(https?:[^>\s]+)>/g, '[$1]($1)')
    .replace(/[{}<]/g, (character) => `\\${character}`);
}

function links(text: string, target: Target): string {
  return text
    .replace(/\]\(<([^>\n]+)>\)/g, (_, link: string) => `](${target(link)})`)
    .replace(/\]\(([^()<>\n]+\.md(?:#[^()\n]*)?)\)/g, (_, link: string) => `](${target(link)})`)
    .replace(/^(\[[^\]]+\]:\s+)(\S+)$/gm, (_, name: string, link: string) => name + target(link));
}

function resolveLink(page: Page, link: string, pages: Page[]): string {
  if (/^(https?:|mailto:|#)/.test(link)) return link;
  const [path = '', hash] = link.split('#');
  const file = posix.normalize(posix.join(dirname(page.old), decodeURI(path)));
  const found = pages.find((item) => item.old === file);
  if (!found) throw new Error(`${page.old} links to ${link}, which is not a page.`);
  return `/${found.slug}${hash ? `#${hash}` : ''}`;
}
