// Writes content/docs from the MkDocs pages in docs/docs. Run it again after main has
// changed; it replaces everything it wrote before.
//
//   bun scripts/migrate            write the pages, the order of the sidebar and the redirects
//   bun scripts/migrate/check.ts   prove that nothing was lost
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { convert } from './convert';
import { allPages, NEW_SITE, type Page, type Section, site } from './pages';

const root = join(import.meta.dirname, '../..');
const content = join(root, 'content/docs');
const pages = allPages();

const write = (path: string, text: string) => {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, text);
};

rmSync(content, { recursive: true, force: true });
for (const page of pages) {
  const { mdx } = convert(page, readFileSync(join(root, 'docs', page.old), 'utf8'), pages);
  write(join(content, `${page.slug || 'index'}.mdx`), mdx);
}

const order = (section: Section) => {
  const name = (item: Page | Section) => {
    const path = 'pages' in item ? item.folder : item.slug || 'index';
    return section.folder ? path.slice(section.folder.length + 1) : path;
  };
  const meta = { title: section.title, pages: section.pages.map(name) };
  write(join(content, section.folder, 'meta.json'), `${JSON.stringify(meta, null, 2)}\n`);
  for (const item of section.pages) if ('pages' in item) order(item);
};
order(site);

// The format of Netlify. The old site has every page in a folder of its own.
const redirects = pages.map((page) => {
  const old = page.old.replace(/\.md$/, '').replace(/(^|\/)index$/, '');
  const from = `/${encodeURI(old)}${old ? '/' : ''}`;
  return `${from} ${NEW_SITE}/${page.slug}${page.slug ? '/' : ''} 301!`;
});
write(join(import.meta.dirname, 'redirects.txt'), `${redirects.join('\n')}\n`);
console.log(`${pages.length} pages written to content/docs.`);
