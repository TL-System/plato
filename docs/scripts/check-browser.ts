// Opens the built site in Chromium and WebKit, on a large screen and on a phone, light
// and dark, behind the server of serve.ts. Every page must load without an error, a
// missing file, a request outside the site, or sideways scrolling, and with readable
// contrast. Then it uses the site: links, menu, search, theme, back, reload, no JavaScript.
//
//   bun run build && bun scripts/check-browser.ts [--root DIR] [--shots DIR]
//
// --root has the files of the group site, with the fonts in plato/fonts. Without it, only
// the fonts may be missing. The browsers come from `bunx playwright install chromium webkit`.
import { globSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { type BrowserContext, chromium, type Page, webkit } from 'playwright';
import { serve } from './serve';

const args = process.argv.slice(2);
const option = (name: string) => (args.includes(name) ? args[args.indexOf(name) + 1] : undefined);
const siteRoot = option('--root');
const shots = option('--shots');
const base = process.env.DOCS_BASE ?? '/plato/docs/';
const root = join(import.meta.dirname, '..');

const { server, port } = await serve({ build: join(root, 'dist/client'), base, root: siteRoot });
const origin = `http://127.0.0.1:${port}`;
const home = `${origin}${base}`;
const slugs = globSync('**/*.mdx', { cwd: join(root, 'content/docs') })
  .map((file) => file.replace(/\.mdx$/, '/').replace(/(^|\/)index\/$/, '$1'))
  .sort();

const SCREENS = { desktop: { width: 1440, height: 900 }, phone: { width: 360, height: 740 } };
const SHOTS: Record<string, string> = {
  start: '',
  configuration: 'configuration/',
  server: 'configuration/server/',
  asynchronous: 'methods/asynchronous/',
  math: 'methods/client-training/',
  table: 'project/release-notes/',
};

/** The settings are only tried once their pages have a text. */
const settings = ['server', 'trainer'].every(
  (page) =>
    !readFileSync(join(root, `content/docs/configuration/${page}.mdx`), 'utf8').includes(
      '{/* to be written */}',
    ),
);
if (!settings)
  console.log('The pages of settings are to be written. Not tried: links to settings.');

const problems: string[] = [];
let where = '';
const fail = (text: string) => problems.push(`${where}: ${text}`);
const expect = (value: unknown, text: string) => {
  if (!value) fail(text);
};

function watch(context: BrowserContext) {
  const font = (url: string) => url.startsWith(`${origin}/plato/fonts/`);
  context.on('request', (request) => {
    const url = request.url();
    if (/^(data|blob):/.test(url) || url.startsWith(home) || font(url)) return;
    if (`${url}/` !== home) fail(`asks for ${url}`);
  });
  context.on('response', (response) => {
    const url = response.url();
    if (response.status() >= 400 && !(font(url) && !siteRoot)) fail(`${response.status()} ${url}`);
  });
  context.on('console', (message) => {
    if (!['error', 'warning'].includes(message.type())) return;
    if (font(message.location().url) && !siteRoot) return;
    fail(`console: ${message.text().slice(0, 300)}`);
  });
  context.on('weberror', (error) => fail(`error: ${error.error().message.slice(0, 300)}`));
}

/** Text with less contrast than 4.5, or 3 for large text. */
const contrast = () => {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 1;
  const pen = canvas.getContext('2d', { willReadFrequently: true });
  if (!pen) throw new Error('no canvas');
  const cache = new Map<string, number[]>();
  const rgba = (color: string) => {
    let known = cache.get(color);
    if (!known) {
      pen.clearRect(0, 0, 1, 1);
      pen.fillStyle = color;
      pen.fillRect(0, 0, 1, 1);
      const [r = 0, g = 0, b = 0, a = 0] = pen.getImageData(0, 0, 1, 1).data;
      known = [r, g, b, a / 255];
      cache.set(color, known);
    }
    return known;
  };
  const over = (top: number[], below: number[]) =>
    [0, 1, 2].map((i) => (top[i] ?? 0) * (top[3] ?? 1) + (below[i] ?? 0) * (1 - (top[3] ?? 1)));
  const light = (color: number[]) => {
    const [r = 0, g = 0, b = 0] = color.map((value) => {
      const part = value / 255;
      return part <= 0.04045 ? part / 12.92 : ((part + 0.055) / 1.055) ** 2.4;
    });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  const behind = (element: Element | null): number[] => {
    if (!element) return [255, 255, 255];
    const color = rgba(getComputedStyle(element).backgroundColor);
    return color[3] === 1 ? color : over(color, behind(element.parentElement));
  };
  const bad = new Set<string>();
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const element = walker.currentNode.parentElement;
    const text = walker.currentNode.nodeValue?.trim();
    if (!element || !text || !element.checkVisibility({ opacityProperty: true })) continue;
    if (element.closest('script, style, noscript, .katex-mathml, .skip')) continue;
    const style = getComputedStyle(element);
    const below = behind(element);
    const values = [light(over(rgba(style.color), below)), light(below)].sort((a, b) => b - a);
    const ratio = ((values[0] ?? 0) + 0.05) / ((values[1] ?? 0) + 0.05);
    const size = Number.parseFloat(style.fontSize);
    const large = size >= 24 || (size >= 18.66 && Number(style.fontWeight) >= 700);
    if (ratio < (large ? 3 : 4.5)) bad.add(`${ratio.toFixed(2)} "${text.slice(0, 40)}"`);
  }
  return [...bad].slice(0, 5);
};

const settle = (page: Page) => page.waitForLoadState('networkidle');
const address = (page: Page) => page.url().replace(origin, '');

async function everyPage(context: BrowserContext, name: string, dark: boolean) {
  const page = await context.newPage();
  for (const slug of slugs) {
    where = `${name} /${slug}`;
    await page.goto(home + slug);
    await settle(page);
    const state = await page.evaluate(() => ({
      dark: document.documentElement.classList.contains('dark'),
      wide: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      headings: document.querySelectorAll('h1').length,
    }));
    expect(state.dark === dark, 'has the wrong theme');
    expect(state.wide <= 0, `scrolls ${state.wide} px to the side`);
    expect(state.headings === 1, `has ${state.headings} titles`);
    for (const line of await page.evaluate(contrast)) fail(`contrast ${line}`);
  }
  for (const [shot, slug] of shots ? Object.entries(SHOTS) : []) {
    await page.goto(home + slug);
    await settle(page);
    await page.screenshot({ path: join(shots ?? '', `${shot}-${name.replaceAll(' ', '-')}.png`) });
  }
  await page.close();
}

async function use(context: BrowserContext, name: string, phone: boolean) {
  const page = await context.newPage();
  const at = async (path: string, text: string) => {
    await page
      .waitForURL(`${origin}${path}`, { timeout: 5000 })
      .catch(() => fail(`${text} leads to ${address(page)}, not ${path}`));
    // A link that is now below the mouse starts to load. Leaving at once would stop it.
    await page.waitForTimeout(300);
    await settle(page);
    where = `${name} after ${text}`;
  };
  const inView = (id: string) =>
    page.evaluate((anchor) => {
      const top = document.getElementById(anchor)?.getBoundingClientRect().top ?? -1;
      return top >= 0 && top < innerHeight / 2;
    }, id);

  where = `${name} use`;
  await page.goto(home.replace(/\/$/, ''));
  await at(base, 'the address without a slash');

  await page.keyboard.press('Tab');
  if (name.startsWith('chromium'))
    expect(await page.evaluate(() => document.activeElement?.className === 'skip'), 'no skip link');

  const open = async (folder: string, name: string) => {
    if (phone)
      await page.locator('#nd-subnav').getByRole('button', { name: 'Open Sidebar' }).click();
    const menu = phone ? page.locator('#nd-sidebar-mobile') : page.locator('#nd-sidebar');
    const link = menu.getByRole('link', { name, exact: true });
    // The arrow unfolds a section. Its name may lead to a page.
    const section = menu.locator('a, button').filter({ hasText: new RegExp(`^${folder}$`) });
    if (!(await link.isVisible())) await section.locator('svg').click();
    await link.click();
  };
  // A section has a page of its own, which lists its pages.
  await page.goto(`${home}methods`);
  await at(`${base}methods/`, 'a section without a slash');
  await page.locator('article a', { hasText: 'Split learning' }).click();
  await at(`${base}methods/split-learning/`, 'the list of a section');
  await page.goto(home);
  await settle(page);

  await open('Configuration', 'server');
  await at(`${base}configuration/server/`, 'the menu');
  await page
    .waitForFunction(() => document.title.startsWith('Server settings'), null, { timeout: 5000 })
    .catch(() => fail('the title did not change'));
  await page.goBack();
  await at(base, 'back');

  await open('Project', 'Changes in 2.0.0');
  await at(`${base}project/release-notes/`, 'the menu');
  await page.locator('article a[href$="archived-examples/#fedtp"]').click();
  await at(`${base}project/archived-examples/#fedtp`, 'a link in the text');
  await page.waitForTimeout(300);
  expect(await inView('fedtp'), 'the page is not at the anchor');
  await page.reload();
  await settle(page);
  expect(await inView('fedtp'), 'reload loses the anchor');

  await page.goto(`${home}project/release-notes#privacy-fixes`);
  await at(`${base}project/release-notes/#privacy-fixes`, 'a deep link');
  expect(await inView('privacy-fixes'), 'the anchor of a deep link is not in view');

  const search = async (words: string, result: string, path: string) => {
    if (phone)
      await page.locator('#nd-subnav').getByRole('button', { name: 'Open Search' }).click();
    else await page.keyboard.press('ControlOrMeta+k');
    await page.getByRole('dialog').getByRole('textbox').fill(words);
    const first = page.getByRole('dialog').getByRole('button', { name: result, exact: true });
    await first.first().waitFor();
    if (shots)
      await page.screenshot({ path: join(shots, `search-${name.replaceAll(' ', '-')}.png`) });
    await first.first().click();
    await at(`${base}${path}`, `the search for ${words}`);
  };
  await search('privacy fixes', 'Privacy fixes', 'project/release-notes/#privacy-fixes');
  if (settings) {
    await search(
      'trainer.max_concurrency',
      'trainer.max_concurrency',
      'configuration/trainer/#max_concurrency',
    );
    await page.goto(`${home}configuration/`);
    await settle(page);
    await page.locator('article a', { hasText: 'server.ping_interval' }).click();
    await at(`${base}configuration/server/#ping_interval`, 'the index of all settings');
  }

  const theme = () => page.evaluate(() => document.documentElement.classList.contains('dark'));
  const before = await theme();
  await page.getByRole('button', { name: 'Switch between light and dark theme' }).click();
  expect((await theme()) !== before, 'the theme switch does nothing');
  await page.reload();
  await settle(page);
  expect((await theme()) !== before, 'reload loses the theme');
  await page.close();
}

async function withoutScript(context: BrowserContext, name: string) {
  const page = await context.newPage();
  where = `${name} without JavaScript`;
  await page.goto(`${home}project/release-notes/`);
  const words = (await page.locator('article').innerText()).split(/\s+/).length;
  expect(words > 1500, `the page has only ${words} words`);
  expect(await page.locator('#privacy-fixes').isVisible(), 'a heading is not visible');
  const wide = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  expect(wide <= 0, `scrolls ${wide} px to the side`);
  await page.locator('.page-list a', { hasText: 'Installation' }).click();
  await page.waitForURL(`${home}install/`);
  // The page for a wrong address. On the server, nginx decides whether it is shown.
  await page.goto(`${home}404.html`);
  expect(await page.getByRole('heading', { name: 'Page not found' }).isVisible(), 'no 404 page');
  await page.getByRole('link', { name: 'Go to the start page' }).click();
  await page.waitForURL(home);
  await page.close();
}

for (const engine of [chromium, webkit]) {
  const browser = await engine.launch();
  for (const [screen, viewport] of Object.entries(SCREENS))
    for (const colorScheme of ['light', 'dark'] as const) {
      const name = `${engine.name()} ${screen} ${colorScheme}`;
      const context = await browser.newContext({ viewport, colorScheme });
      watch(context);
      await everyPage(context, name, colorScheme === 'dark');
      await use(context, name, screen === 'phone').catch((error) => fail(error.message));
      await context.close();
      const plain = await browser.newContext({ viewport, colorScheme, javaScriptEnabled: false });
      watch(plain);
      await withoutScript(plain, name).catch((error) => fail(error.message));
      await plain.close();
      console.log(`${name}: ${slugs.length} pages, ${problems.length} problems so far`);
    }
  await browser.close();
}
server.close();
for (const problem of [...new Set(problems)]) console.error(problem);
console.log(problems.length ? `${problems.length} problems.` : 'No problems.');
process.exit(problems.length ? 1 : 0);
