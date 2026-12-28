import { globSync } from 'node:fs';
import tailwindcss from '@tailwindcss/vite';
import { tanstackStart } from '@tanstack/react-start/plugin/vite';
import react from '@vitejs/plugin-react';
import mdx from 'fumadocs-mdx/vite';
import { defineConfig } from 'vite';
import tsConfigPaths from 'vite-tsconfig-paths';

// The only place that knows where the site is served. The router, the links, the
// assets and the search index all follow it. It must start and end with a slash.
const base = process.env.DOCS_BASE ?? '/plato/docs/';

// One address per file: `index` is the page of its folder.
const pages = globSync('content/docs/**/*.mdx').map((file) => {
  const slug = file
    .replaceAll('\\', '/')
    .replace(/^content\/docs\//, '')
    .replace(/\.mdx$/, '')
    .replace(/(^|\/)index$/, '');
  return { path: `${base}${slug}` };
});

export default defineConfig({
  base,
  server: { port: 3000 },
  plugins: [
    mdx(await import('./source.config')),
    tailwindcss(),
    tsConfigPaths({ projects: ['./tsconfig.json'] }),
    tanstackStart({
      // Every page is written to dist/client as a file. Nothing runs on the server.
      // The list is explicit: a page that no link reaches is still built, and a
      // wrong link is found by scripts/check-build.ts instead of being skipped.
      pages: [
        ...pages,
        {
          path: `${base}404`,
          prerender: { outputPath: '/404.html' },
        },
        {
          path: `${base}search.json`,
          prerender: { outputPath: '/search.json' },
        },
      ],
      prerender: {
        enabled: true,
        crawlLinks: false,
        autoStaticPathsDiscovery: false,
      },
    }),
    react(),
  ],
});
