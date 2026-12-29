import { rehypeCodeDefaultOptions } from 'fumadocs-core/mdx-plugins';
import { pageSchema } from 'fumadocs-core/source/schema';
import { defineConfig, defineDocs } from 'fumadocs-mdx/config';
import rehypeKatex from 'rehype-katex';
import remarkMath from 'remark-math';
import { z } from 'zod';
import { remarkDiagrams } from './src/mdx/remark-diagrams';
import { remarkSettings } from './src/mdx/remark-settings';

export const docs = defineDocs({
  dir: 'content/docs',
  docs: {
    schema: pageSchema.extend({
      title: z.string().refine((title) => title.split(' ').length <= 5, 'at most five words'),
      /** One sentence below the title, also for search engines. */
      description: z.string(),
      /** A shorter title for the sidebar. */
      navTitle: z.string().optional(),
      /** The section of the configuration file that the settings of the page are in. */
      section: z.string().optional(),
    }),
  },
});

export default defineConfig({
  mdxOptions: {
    rehypeCodeOptions: {
      ...rehypeCodeDefaultOptions,
      // The default themes have comments and names below a contrast of 4.5.
      themes: { light: 'github-light-default', dark: 'github-dark-default' },
    },
    remarkPlugins: [remarkMath, remarkSettings, remarkDiagrams],
    // Formulas first: the code highlighter would take them for code.
    rehypePlugins: (plugins) => [[rehypeKatex, { strict: true, throwOnError: true }], ...plugins],
  },
});
