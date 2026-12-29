import { docs } from 'fumadocs-mdx:collections/server';
import { loader } from 'fumadocs-core/source';
import { lucideIconsPlugin } from 'fumadocs-core/source/lucide-icons';

// The order in the sidebar is in the meta.json of each folder. The router adds the
// base path of the site to every address.
export const source = loader({
  source: docs.toFumadocsSource(),
  baseUrl: '/',
  plugins: [lucideIconsPlugin()],
  pageTree: {
    transformers: [
      {
        file(node, path) {
          const file = path ? this.storage.read(path) : undefined;
          if (file?.format === 'page' && file.data.navTitle) node.name = file.data.navTitle;
          return node;
        },
      },
    ],
  },
});
