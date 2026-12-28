import browserCollections from 'fumadocs-mdx:collections/browser';
import { createFileRoute, notFound } from '@tanstack/react-router';
import { useFumadocsLoader } from 'fumadocs-core/source/client';
import { DocsLayout } from 'fumadocs-ui/layouts/docs';
import { DocsBody, DocsDescription, DocsPage, DocsTitle } from 'fumadocs-ui/layouts/docs/page';
import { mdxComponents } from '@/components/mdx';
import { Route as Root } from '@/routes/__root';

export const Route = createFileRoute('/$')({
  component: Page,
  loader: async ({ params, parentMatchPromise }) => {
    const site = (await parentMatchPromise).loaderData;
    const page = site?.pages[(params._splat ?? '').replace(/\/$/, '')];
    if (!page) throw notFound();
    await content.preload(page.path);
    return page;
  },
  head: ({ loaderData: page }) =>
    page
      ? {
          meta: [
            { title: `${page.title} | Plato documentation` },
            ...(page.description ? [{ name: 'description', content: page.description }] : []),
          ],
        }
      : {},
});

const content = browserCollections.docs.createClientLoader({
  component({ toc, frontmatter, default: MDX }) {
    return (
      <DocsPage toc={toc}>
        <DocsTitle>{frontmatter.title}</DocsTitle>
        <DocsDescription>{frontmatter.description}</DocsDescription>
        <DocsBody>
          <MDX components={mdxComponents} />
        </DocsBody>
      </DocsPage>
    );
  },
});

function Page() {
  const { path } = Route.useLoaderData();
  const { pageTree } = useFumadocsLoader(Root.useLoaderData());

  return (
    // The header of the site has the name, the links and the theme switch.
    <DocsLayout
      tree={pageTree}
      nav={{ title: 'Documentation', url: '/' }}
      themeSwitch={{ enabled: false }}
    >
      {content.useContent(path)}
    </DocsLayout>
  );
}
