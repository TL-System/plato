import {
  createRootRoute,
  HeadContent,
  Outlet,
  Scripts,
  useRouterState,
} from '@tanstack/react-router';
import type { SharedProps } from 'fumadocs-ui/contexts/search';
import { RootProvider } from 'fumadocs-ui/provider/tanstack';
import { lazy, useState } from 'react';
import { Header } from '@/components/header';
import { SiteLink } from '@/components/link';
import appCss from '@/styles/app.css?url';
import { getSiteData } from '@/utils/site-data';

const Search = lazy(() => import('@/components/search'));

/** The code of the search is a third of the site. It loads when somebody opens it. */
function SearchDialog(props: SharedProps) {
  const [used, setUsed] = useState(false);
  if (props.open && !used) setUsed(true);
  return used ? <Search {...props} /> : null;
}

export const Route = createRootRoute({
  loader: () => getSiteData(),
  // The data is in the page already and does not change.
  staleTime: Number.POSITIVE_INFINITY,
  head: () => ({
    meta: [
      { charSet: 'utf-8' },
      { name: 'viewport', content: 'width=device-width, initial-scale=1' },
      { title: 'Plato documentation' },
    ],
    links: [
      { rel: 'stylesheet', href: appCss },
      {
        rel: 'icon',
        href: `${import.meta.env.BASE_URL}favicon.svg`,
        type: 'image/svg+xml',
      },
    ],
  }),
  component: RootComponent,
});

function RootComponent() {
  // The server shows 404.html at any address. The router would look for that address and
  // not find it, so this page stays plain HTML.
  const plain = useRouterState({
    select: (state) => state.matches.some((match) => match.routeId === '/404'),
  });

  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <HeadContent />
      </head>
      <body>
        <a className="skip" href="#nd-page">
          Skip to the text
        </a>
        <RootProvider components={{ Link: SiteLink }} search={{ SearchDialog }}>
          <Header plain={plain} />
          <Outlet />
        </RootProvider>
        <noscript>
          <PageList />
        </noscript>
        {plain ? null : <Scripts />}
      </body>
    </html>
  );
}

/** Folders in the sidebar and the menu on a phone need JavaScript. This list does not. */
function PageList() {
  const { pages } = Route.useLoaderData();
  return (
    <nav className="page-list" aria-label="All pages">
      <h2>All pages</h2>
      <ul>
        {Object.entries(pages).map(([slug, page]) => (
          <li key={slug}>
            <SiteLink href={`/${slug}`}>{page.title}</SiteLink>
          </li>
        ))}
      </ul>
    </nav>
  );
}
