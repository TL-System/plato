import { createRouter } from '@tanstack/react-router';
import { NotFound } from '@/components/not-found';
import { routeTree } from './routeTree.gen';

export function getRouter() {
  return createRouter({
    routeTree,
    defaultPreload: 'intent',
    scrollRestoration: true,
    // Pages are folders with an index.html. nginx redirects to the slash.
    trailingSlash: 'always',
    defaultNotFoundComponent: NotFound,
  });
}
