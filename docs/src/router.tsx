import { type AnyRouter, createRouter } from '@tanstack/react-router';
import { defaultGetScrollRestorationKey, scrollRestorationCache } from '@tanstack/router-core';
import { NotFound } from '@/components/not-found';
import { routeTree } from './routeTree.gen';

export function getRouter() {
  const router = createRouter({
    routeTree,
    defaultPreload: 'intent',
    scrollRestoration: true,
    // Pages are folders with an index.html. nginx redirects to the slash.
    trailingSlash: 'always',
    defaultNotFoundComponent: NotFound,
  });
  if (typeof window !== 'undefined') keepWindowPosition(router);
  return router;
}

/**
 * The router saves the position of what has scrolled. If that was only the menu, it takes
 * the page for restored after a reload and does not go to the anchor in the address. So
 * the position of the page is always saved with it.
 */
function keepWindowPosition(router: AnyRouter) {
  router.subscribe('onRendered', ({ toLocation }) => {
    requestAnimationFrame(() => {
      scrollRestorationCache?.set((state) => {
        const key = defaultGetScrollRestorationKey(toLocation);
        state[key] ||= {} as (typeof state)[string];
        state[key].window ||= { scrollX: window.scrollX, scrollY: window.scrollY };
        return state;
      });
    });
  });
}
