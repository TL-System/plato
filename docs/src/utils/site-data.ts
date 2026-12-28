import { createServerOnlyFn } from '@tanstack/react-start';
import { source } from '@/utils/source';

export interface PageInfo {
  /** The file below content/docs. */
  path: string;
  title: string;
  description: string;
}

/**
 * The page tree and the list of pages. This runs only while the site is built: the
 * result is part of every page, so moving between pages needs no server.
 */
export const getSiteData = createServerOnlyFn(async () => {
  const pages: Record<string, PageInfo> = {};
  for (const page of source.getPages()) {
    pages[page.slugs.join('/')] = {
      path: page.path,
      title: page.data.title,
      description: page.data.description ?? '',
    };
  }
  return {
    pages,
    pageTree: await source.serializePageTree(source.getPageTree()),
  };
});
