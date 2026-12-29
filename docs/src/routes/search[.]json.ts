import { createFileRoute } from '@tanstack/react-router';
import { createFromSource } from 'fumadocs-core/search/server';
import { searchWords } from '@/utils/search-words';
import { source } from '@/utils/source';

const search = createFromSource(source, {
  tokenizer: searchWords,
  // Results are never sorted by a field; without this the file is a fifth larger.
  sort: { enabled: false },
});

// The build writes the answer to search.json. The browser loads it and searches in it.
export const Route = createFileRoute('/search.json')({
  server: { handlers: { GET: () => search.staticGET() } },
});
