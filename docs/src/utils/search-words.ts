import type { Tokenizer } from '@orama/orama';

/**
 * Splits text into the words of the search. The one of Orama takes server.port for two
 * common words; here it is also a word of its own, so that a setting or a class is
 * found by its full name. The build and the browser must use the same function.
 */
export const searchWords: Tokenizer = {
  language: 'english',
  normalizationCache: new Map(),
  tokenize(text, _language, property) {
    // The search looks only at the text, so the addresses need no room in the index.
    if (typeof text !== 'string' || (property && property !== 'content')) return [];
    const words = new Set<string>();
    const plain = text
      .toLowerCase()
      .normalize('NFKD')
      .replace(/\p{Diacritic}/gu, '');
    for (const [word] of plain.matchAll(/[\p{L}\p{N}_]+(?:['.-][\p{L}\p{N}_]+)*/gu)) {
      words.add(word);
      for (const part of word.split('.')) words.add(part);
    }
    return [...words];
  },
};
