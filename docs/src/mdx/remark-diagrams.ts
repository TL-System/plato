import { renderMermaidSVG } from 'beautiful-mermaid';
import type { Root } from 'mdast';
import type { Transformer } from 'unified';
import { visit } from 'unist-util-visit';

/**
 * Draws every ```mermaid block while the site is built. The picture takes its colors
 * and fonts from the page (see `.diagram` in app.css), so it follows the theme, and
 * the reader needs neither JavaScript nor the 2.7 MB of Mermaid.
 * A text for people who cannot see it goes after the language: ```mermaid One round
 */
export function remarkDiagrams(): Transformer<Root, Root> {
  return (tree) => {
    visit(tree, 'code', (node, index, parent) => {
      if (node.lang !== 'mermaid' || !parent || index === undefined) return;
      if (!node.meta) throw new Error('A diagram needs a description: ```mermaid One round');
      const svg = renderMermaidSVG(node.value)
        // The library asks Google for its font and sets its own colors.
        .replace(/@import url\([^)]*\);/, '')
        .replace(/text \{ font-family:[^}]*\}/, '')
        .replace(/ style="[^"]*"/, '');
      if (/https?:(?!\/\/www\.w3\.org)/.test(svg)) throw new Error('A diagram loads a file.');
      parent.children[index] = {
        type: 'mdxJsxFlowElement',
        name: 'Diagram',
        attributes: [
          { type: 'mdxJsxAttribute', name: 'label', value: node.meta },
          { type: 'mdxJsxAttribute', name: 'svg', value: svg },
        ],
        children: [],
      };
    });
  };
}
