// Reading built HTML in the checks.
import { type DefaultTreeAdapterTypes, parse } from 'parse5';

export type Node = DefaultTreeAdapterTypes.ChildNode;
export type Element = DefaultTreeAdapterTypes.Element;

export const isElement = (node: Node): node is Element => 'tagName' in node;
export const attr = (node: Element, name: string) =>
  node.attrs.find((item) => item.name === name)?.value;
export const hasClass = (node: Element, name: string) =>
  (attr(node, 'class') ?? '').split(/\s+/).includes(name);

export function* elements(node: { childNodes: Node[] }): Generator<Element> {
  for (const child of node.childNodes) {
    if (!isElement(child)) continue;
    yield child;
    yield* elements(child);
  }
}

export function find(html: string, test: (node: Element) => boolean): Element | undefined {
  for (const node of elements(parse(html))) if (test(node)) return node;
}

export function text(node: Node): string {
  if ('value' in node) return node.value;
  return 'childNodes' in node ? node.childNodes.map(text).join('') : '';
}
