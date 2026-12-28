import defaultMdxComponents from 'fumadocs-ui/mdx';
import type { ReactNode } from 'react';

/** A setting of the configuration file, or a method. src/mdx/remark-settings.ts writes its head. */
function Entry({ children }: { children?: ReactNode }) {
  return <section className="entry">{children}</section>;
}

/** Text that is folded away at first. It opens without JavaScript. */
function Fold({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <details className="fold">
      <summary>{title}</summary>
      {children}
    </details>
  );
}

function Diagram({ label, svg }: { label: string; svg: string }) {
  return (
    <figure
      className="diagram not-prose"
      role="img"
      aria-label={label}
      // biome-ignore lint/a11y/noNoninteractiveTabindex: a wide diagram scrolls in its frame, also with the keys
      tabIndex={0}
    >
      {/* biome-ignore lint/security/noDangerouslySetInnerHtml: drawn by the build from our own text */}
      <div dangerouslySetInnerHTML={{ __html: svg }} />
    </figure>
  );
}

export const mdxComponents = {
  ...defaultMdxComponents,
  Setting: Entry,
  Method: Entry,
  Fold,
  Diagram,
};
