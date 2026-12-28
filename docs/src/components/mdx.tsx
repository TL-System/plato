import defaultMdxComponents from 'fumadocs-ui/mdx';
import type { ReactNode } from 'react';
import { SiteLink } from '@/components/link';
import type { IndexEntry } from '@/mdx/remark-settings';

/** A setting of the configuration file, or a method. src/mdx/remark-settings.ts writes its head. */
function Entry({ children }: { children?: ReactNode }) {
  return <section className="entry">{children}</section>;
}

/** The command, paper and source of a federated learning method. */
function MethodInfo({ children }: { children?: ReactNode }) {
  return <div className="method-info">{children}</div>;
}

/** The part of the index of all settings for one section of the configuration file. */
function SettingsTable({ entries }: { entries: string }) {
  return (
    <table className="settings-table">
      <thead>
        <tr>
          <th>Setting</th>
          <th>Type</th>
          <th>Default</th>
        </tr>
      </thead>
      <tbody>
        {(JSON.parse(entries) as IndexEntry[]).map(({ name, href, type, initial, method }) => (
          <tr key={href}>
            <td>
              <SiteLink href={href}>
                <code>{name}</code>
              </SiteLink>
              {method && <small>{method}</small>}
            </td>
            <td>{type}</td>
            <td>
              <Value text={initial} />
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Value({ text }: { text: string }) {
  if (['', 'none', 'required'].includes(text)) return text;
  if (!text.includes('`')) return <code>{text}</code>;
  // biome-ignore lint/suspicious/noArrayIndexKey: the parts never change
  return text.split('`').map((part, index) => (index % 2 ? <code key={index}>{part}</code> : part));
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
  MethodInfo,
  SettingsTable,
  Fold,
  Diagram,
};
