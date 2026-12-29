import { Link } from '@tanstack/react-router';
import type { ComponentProps } from 'react';

type Props = ComponentProps<'a'> & { prefetch?: boolean };

/**
 * The link for all addresses inside the site. The one of Fumadocs hands the anchor to
 * the router as a part of the path, which then puts its slash after it: /page#part/.
 */
export function SiteLink({ href = '#', prefetch = true, ...props }: Props) {
  if (!href.startsWith('/')) return <a href={href} {...props} />;
  const [to, hash] = href.split('#', 2);
  return <Link to={to} hash={hash} preload={prefetch ? 'intent' : false} {...props} />;
}
