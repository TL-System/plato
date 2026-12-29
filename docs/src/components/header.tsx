import { Moon, Sun } from 'lucide-react';
import { useTheme } from 'next-themes';
import { SiteLink } from '@/components/link';
import { GITHUB_URL, PROJECT_URL } from '@/utils/links';

export function Header({ plain = false }: { plain?: boolean }) {
  return (
    <header className="site-header">
      <a href={PROJECT_URL} className="brand">
        Plato
      </a>
      <nav aria-label="Site">
        <a href={PROJECT_URL}>Project</a>
        <SiteLink href="/" aria-current="page">
          Docs
        </SiteLink>
        <a href={GITHUB_URL}>GitHub</a>
      </nav>
      {plain ? null : <ThemeToggle />}
    </header>
  );
}

function ThemeToggle() {
  const { resolvedTheme, setTheme } = useTheme();
  // Both icons are in the page and CSS shows one, so the HTML is right before the
  // theme is known.
  return (
    <button
      type="button"
      className="theme-toggle"
      aria-label="Switch between light and dark theme"
      onClick={() => setTheme(resolvedTheme === 'dark' ? 'light' : 'dark')}
    >
      <Moon className="size-[18px] dark:hidden" strokeWidth={1.5} aria-hidden />
      <Sun className="hidden size-[18px] dark:block" strokeWidth={1.5} aria-hidden />
    </button>
  );
}
