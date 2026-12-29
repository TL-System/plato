import { SiteLink } from '@/components/link';

export function NotFound() {
  return (
    <main
      id="nd-page"
      className="mx-auto flex w-full max-w-xl flex-1 flex-col justify-center gap-4 px-4 py-24"
    >
      <h1 className="text-3xl font-semibold">Page not found</h1>
      <p className="text-fd-muted-foreground">
        There is no page at this address in the documentation of Plato.
      </p>
      <p>
        <SiteLink href="/" className="font-medium underline">
          Go to the start page
        </SiteLink>
      </p>
    </main>
  );
}
