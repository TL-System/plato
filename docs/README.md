# Building and previewing the documentation

Run commands from the repository root with Python 3.14 and uv available.
The [installation guide](docs/install.md#building-the-documentation) describes
the locked docs environment and its configurable paths.

Build the static website:

```bash
PLATO_DOCS_PYTHON="$(uv python find 3.14)" ./docs/build.sh
```

The build script provisions `.venv-docs` from the root lockfile, checks dependency
parity, and runs MkDocs in strict mode. The HTML output is in `docs/site`.
It provisions `.venv-docs-bootstrap` only if uv 0.14.0 is not already available.

After a successful build, preview edits with the provisioned docs interpreter:

```bash
.venv-docs/bin/python -m mkdocs serve --strict -f docs/mkdocs.yml
```

Open `http://127.0.0.1:8000/` and stop the server with `Ctrl-C` when finished.
If you set `PLATO_DOCS_ENVIRONMENT` for the build, use that environment's
`bin/python` in the serve command as well.

## The new documentation website

The pages in `docs/docs` are moving to a new website, which will be served at
`https://iqua.ece.toronto.edu/plato/docs/`. It uses
[Fumadocs](https://fumadocs.dev) and TanStack Start. The build writes plain
files, so the server needs no Node process. Until the switch, MkDocs stays the
published documentation: edit `docs/docs`, not `docs/content`.

Install [Bun](https://bun.sh) and run these commands in `docs/`:

```bash
bun install
bun run migrate         # write content/docs again from docs/docs
bun run build           # write the website to dist/client
bun run serve           # show the built website the way the server does
```

`bun run dev` shows changes while you edit. These checks find problems:

| Command | What it checks |
| --- | --- |
| `bun run check` | Every page was written. Every link, anchor and file exists. Nothing loads from another domain. |
| `bun run check:browser` | All pages in Chromium and WebKit, on a large screen and a phone, light and dark. Links, menu, search and theme, and pages without JavaScript. |
| `bun run migrate:check` | The new pages have every setting, default, code block, table row, link and sentence of the MkDocs pages. Run `docs/build.sh` first. |
| `bun run types:check` and `bun run lint` | The code of the website. |

The address is set once, as `base` in `vite.config.ts`. To try another one, set
`DOCS_BASE`, such as `DOCS_BASE=/docs/`, for the build and the checks.

Write a setting like this. Its name becomes a heading with an anchor, and the
search finds it as `server.ping_interval`:

```mdx
<Setting name="ping_interval" type="number of seconds" default="25">

The time between two pings.

</Setting>
```

`default` and `values` are shown as code. With backticks, they are a sentence:
``default="same as `port`"``. A `mermaid` code block becomes a picture in the
colors of the site. It needs a description after the language:
```` ```mermaid One round ````.

The text font is Söhne, a commercial font. Its files are on the group's website
and must not be added to this repository. Without them, the pages use Helvetica
Neue or Arial. See `src/styles/app.css`.
