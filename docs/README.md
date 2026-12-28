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

`docs/content` has the pages of the new website, which will be served at
`https://iqua.ece.toronto.edu/plato/docs/`. Until the switch, MkDocs stays the
published documentation. With [Bun](https://bun.sh), run these in `docs/`:

```bash
bun install
bun run dev      # http://localhost:3000/plato/docs/, follows your changes
bun run build    # write plain files to dist/client
bun run check    # after a build: every page, link and anchor exists
bun run serve    # show the built site the way the server does, on a free port
bun run lint
```

`bun run check:browser` opens all pages in Chromium and WebKit. The address is
`base` in `vite.config.ts`. The text font, Söhne, is commercial: its files are on
the group's website and must not enter this repository. Without them, the pages use
Helvetica Neue or Arial.

### Write a page

A page is one `.mdx` file in `content/docs`, named in the `meta.json` of its folder.
It starts with a `title` of at most five words and a `description` of one sentence,
which stands below the title. Use `##` and `###` for headings. Write `\{` and `\<`
outside code. Formulas are `$x$` and `$$x$$`. Links start at the root of the site:
`[seed](/configuration/server#random_seed)`.

**Settings.** The name becomes an anchor, the search finds `server.ping_interval`, and
the index in `configuration/index.mdx` lists it.

```mdx
<Setting name="ping_interval" type="number of seconds" default="25">

The time between two pings.

</Setting>
```

- On a page with `section: server` at its top, names are short. On all other pages,
  write `name="server.ping_interval"`; that is then also the anchor.
- Every setting has a `type` and either `default="..."`, `default="none"` or `required`.
  Only `type="table"` needs no default. Put the settings of a table inside it.
- `values` and `default` are code. With backticks they are a sentence:
  ``default="same as `port`"``. `values` is for a short list; explain longer ones in the text.

**Methods.** One `##` heading for each. After what it does comes its head, then its own
settings, then paragraphs that start with **Differences from the paper.** and **Limits.**

````mdx
<MethodInfo
  code="examples/async/fedbuff"
  paper="J. Nguyen et al. Federated Learning with Buffered Asynchronous Aggregation. AISTATS 2022"
  link="https://arxiv.org/abs/2106.06639"
  settings="server.synchronous, server.minimum_clients_aggregated"
>

```bash
uv run examples/async/fedbuff/fedbuff.py -c examples/async/fedbuff/fedbuff_cifar10.toml
```

</MethodInfo>
````

`code` must exist in the repository. `settings` links to settings that the
configuration pages describe. `paper` and `settings` may be left out.

**Other parts.** `<Method name="configure()">` describes a function, like a setting.
`<Callout type="warn" title="...">` is a box (`info`, `warn`, `idea`), `<Fold title="...">`
hides a long text, and `<Cards>` with `<Card title="..." href="...">` shows links.
`<PageList />` in the `index.mdx` of a folder lists its pages with their descriptions.
A code block starts with ` ```toml title="server.toml" ` to have a title. A diagram is a
`mermaid` block with a description for readers who cannot see it: ` ```mermaid One round `.
