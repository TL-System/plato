// Serves the built site the way nginx does on iqua.ece.toronto.edu, to look at it
// and to test it. Nothing here runs in production.
//
//   bun scripts/serve.ts            a free port
//   bun scripts/serve.ts 4400       this port
//   bun scripts/serve.ts --root DIR DIR holds the files of the group site
//
// The rule of that server, checked against the public site on 28 December 2026:
//   try_files $uri $uri.html $uri/ =404;  index index.html;  error_page 404 /404.html;
// A folder without its slash gives 301 to the slash, a folder without index.html 403.
import { existsSync, readFileSync, realpathSync, statSync } from 'node:fs';
import { createServer, type Server } from 'node:http';
import { extname, join, resolve } from 'node:path';

const TYPES: Record<string, string> = {
  '.css': 'text/css',
  '.html': 'text/html',
  '.ico': 'image/x-icon',
  '.jpg': 'image/jpeg',
  '.js': 'application/javascript',
  '.json': 'application/json',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.txt': 'text/plain',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.xml': 'text/xml',
};

export interface ServeOptions {
  /** The built site. */
  build: string;
  /** Its address, with a slash at both ends. */
  base: string;
  /** The files of the group site, for everything outside `base`. */
  root?: string;
  port?: number;
  onRequest?: (status: number, path: string) => void;
}

export async function serve(options: ServeOptions): Promise<{ server: Server; port: number }> {
  const build = resolve(options.build);
  const root = options.root ? resolve(options.root) : undefined;

  // The name must match exactly: the server has a case-sensitive file system.
  const find = (path: string, kind: 'file' | 'folder') => {
    let folder = root;
    let rest = path;
    if (`${path}/`.startsWith(options.base)) {
      folder = build;
      rest = path.slice(options.base.length - 1);
    }
    if (!folder) return undefined;
    const full = join(folder, rest);
    if (full !== folder && !full.startsWith(`${folder}/`)) return undefined;
    if (!existsSync(full)) return undefined;
    const clean = full.replace(/\/$/, '');
    if (
      realpathSync.native(clean) !== join(realpathSync.native(folder), clean.slice(folder.length))
    )
      return undefined;
    const stat = statSync(full);
    return (kind === 'file' ? stat.isFile() : stat.isDirectory()) ? full : undefined;
  };

  const server = createServer((request, response) => {
    const url = new URL(request.url ?? '/', 'http://localhost');
    const path = decodeURIComponent(url.pathname);
    const send = (status: number, file?: string, headers: Record<string, string> = {}) => {
      options.onRequest?.(status, path);
      response.writeHead(status, {
        'Content-Type': file ? (TYPES[extname(file)] ?? 'application/octet-stream') : 'text/html',
        ...headers,
      });
      response.end(file ? readFileSync(file) : `<h1>${status}</h1>`);
    };

    const file = path.endsWith('/')
      ? undefined
      : (find(path, 'file') ?? find(`${path}.html`, 'file'));
    if (file) return send(200, file);
    if (find(path, 'folder')) {
      if (!path.endsWith('/')) return send(301, undefined, { Location: `${url.pathname}/` });
      const index = find(`${path}index.html`, 'file');
      return index ? send(200, index) : send(403);
    }
    // The page of the group site; without it, the one of this site.
    send(404, find('/404.html', 'file') ?? find(`${options.base}404.html`, 'file'));
  });

  await new Promise<void>((done, fail) => {
    server.once('error', fail);
    server.listen(options.port ?? 0, '127.0.0.1', done);
  });
  const address = server.address();
  if (!address || typeof address === 'string') throw new Error('The server has no port.');
  return { server, port: address.port };
}

if (import.meta.main) {
  const args = process.argv.slice(2);
  const at = args.indexOf('--root');
  const root = at >= 0 ? args.splice(at, 2)[1] : undefined;
  const base = process.env.DOCS_BASE ?? '/plato/docs/';
  const build = join(import.meta.dirname, '../dist/client');
  if (!existsSync(join(build, 'index.html'))) {
    console.error('There is no built site. Run `bun run build` first.');
    process.exit(1);
  }
  const { port } = await serve({
    build,
    base,
    root,
    port: args[0] ? Number(args[0]) : 0,
  });
  console.log(`http://127.0.0.1:${port}${base}\nStop it with Ctrl-C.`);
}
