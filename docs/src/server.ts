import { createStartHandler, defaultRenderHandler } from '@tanstack/react-start/server';

// The default handler streams. React then sends long pages in pieces that only a
// script can put in place. This one writes complete HTML, also for readers without
// JavaScript.
export default { fetch: createStartHandler(defaultRenderHandler) };
