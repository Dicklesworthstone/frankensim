import { answering } from "./askWorker.ts";
import { readPage } from "./oboePage.ts";

// Unpacking a page keeps a phone busy for a tenth of a second or two. Here
// the picture does not wait for it.
answering(readPage, ({ values, body }) => [values.buffer, body.buffer]);
