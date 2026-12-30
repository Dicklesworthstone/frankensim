import { answering } from "./askWorker.ts";
import { unpackPage } from "./dudukPage.ts";

answering(unpackPage, (page) => [page]);
