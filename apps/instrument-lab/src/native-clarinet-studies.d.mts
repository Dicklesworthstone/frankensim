export const CLARINET_STUDY_DIRECTORY: string;
interface ClarinetStudy {
  name: string;
  label: string;
  renderer: "wind";
  source: () => Promise<string>;
  decimate: false;
  intro: string;
  help: string;
}
type ReadCard = (path: string) => Promise<string>;
export function clarinetStudyStarters(index: string, readFile: ReadCard): ClarinetStudy[];
export function clarinetTransitionStarters(readFile: ReadCard): (ClarinetStudy & {canonicalPath: string; group: string})[];
