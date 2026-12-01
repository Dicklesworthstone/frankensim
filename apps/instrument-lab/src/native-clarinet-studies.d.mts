export const CLARINET_STUDY_DIRECTORY: string;
export function clarinetStudyStarters(index: string, readFile: (path: string) => Promise<string>): {
  name: string;
  label: string;
  renderer: "wind";
  source: () => Promise<string>;
  decimate: false;
  intro: string;
  help: string;
}[];
