export function brassStudyStarters(family: string, table: string, readHead: (path: string) => Promise<string>): {
  name: string;
  canonicalPath: string;
  group: string;
  label: string;
  renderer: "lip";
  source: () => Promise<string>;
  decimate: false;
  intro: string;
  help: string;
}[];
