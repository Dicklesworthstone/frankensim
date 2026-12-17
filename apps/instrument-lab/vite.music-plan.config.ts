import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import { projectBeadUpdates, type BeadRecord } from './music-plan/bead-updates.ts';

const root = fileURLToPath(new URL('./music-plan/', import.meta.url));
const plan = readFileSync(new URL('../../COMPREHENSIVE_PLAN_FOR_INDISTINGUISHABLE_INSTRUMENTS.md', import.meta.url), 'utf8');
const digest = createHash('sha256').update(plan).digest('hex');
const workIds=plan.split('## Appendix E')[1]!.split('\n').filter(line=>/^\| .+ \| [SML] \| /.test(line)).map(line=>line.split('|')[1]!.trim());
const records=readFileSync(new URL('../../.beads/issues.jsonl',import.meta.url),'utf8').split('\n').filter(Boolean).map(line=>JSON.parse(line) as BeadRecord);
const updates=projectBeadUpdates(records,workIds),updatesJson=JSON.stringify(updates);
const updatesHash=createHash('sha256').update(updatesJson).digest('hex');
const updatesFile=`assets/bead-updates-${updatesHash.slice(0,12)}.json`;
const updatesMarkdown='# Instrument work refinements\n\nTask-state snapshot; this is not instrument qualification.\nLatest task update: '+updates.updatedAt+'\n\n'+updates.work.map(item=>`## ${item.id}: ${item.title}\n\nBead: ${item.beadId}\nTask state: ${item.status}\nUpdated: ${item.updatedAt}\nBlocking prerequisites: ${item.deps.join(', ')||'None recorded'}\n\n${item.sections.map(section=>`### ${section.title}\n\n${section.text}`).join('\n\n')}`).join('\n\n');
const cards = ['share', 'twitter'].map(name => {
  const bytes = readFileSync(new URL(`./music-plan/${name}.png`, import.meta.url));
  const hash = createHash('sha256').update(bytes).digest('hex').slice(0, 12);
  return { name, bytes, fileName: `assets/${name}-${hash}.png` };
});

export default defineConfig({
  root,
  base: '/music-plan/',
  publicDir: false,
  // One captured source supplies the browser, download and fingerprint together.
  define: { __PLAN_HASH__: JSON.stringify(digest), __PLAN_TEXT__: JSON.stringify(plan), __BEAD_UPDATES_URL__: JSON.stringify('/music-plan/'+updatesFile), __BEAD_UPDATES_HASH__: JSON.stringify(updatesHash) },
  plugins: [{
    name: 'music-plan-source',
    transformIndexHtml: {
      order: 'pre',
      handler(html) {
        return html.replace('%OG_IMAGE_URL%', `https://frankensim.org/music-plan/${cards[0]!.fileName}`)
          .replace('%TWITTER_IMAGE_URL%', `https://frankensim.org/music-plan/${cards[1]!.fileName}`);
      },
    },
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const path = new URL(req.url ?? '/', 'http://localhost').pathname;
        const card = cards.find(candidate => path === `/music-plan/${candidate.fileName}`);
        if(path==='/music-plan/'+updatesFile||path==='/music-plan/bead-refinements.md'){
          res.setHeader('Content-Type',path.endsWith('.json')?'application/json; charset=utf-8':'text/markdown; charset=utf-8');
          res.end(path.endsWith('.json')?updatesJson:updatesMarkdown);return;
        }
        if (card) {
          res.setHeader('Content-Type', 'image/png');
          res.end(card.bytes);
          return;
        }
        if (path !== '/music-plan/technical-plan.md') return next();
        res.setHeader('Content-Type', 'text/markdown; charset=utf-8');
        res.setHeader('Cache-Control', 'no-cache');
        res.end(plan);
      });
    },
    generateBundle() {
      this.emitFile({ type: 'asset', fileName: 'technical-plan.md', source: plan });
      this.emitFile({type:'asset',fileName:updatesFile,source:updatesJson});
      this.emitFile({type:'asset',fileName:'bead-refinements.md',source:updatesMarkdown});
      for (const card of cards) this.emitFile({ type: 'asset', fileName: card.fileName, source: card.bytes });
    },
    writeBundle(options) {
      // Cloudflare reads _headers at the assets root, above the /music-plan directory.
      writeFileSync(resolve(options.dir!, '..', '_headers'), '/music-plan/\n  Cache-Control: no-cache\n/music-plan/technical-plan.md\n  Cache-Control: no-cache\n/music-plan/bead-refinements.md\n  Cache-Control: no-cache\n/music-plan/assets/*\n  Cache-Control: public, max-age=31536000, immutable\n');
    },
  }],
  build: {
    outDir: '../dist/music-plan-site/music-plan',
    emptyOutDir: false,
    target: 'es2022',
  },
  server: { port: 5273, strictPort: true, fs: { allow: ['../..'] } },
});
