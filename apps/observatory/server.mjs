// Loopback-only companion. No packages, shell, network fetches, or general file API.
import http from 'node:http';
import {readFile, writeFile, mkdtemp, realpath, rm, access, stat} from 'node:fs/promises';
import {constants} from 'node:fs';
import {spawn} from 'node:child_process';
import {randomBytes} from 'node:crypto';
import {tmpdir} from 'node:os';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {MAX_BYTES, parseNative, validateInputs} from './protocol.mjs';
import {SYSTEM_BUILD, SYSTEM_LIMITS, SYSTEM_V1, readSystemScene, readSystemReport} from './system-scene.mjs';
import {readAnalysisReport} from './analysis-data.mjs';
import {ASSEMBLY_LIMITS, galleryCatalog, galleryEntry, readAssemblyRequest} from './assembly-gallery.mjs';
const here = dirname(fileURLToPath(import.meta.url));
export const BUILD = 'cargo build --release -p fs-couple --example heated_section_sound';
const assets = {'/': 'index.html', '/index.html': 'index.html', '/styles.css': 'styles.css',
  '/app.mjs': 'app.mjs', '/visuals.mjs': 'visuals.mjs', '/protocol.mjs': 'protocol.mjs',
  '/mesh-data.mjs': 'mesh-data.mjs', '/import-vtu.mjs': 'import-vtu.mjs', '/import-files.mjs': 'import-files.mjs',
  '/mesh-ui.mjs': 'mesh-ui.mjs', '/mesh-view.mjs': 'mesh-view.mjs', '/mesh.css': 'mesh.css', '/mesh-raster.mjs': 'mesh-raster.mjs',
  '/mesh-section.mjs': 'mesh-section.mjs', '/system-scene.mjs': 'system-scene.mjs',
  '/assembly-gallery.mjs': 'assembly-gallery.mjs',
  '/analysis-data.mjs': 'analysis-data.mjs', '/analysis-ui.mjs': 'analysis-ui.mjs', '/analysis.css': 'analysis.css',
  '/requirement-data.mjs': 'requirement-data.mjs', '/requirement-ui.mjs': 'requirement-ui.mjs'};
const types = {html: 'text/html', css: 'text/css', mjs: 'text/javascript'};
async function ready(engine) { try { await access(engine, constants.X_OK); return (await stat(engine)).isFile(); } catch { return false; } }
async function readableFile(file) { try { await access(file, constants.R_OK); return (await stat(file)).isFile(); } catch { return false; } }
async function body(req, limit=4096) {
  let size = 0; const chunks = [];
  for await (const chunk of req) {
    size += chunk.length;
    if (size > limit) throw Object.assign(new Error(`Request exceeds ${limit} bytes.`), {status: 413});
    chunks.push(chunk);
  }
  return JSON.parse(Buffer.concat(chunks).toString('utf8'));
}
export function createObservatory({engine, cli, packs = null, deadline = 60000, repoRoot} = {}) {
  const root = resolve(repoRoot || join(here, '../..'));
  engine = resolve(engine || join(root, 'target/release/examples/heated_section_sound' + (process.platform === 'win32' ? '.exe' : '')));
  cli = resolve(cli || join(root, 'target/release/frankensim' + (process.platform === 'win32' ? '.exe' : '')));
  const token = randomBytes(32).toString('hex'); let active = false; let cancelActive = () => {};
  const execute = (executable,args,dir,res,stdoutLimit,budgetMs=Math.min(deadline,60000)) => new Promise((accept,reject)=>{
    if (budgetMs <= 0) return reject(new Error('Experiment exceeded its 60-second execution budget.'));
    const child=spawn(executable,args,{cwd:dir,shell:false,windowsHide:true,stdio:['ignore','pipe','pipe']});
    const stdout=[],stderr=[];let outSize=0,errSize=0,reason=null,killTimer,settled=false;
    const finish=err=>{
      if(settled)return;
      settled=true;
      clearTimeout(timer);clearTimeout(killTimer);res.off('close',disconnected);cancelActive=()=>{};
      if(err)return reject(err);
      accept({stdout:Buffer.concat(stdout).toString('utf8'),stderr:Buffer.concat(stderr).toString('utf8')});
    };
    const stop=message=>{
      if(reason||settled)return;
      reason=new Error(message);child.kill('SIGTERM');
      killTimer=setTimeout(()=>child.kill('SIGKILL'),1000);killTimer.unref();
    };
    cancelActive=()=>stop('Experiment cancelled.');
    const disconnected=()=>{if(!res.writableEnded)stop('Browser disconnected; experiment cancelled.');};
    res.once('close',disconnected);
    const timer=setTimeout(()=>stop('Experiment exceeded its 60-second execution budget.'),budgetMs);
    child.stdout.on('data',chunk=>{outSize+=chunk.length;if(outSize>stdoutLimit)stop('Native output exceeds its byte budget. Reduce the recorded sample count.');else stdout.push(chunk);});
    child.stderr.on('data',chunk=>{errSize+=chunk.length;if(errSize>256*1024)stop('Native diagnostics exceeded 256 KiB.');else stderr.push(chunk);});
    child.once('error',error=>{reason=reason||error;finish(reason);});
    child.once('close',code=>{
      if(reason)finish(reason);
      else if(code!==0){
        const out=Buffer.concat(stdout).toString('utf8'),err=Buffer.concat(stderr).toString('utf8');
        finish(new Error(`Native solver refused the experiment. ${(err||out).slice(-3000)}`));
      } else finish(null);
    });
    // A request can disconnect while its generated input file is being written.
    if(res.destroyed)stop('Browser disconnected; experiment cancelled.');
  });
  const server = http.createServer(async (req, res) => {
    const port = server.address().port;
    const hosts = [`127.0.0.1:${port}`, `localhost:${port}`];
    const send = (status, value) => { if (!res.destroyed && !res.writableEnded) {
      res.writeHead(status, {'Content-Type': 'application/json; charset=utf-8'}); res.end(JSON.stringify(value));
    }};
    res.setHeader('Cache-Control', 'no-store'); res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'no-referrer');
    res.setHeader('Content-Security-Policy', "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; connect-src 'self'; media-src 'self' blob:; base-uri 'none'; frame-ancestors 'none'; form-action 'none'");
    if (!hosts.includes(req.headers.host)) return send(403, {error: 'Only loopback hosts are accepted.'});
    if (req.headers.origin && req.headers.origin !== `http://${req.headers.host}`) return send(403, {error: 'Cross-origin requests are refused.'});
    if (req.headers['sec-fetch-site'] && !['same-origin', 'none'].includes(req.headers['sec-fetch-site'])) return send(403, {error: 'Cross-site requests are refused.'});
    const path = req.url;
    try {
      if (req.method === 'GET' && path === '/api/status') return send(200, {ready: await ready(engine),
        system_ready: await ready(cli), system_build:SYSTEM_BUILD,
        busy: active, material: packs ? 'packs' : 'synthetic', token, build: BUILD});
      if (req.method === 'GET' && path === '/api/assemblies') return send(200, {
        ready: await ready(cli), build: SYSTEM_BUILD, assemblies: galleryCatalog()});
      if (req.method === 'GET' && path.startsWith('/api/assemblies/')) {
        const entry = galleryEntry(path.slice('/api/assemblies/'.length));
        if (!entry) return send(404, {error: 'Unknown gallery assembly.'});
        const filePath = resolve(root, entry.file);
        if (!await readableFile(filePath)) return send(503, {error: `Tracked gallery file unavailable: ${entry.file}`});
        const source = await readFile(filePath, 'utf8');
        return send(200, {id: entry.id, title: entry.title, file: entry.file, analyses: [...entry.analyses],
          defaultAnalysis: entry.defaultAnalysis, summary: entry.summary,
          packCount: entry.materials.length + entry.interfaces.length, source});
      }
      if (req.method === 'GET' && Object.hasOwn(assets, path)) {
        const file = assets[path]; const bytes = await readFile(join(here, file));
        res.writeHead(200, {'Content-Type': `${types[file.split('.').at(-1)]}; charset=utf-8`}); return res.end(bytes);
      }
      if (!['/api/run','/api/system/run','/api/assembly/run'].includes(path) || req.method !== 'POST') return send(404, {error: 'Not found.'});
      if (req.headers['x-observatory-token'] !== token) return send(403, {error: 'Missing local session token. Reload the page.'});
      if (req.headers['content-type']?.split(';')[0] !== 'application/json') return send(415, {error: 'Use application/json.'});
      if (active) return send(409, {error: 'Another experiment is still running. Cancel it or wait for completion.'});
      const system=path==='/api/system/run', assembly=path==='/api/assembly/run';
      // A JSON string can take six bytes to encode one control character.
      const bodyLimit=system?SYSTEM_LIMITS.bytes*6+64:assembly?ASSEMBLY_LIMITS.bytes*6+1024:4096;
      const raw=await body(req,bodyLimit);
      if(system&&(!raw||typeof raw!=='object'||Array.isArray(raw)||Object.keys(raw).some(k=>k!=='scene')))
        throw new Error('Expected one system scene; executable paths and process options are not accepted.');
      const input=system?readSystemScene(raw.scene).scene:assembly?readAssemblyRequest(raw):validateInputs(raw);
      if (!system && !assembly && packs && input.resistivity !== 1) throw new Error('Pack materials cannot be rescaled. Set resistivity scale to 1.');
      if (!await ready((system||assembly)?cli:engine)) return send(503, {error: `Native engine is unavailable. Run: ${(system||assembly)?SYSTEM_BUILD:BUILD}`});
      let assemblySource = null, materialPaths = null, interfacePaths = null;
      if (assembly) {
        const {entry, source} = input;
        materialPaths = entry.materials.map(rel => resolve(root, rel));
        interfacePaths = entry.interfaces.map(rel => resolve(root, rel));
        for (const packPath of [...materialPaths, ...interfacePaths]) {
          if (!await readableFile(packPath)) return send(503, {error: `Tracked material pack unavailable for ${entry.id}.`});
        }
        if (source !== null) {
          assemblySource = source;
        } else {
          const trackedPath = resolve(root, entry.file);
          if (!await readableFile(trackedPath)) return send(503, {error: `Tracked gallery file unavailable: ${entry.file}`});
          assemblySource = await readFile(trackedPath, 'utf8');
        }
      }
      if (active) return send(409, {error: 'Another experiment started while this request was being admitted.'});
      active = true;
      let dir, completed;
      try {
        dir = await mkdtemp(join(tmpdir(), 'frankensim-observatory-'));
        dir = await realpath(dir);
        if (res.destroyed) return;
        if (assembly) {
          const {entry, analysis, source} = input;
          const fsimPath = join(dir, entry.id + '.fsim');
          const ledgerPath = join(dir, 'ledger.db');
          await writeFile(fsimPath, assemblySource, {flag: 'wx'});
          const budgetEnd = Date.now() + Math.min(deadline, 60000);
          const remaining = () => Math.max(0, budgetEnd - Date.now());
          const runArgs = ['--json', 'run', fsimPath, ledgerPath];
          for (const pack of materialPaths) runArgs.push('--materials', pack);
          for (const pack of interfacePaths) runArgs.push('--interfaces', pack);
          runArgs.push('--analysis', analysis);
          const runOut = await execute(cli, runArgs, dir, res, 256 * 1024, remaining());
          if (res.destroyed) return;
          let runMeta;
          try { runMeta = JSON.parse(runOut.stdout); }
          catch { throw new Error('Native assembly runner returned invalid JSON.'); }
          if (!runMeta || runMeta.schema !== 'frankensim.cli.result.v1' || runMeta.command !== 'run'
            || runMeta.status !== 'completed' || typeof runMeta.run !== 'string'
            || !runMeta.run.trim() || runMeta.run.length > 200 || /[\s/\\]/.test(runMeta.run)) {
            throw new Error('Native assembly runner did not return a completed run identifier.');
          }
          const explainOut = await execute(cli, ['--json', 'explain', runMeta.run, ledgerPath], dir, res, MAX_BYTES, remaining());
          if (res.destroyed) return;
          readAnalysisReport(explainOut.stdout, entry.title);
          completed = {report: explainOut.stdout, run: runMeta.run, id: entry.id, analysis, modified: source !== null};
        } else if(system){
          const scene=join(dir,'scene.json');
          // v1 rejects duplicate keys before this point. Retain its exact source
          // bytes because the native scene digest includes whitespace and order.
          // Legacy v0 keeps its canonical serialization and duplicate-key policy.
          await writeFile(scene,input.schema === SYSTEM_V1 ? raw.scene : JSON.stringify(input),{flag:'wx'});
          const result=await execute(cli,['--json','system',scene],dir,res,MAX_BYTES);
          if(res.destroyed)return;
          readSystemReport(result.stdout, input);
          completed={report:result.stdout};
        } else {
          const output = join(dir, 'result');
          const args = packs ? ['--packs', ...packs, String(input.voltage), String(input.duration), '1', output]
            : ['--demo', String(input.resistivity), String(input.voltage), String(input.duration), '1', output];
          if (input.support === 'strain') args.push('--fixed-strain', String(input.strain), String(input.limit));
          const result=await execute(engine,args,dir,res,256*1024),log=result.stdout+'\n'+result.stderr;
          if (res.destroyed) return;
          if ((await stat(output + '.csv')).size > MAX_BYTES) throw new Error('Native trace exceeds 8 MiB.');
          const snapshot = parseNative(await readFile(output + '.csv', 'utf8'), log, input, Boolean(packs));
          completed={snapshot};
        }
      } finally {
        try { if (dir) await rm(dir, {recursive: true, force: true}); } // Only our uniquely created scratch directory.
        finally { active = false; }
      }
      // Completion means the child has exited and its job slot is available.
      // Publish after cleanup so an immediate follow-up cannot see a stale busy
      // flag, and an old request can never clear a newer request's active flag.
      send(200,completed);
    } catch (error) { send(error.status || 400, {error: error.message || 'Experiment failed.'}); }
  });
  server.headersTimeout = 10000; server.requestTimeout = 15000;
  return {server, shutdown: () => {cancelActive(); server.close(); server.closeIdleConnections();}};
}
function cli() {
  const args = process.argv.slice(2); const options = {}; let port = 7070, open = false;
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === '--help') { console.log('node apps/observatory/server.mjs [--port 7070] [--open] [--engine PATH] [--cli PATH] [--core-pack PATH --sleeve-pack PATH]'); return; }
    if (a === '--open') {open = true; continue;}
    if (!['--port', '--engine', '--cli', '--core-pack', '--sleeve-pack'].includes(a) || !args[i + 1]) throw new Error(`Unknown or incomplete option: ${a}`);
    const value = args[++i];
    if (a === '--port') port = Number(value); else options[a.slice(2)] = resolve(value);
  }
  if (!Number.isInteger(port) || port < 1024 || port > 65535) throw new Error('Port must be 1024–65535.');
  if (Boolean(options['core-pack']) !== Boolean(options['sleeve-pack'])) throw new Error('Supply both material packs.');
  const app = createObservatory({engine: options.engine, cli:options.cli,
    packs: options['core-pack'] ? [options['core-pack'], options['sleeve-pack']] : null});
  app.server.on('error', error => { console.error(`Observatory: ${error.message}`); process.exitCode = 1; });
  app.server.listen(port, '127.0.0.1', () => {
    const url = `http://127.0.0.1:${port}`;
    console.log(`\n  FRANKENSIM / OBSERVATORY\n  ${url}\n\n  Local only. Ctrl+C to stop.\n  Native engine build: ${BUILD}\n  System engine build: ${SYSTEM_BUILD}\n`);
    if (open) {
      // URL is generated above, never supplied by a browser request.
      const command = process.platform === 'darwin' ? ['open', [url]] : process.platform === 'win32'
        ? ['rundll32.exe', ['url.dll,FileProtocolHandler', url]] : ['xdg-open', [url]];
      spawn(command[0], command[1], {stdio: 'ignore', shell: false}).on('error', () => console.log(`Open ${url} in a browser.`));
    }
  });
  process.once('SIGINT', app.shutdown); process.once('SIGTERM', app.shutdown);
}
if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try { cli(); } catch (e) {console.error(e.message); process.exitCode = 1;}
}
