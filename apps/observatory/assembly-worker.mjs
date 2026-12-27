import {readAssemblyRequest, sourceInputs} from './assembly-gallery.mjs';
import {loadRuntime, transientPlan, recordTransient} from './assembly-runtime.mjs';

self.onmessage = async ({data}) => {
  try {
    const {entry, source} = readAssemblyRequest({id:data.id, source:data.source, analysis:'transient'});
    const plan = transientPlan(source);
    const rt = await loadRuntime(entry, source);
    try {
      const {companion, ...snapshot} = recordTransient(rt, plan, entry, source, data.title, progress => postMessage({progress}));
      const controls = sourceInputs(source, JSON.parse(rt.inputs()));
      // Trials and refinements compare the same group as the original.
      if (data.probe != null) {
        const match = [snapshot, companion].find(s => s?.traces.series.some(p => p.label === data.probe));
        if (!match) throw new Error('The selected probe is missing from this solve.');
        postMessage({snapshot:match, controls});
      } else postMessage({snapshot, companion, controls});
    } finally { rt.free(); }
  } catch (error) {
    // wasm-bindgen throws a JSON string for a structured kernel refusal.
    let message = error.message || String(error);
    try { message = JSON.parse(message).message || message; } catch { /* plain diagnostic */ }
    postMessage({error:message});
  }
};
