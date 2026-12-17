// Transport only. Source parsing, material laws and synthesis belong to the selected native performer.
import {NATIVE_WAVE_LIMIT, PRESSURE_RECEIPT_HEADER, VOICE_RIG_HEADER, inspectNativeWave, verifyPressureReceipt, voiceRigSummary} from './native-wave.mjs';
import {TRACE_LIMIT, TRACE_HEADER_LIMIT, TRACE_RESULT, voiceTracePlan, readVoiceTrace} from './native-voice-trace.mjs';
import {LIP_RESULT, LIP_PROVENANCE_LIMIT, readLipWindows} from './native-lip-windows.mjs';
import {FLUE_LIMIT, FLUE_RESULT, REED_RESULT, BRIDGE_RESULT, bridgeTracePlan, readBridgeTrace,
  flueTracePlan, readFlueTrace, reedTracePlan, readReedTrace} from './native-flue-trace.mjs';
import {MAX_HISTORY_BYTES, FINITE_GAS_STRING_RESULT_FORMAT,
  serializeNativeExperiment, validateInput} from './native-experiment.mjs';

const STATUS_URL = "/api/native-wind/status";
const RENDER_URL = "/api/native-wind/render";

function positiveInteger(value) {
  return Number.isSafeInteger(value) && value > 0;
}

export async function nativeWindStatus(signal, request = globalThis.fetch) {
  const response = await request(STATUS_URL, {
    signal, cache: "no-store", credentials: "same-origin",
    headers: { Accept: "application/json" },
  });
  if (!response.ok || !response.headers.get("content-type")?.includes("application/json")) {
    throw new Error("The native renderer is unavailable on this host.");
  }
  const status = await response.json();
  if (typeof status?.available !== "boolean" || typeof status?.busy !== "boolean"
    || !positiveInteger(status.maximumSourceBytes) || !positiveInteger(status.maximumOutputBytes)
    || !positiveInteger(status.timeoutMs)
    || (status.available && (typeof status.token !== "string" || status.token.length === 0))) {
    throw new Error("The native renderer returned an invalid status.");
  }
  return status;
}

async function refusal(response) {
  if (response.headers.get("content-type")?.includes("application/json")) {
    try {
      const body = await response.json();
      if (typeof body?.error === "string" && body.error.length > 0) return body.error;
    } catch { /* Keep the HTTP refusal when a proxy returns an unreadable response. */ }
  }
  return `The native renderer refused this request (HTTP ${response.status}).`;
}

async function boundedResponse(response, maximumBytes, label, type) {
  const declared = response.headers.get("content-length");
  if (declared !== null && (!/^\d+$/.test(declared) || Number(declared) > maximumBytes)) {
    await response.body?.cancel();
    throw new Error(`The native ${label} exceeds the renderer's output limit.`);
  }
  if (!response.body) throw new Error(`The native renderer returned no ${label}.`);
  const reader = response.body.getReader();
  const chunks = [];
  let bytes = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      bytes += value.byteLength;
      if (bytes > maximumBytes) {
        await reader.cancel();
        throw new Error(`The native ${label} exceeds the renderer's output limit.`);
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }
  return new Blob(chunks, {type});
}

async function boundedWave(response, maximumBytes, renderer, decimate) {
  const wave = await boundedResponse(response, maximumBytes, 'WAV', 'audio/wav');
  const info = inspectNativeWave(new Uint8Array(await wave.arrayBuffer()), maximumBytes, renderer, decimate);
  return {wave, info};
}

function resultBytes(value, limit, label) {
  if (typeof value !== 'string' || !value.length || value.length > 4 * Math.ceil(limit / 3)
      || value.length % 4 !== 0 || !/^[A-Za-z0-9+/]*={0,2}$/.test(value))
    throw new Error(`Native ${label} is invalid or exceeds its output limit.`);
  let binary;
  try { binary = atob(value); }
  catch { throw new Error(`Native ${label} is not valid base64.`); }
  if (binary.length > limit || btoa(binary) !== value)
    throw new Error(`Native ${label} is invalid or exceeds its output limit.`);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

async function bundledResult(response, status, renderer, plan) {
  const extra = renderer === 'lip' ? LIP_PROVENANCE_LIMIT
    : plan ? (renderer === 'voice' ? TRACE_LIMIT : FLUE_LIMIT) : status.maximumHistoryBytes;
  const limit = 4 * Math.ceil((status.maximumOutputBytes + extra) / 3) + 65536;
  const encoded = await boundedResponse(response, limit, 'result', 'application/json');
  let result;
  try { result = JSON.parse(new TextDecoder('utf-8', {fatal:true}).decode(await encoded.arrayBuffer())); }
  catch { throw new Error('The native result is not valid UTF-8 JSON.'); }
  if (renderer === 'lip') {
    if (result?.format !== LIP_RESULT) throw new Error('Expected a native brass result with lip measurements.');
    const wave = resultBytes(result.wave, status.maximumOutputBytes, 'WAV');
    const receipt = await verifyPressureReceipt(result.receipt, wave, 'lip');
    const lipWindows = readLipWindows(resultBytes(result.provenance, LIP_PROVENANCE_LIMIT, 'lip provenance'), receipt);
    return {wave:new Blob([wave], {type:'audio/wav'}), receipt, lipWindows};
  }
  if (plan) {
    if (renderer === 'strings') {
      if (result?.format !== BRIDGE_RESULT) throw new Error('Expected a native string force trace.');
      const wave = resultBytes(result.wave, status.maximumOutputBytes, 'WAV');
      const receipt = await verifyPressureReceipt(result.receipt, wave, renderer);
      if (receipt.sampleRateHz !== plan.outputRate || receipt.samples !== plan.samples)
        throw new Error('Force trace clock or duration disagrees with the WAV.');
      const bridgeTrace = readBridgeTrace(resultBytes(result.trace, FLUE_LIMIT, 'connection forces'), plan);
      return {wave:new Blob([wave], {type:'audio/wav'}), receipt, bridgeTrace};
    }
    if (renderer === 'wind') {
      const reed = plan.kind === 'reed';
      if (result?.format !== (reed ? REED_RESULT : FLUE_RESULT)) throw new Error(`Expected a native ${plan.kind} trace result.`);
      const wave = resultBytes(result.wave, status.maximumOutputBytes, 'WAV');
      const receipt = await verifyPressureReceipt(result.receipt, wave, 'wind');
      if (receipt.samples !== plan.samples) throw new Error('Wind trace duration does not match the WAV.');
      const bytes = resultBytes(result.trace, FLUE_LIMIT, plan.kind + ' trace');
      const trace = reed ? {reedTrace:readReedTrace(bytes, plan)} : {flueTrace:readFlueTrace(bytes, plan)};
      return {wave:new Blob([wave], {type:'audio/wav'}), receipt, ...trace};
    }
    if (result?.format !== TRACE_RESULT) throw new Error('Expected a native voice result with a fold trace.');
    const wave = resultBytes(result.wave, status.maximumOutputBytes, 'WAV');
    const receipt = await verifyPressureReceipt(result.receipt, wave, 'voice');
    if (receipt.samples * (plan.rate / receipt.sampleRateHz) !== plan.rows)
      throw new Error('The fold trace duration does not match the WAV.');
    const voiceTrace = readVoiceTrace(resultBytes(result.header, TRACE_HEADER_LIMIT, 'trace header'),
      resultBytes(result.trace, TRACE_LIMIT, 'fold trace'), plan);
    return {wave:new Blob([wave], {type:'audio/wav'}), receipt, voiceTrace};
  }
  if (!result || result.format !== FINITE_GAS_STRING_RESULT_FORMAT
      || Object.keys(result).some(key => !['format', 'wave', 'history', 'receipt'].includes(key)))
    throw new Error('The native finite-gas string result has an unsupported format.');
  const wave = resultBytes(result.wave, status.maximumOutputBytes, 'WAV');
  const history = resultBytes(result.history, status.maximumHistoryBytes, 'history');
  try { new TextDecoder('utf-8', {fatal:true}).decode(history); }
  catch { throw new Error('The native history is not valid UTF-8 CSV.'); }
  const receipt = await verifyPressureReceipt(result.receipt, wave, 'finite-gas-string');
  return {wave:new Blob([wave], {type:'audio/wav'}), receipt,
    history:new Blob([history], {type:'text/csv;charset=utf-8'})};
}

export async function renderNativeWind(source, status, signal, request = globalThis.fetch) {
  return (await sendNativeWind(source, [], status, {}, signal, request)).wave;
}

/** Exact attached source files; the native loader remains the material authority. */
export async function renderNativeWindBundle(source, attachments, status, options = {}, signal, request = globalThis.fetch) {
  return (await sendNativeWind(source, attachments, status, options, signal, request)).wave;
}

/** Original WAV plus verified native pressure calibration, when the executable emits it. */
export async function renderNativePerformance(source, attachments, status, options = {}, signal, request = globalThis.fetch) {
  return sendNativeWind(source, attachments, status, options, signal, request);
}

async function sendNativeWind(source, attachments, status, options, signal, request) {
  const renderer = options.renderer === undefined ? 'wind' : options.renderer;
  if (!['wind', 'strings', 'resolved', 'finite-gas-string', 'lip', 'voice', 'voice-rig', 'plate'].includes(renderer)) throw new Error("Choose a supported native physical performer.");
  if (renderer === 'voice-rig' && status.renderers?.[renderer] !== true)
    throw new Error('Configure FSIM_VOICE_RIG on the local server to run the research voice rig.');
  if (['lip', 'voice', 'plate'].includes(renderer) && status.renderers?.[renderer] !== true) {
    throw new Error(`The ${renderer} renderer is unavailable. Update music_render and the local server.`);
  }
  if (renderer === 'strings' && status.renderers?.strings !== true) {
    throw new Error("The material-string renderer is unavailable. Configure material_strings on the local server.");
  }
  if (renderer === 'wind' && status.renderers?.wind === false) {
    throw new Error("The wind renderer is unavailable. Configure music_render on the local server.");
  }
  if (renderer === 'resolved' && status.renderers?.resolved !== true) {
    throw new Error("The resolved-flow renderer is unavailable. Update music_render and the local server.");
  }
  if (renderer === 'finite-gas-string') {
    if (status.renderers?.['finite-gas-string'] !== true)
      throw new Error('The finite-gas string renderer is unavailable. Configure finite_gas_string on the local server.');
    if (!positiveInteger(status.maximumHistoryBytes) || status.maximumHistoryBytes > MAX_HISTORY_BYTES
        || !positiveInteger(status.maximumOutputBytes) || status.maximumOutputBytes > NATIVE_WAVE_LIMIT)
      throw new Error('The finite-gas string renderer returned invalid history or WAV output limits.');
  }
  if (options.stringProfiles !== undefined && (renderer !== 'strings' || !options.stringProfiles
      || typeof options.stringProfiles !== 'object' || Array.isArray(options.stringProfiles))) {
    throw new Error("Choose explicit attached profiles for the material-string renderer.");
  }
  if (options.coatingStrainGuard !== undefined) {
    if (renderer !== 'strings') throw new Error('Coating strain checks require the material-string performer.');
    if (status.supportsCoatingStrainGuard !== true)
      throw new Error('This local renderer cannot retain coating strain checks. Update the local server.');
  }
  if (options.materialManifests !== undefined && status.supportsMaterialManifests !== true)
    throw new Error('This local renderer cannot compile material manifests. Configure the xtask material compiler on the local server.');
  if (options.decimate !== undefined && typeof options.decimate !== 'boolean') {
    throw new Error("Choose whether to use native decimation explicitly.");
  }
  if (options.decimate && ['lip', 'voice', 'voice-rig', 'plate'].includes(renderer))
    throw new Error('Lip, voice and plate performances keep their declared native output clock; external decimation is unavailable.');
  if (options.gasSources !== undefined) {
    if (!options.gasSources || typeof options.gasSources !== "object"
        || !Array.isArray(options.gasSources.components) || !options.gasSources.components.length) {
      throw new Error("Gas sources need explicit species, NASA-9 and transport-pack associations.");
    }
    if (status.supportsGasSources !== true) {
      throw new Error("This local renderer does not support attached gas sources. Update the local server.");
    }
  }
  if (!status.available) throw new Error("The native renderer is unavailable on this host.");
  if (typeof status.token !== "string" || status.token.length === 0) {
    throw new Error("Check the native renderer connection before rendering.");
  }
  if (typeof source !== "string" || source.trim().length === 0) {
    throw new Error("Enter a performance description before rendering.");
  }
  const bytes = new TextEncoder().encode(source);
  if (bytes.byteLength > status.maximumSourceBytes) {
    throw new Error("The performance description exceeds the renderer's source limit.");
  }
  let body = bytes, contentType = "text/plain;charset=utf-8";
  if (attachments.length || options.decimate || options.gasSources !== undefined || renderer !== 'wind'
      || options.stringProfiles !== undefined || options.coatingStrainGuard !== undefined || options.finiteGasString !== undefined || options.materialManifests !== undefined) {
    if (![status.maximumAttachments, status.maximumAttachmentFileBytes,
      status.maximumAttachmentBytes, status.maximumRequestBytes].every(positiveInteger)) {
      throw new Error("This local renderer does not support attached source files. Update the local server.");
    }
    const compiledCount = Array.isArray(options.materialManifests) ? options.materialManifests.length : 0;
    if (attachments.length + compiledCount > status.maximumAttachments) throw new Error("Too many source attachments and compiled packs.");
    let total = 0;
    for (const file of attachments) {
      if (typeof file.path !== "string" || !(file.bytes instanceof Uint8Array) || !file.bytes.byteLength
        || file.bytes.byteLength > status.maximumAttachmentFileBytes) {
        throw new Error("Each attachment needs its source path and nonempty bytes within the per-file limit.");
      }
      total += file.bytes.byteLength;
      if (total > status.maximumAttachmentBytes) throw new Error("Source attachments exceed the combined byte limit.");
    }
    body = serializeNativeExperiment(source, attachments, options);
    contentType = "application/json;charset=utf-8";
    if (new TextEncoder().encode(body).byteLength > status.maximumRequestBytes) {
      throw new Error("The complete experiment exceeds the renderer's request limit.");
    }
    if (['finite-gas-string', 'lip', 'voice', 'voice-rig', 'plate'].includes(renderer)
        || options.finiteGasString !== undefined || options.coatingStrainGuard !== undefined || options.materialManifests !== undefined)
      validateInput(new TextEncoder().encode(body), true);
  }
  let plan;
  if (options.bridgeTrace) {
    if (renderer !== 'strings' || !status.supportsBridgeTrace)
      throw new Error('Recording requires material strings and a local server with bridge force support.');
    if (options.stringProfiles?.contactThermalPath)
      throw new Error('Run force capture separately from a contact heat profile.');
    if (!positiveInteger(status.maximumOutputBytes) || status.maximumOutputBytes > NATIVE_WAVE_LIMIT)
      throw new Error('Invalid string WAV output limit.');
    plan = bridgeTracePlan(source, options.decimate);
  }
  if (options.flueTrace || options.reedTrace) {
    if (options.flueTrace && options.reedTrace) throw new Error('Choose either flue or reed capture.');
    const kind = options.reedTrace ? 'reed' : 'flue';
    if (renderer !== 'wind' || (options.reedTrace ? status.supportsReedTrace : status.supportsFlueTrace) !== true)
      throw new Error(`Recording requires the wind renderer and a local server with ${kind} trace support.`);
    if (!positiveInteger(status.maximumOutputBytes) || status.maximumOutputBytes > NATIVE_WAVE_LIMIT)
      throw new Error('Invalid wind WAV output limit.');
    plan = options.reedTrace ? reedTracePlan(source, options.decimate) : flueTracePlan(source, options.decimate);
  }
  if (options.glottalTrace) {
    if (renderer !== 'voice' || status.supportsGlottalTrace !== true)
      throw new Error('Recording a fold trace requires the sung voice renderer and a local server with trace support.');
    if (!positiveInteger(status.maximumOutputBytes) || status.maximumOutputBytes > NATIVE_WAVE_LIMIT)
      throw new Error('Invalid voice WAV output limit.');
    plan = voiceTracePlan(source);
  }
  if (renderer === 'lip' && (!positiveInteger(status.maximumOutputBytes) || status.maximumOutputBytes > NATIVE_WAVE_LIMIT))
    throw new Error('Invalid brass WAV output limit.');
  const response = await request(RENDER_URL, {
    method: "POST", signal, cache: "no-store", credentials: "same-origin",
    headers: { "Content-Type": contentType, Accept: "audio/wav, application/json",
      "X-Native-Wind-Token": status.token, ...(options.glottalTrace ? {"X-Native-Glottal-Trace": "1"} : {}),
      ...(options.flueTrace ? {"X-Native-Flue-Trace": "1"} : {}),
      ...(options.reedTrace ? {"X-Native-Reed-Trace": "1"} : {}),
      ...(options.bridgeTrace ? {"X-Native-Bridge-Force": "1"} : {}),
      ...(renderer === 'lip' ? {"X-Native-Lip-Windows": "1"} : {}) },
    body,
  });
  if (!response.ok) throw new Error(await refusal(response));
  const responseType = response.headers.get('content-type')?.split(';')[0]?.trim();
  if (plan || renderer === 'finite-gas-string' || (renderer === 'lip' && responseType === 'application/json')) {
    if (responseType !== 'application/json') {
      await response.body?.cancel();
      if (plan) throw new Error(`The native renderer did not return the requested ${renderer === 'voice' ? 'fold' : plan.kind} trace.`);
      throw new Error('The native finite-gas string renderer returned an unexpected response.');
    }
    return bundledResult(response, status, renderer, plan);
  }
  if (responseType !== "audio/wav") {
    await response.body?.cancel();
    throw new Error("The native renderer returned an unexpected response instead of audio.");
  }
  const {wave, info} = await boundedWave(response, status.maximumOutputBytes, renderer, options.decimate);
  const header = response.headers.get(PRESSURE_RECEIPT_HEADER);
  if (renderer === 'voice-rig') {
    if (header !== null) throw new Error('Unexpected pressure calibration for research voice rig output.');
    return {wave, receipt:null, voiceRig:voiceRigSummary(response.headers.get(VOICE_RIG_HEADER), info)};
  }
  let receipt = null;
  if (header !== null) {
    let value;
    try {
      if (header.length > 2048) throw new Error('oversized receipt');
      value = JSON.parse(header);
    } catch { throw new Error('The native renderer returned invalid pressure calibration.'); }
    receipt = await verifyPressureReceipt(value, new Uint8Array(await wave.arrayBuffer()), renderer);
  }
  return {wave, receipt};
}
