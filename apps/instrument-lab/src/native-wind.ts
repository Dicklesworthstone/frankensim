import "./native-wind.css";
// Canonical native fixtures, bundled verbatim by Vite; no copied physics defaults.
import reedExampleSource from "../../../crates/fs-couple/examples/reed-two-medium-tone-hole.performance?raw";
import flueExampleSource from "../../../crates/fs-couple/examples/flue-nolle.performance?raw";
import fluteD4Source from "../../../data/instruments/descriptions/flute/flute-d4.performance?raw";
import clarinetFingeringIndex from "../../../data/instruments/descriptions/clarinet/performances/index.tsv?raw";
import { CLARINET_STUDY_DIRECTORY, clarinetStudyStarters, clarinetTransitionStarters } from "./native-clarinet-studies.mjs";
import { brassStudyStarters } from "./native-brass-studies.mjs";
import voiceTractSource from "../../../data/instruments/descriptions/voice/tom1999-a-C3-speech-comf-flanagan.performance?raw";
import flueDgSource from "../../../crates/fs-couple/examples/flue-dg-baffled.performance?raw";
import resolvedDgSource from "../../../crates/fs-couple/examples/resolved-dg.performance?raw";
import resolvedThermoviscousSource from "../../../crates/fs-couple/examples/resolved-thermoviscous.performance?raw";
import resolvedThermoviscousBreathSource from "../../../crates/fs-couple/examples/resolved-thermoviscous-breath.performance?raw";
import pressureResolvedDgSource from "../../../crates/fs-couple/examples/resolved-dg-pressure.performance?raw";
import warmRampResolvedDgSource from "../../../crates/fs-couple/examples/resolved-dg-warm-ramp.performance?raw";
import splitApertureResolvedDgSource from "../../../crates/fs-couple/examples/resolved-dg-split-aperture.performance?raw";
import sideApertureResolvedDgSource from "../../../crates/fs-couple/examples/resolved-dg-side-aperture.performance?raw";
import radiatingMouthResolvedDgSource from "../../../crates/fs-couple/examples/resolved-dg-radiating-mouth.performance?raw";
import separateOpeningsResolvedDgSource from "../../../crates/fs-couple/examples/resolved-dg-separate-openings.performance?raw";
import multipleEscapesResolvedDgSource from "../../../crates/fs-couple/examples/resolved-dg-multiple-escapes.performance?raw";
import finiteReservoirResolvedDgSource from "../../../crates/fs-couple/examples/resolved-dg-finite-reservoir.performance?raw";
import actuatedReservoirResolvedDgSource from "../../../crates/fs-couple/examples/resolved-dg-actuated-reservoir.performance?raw";
import coupledEscapesResolvedDgSource from "../../../crates/fs-couple/examples/resolved-dg-coupled-escapes.performance?raw";
import slitEdgeResolvedDgSource from "../../../crates/fs-couple/examples/resolved-dg-slit-edge.performance?raw";
import siSlitEdgeResolvedDgSource from "../../../crates/fs-couple/examples/resolved-dg-si-slit-edge.performance?raw";
import upstreamResolvedDgSource from "../../../crates/fs-couple/examples/resolved-dg-upstream.performance?raw";
import molecularFlueSource from "../../../crates/fs-couple/examples/flue-dg-molecular.performance?raw";
import nolleMolecularFlueSource from "../../../crates/fs-couple/examples/flue-dg-nolle-molecular.performance?raw";
import conicalMolecularFlueSource from "../../../crates/fs-couple/examples/flue-dg-conical-molecular.performance?raw";
import fieldMolecularFlueSource from "../../../crates/fs-couple/examples/flue-dg-field-molecular.performance?raw";
import materialReedSource from "../../../crates/fs-couple/examples/material_modal_valve/paired-walls.performance?raw";
import spatialReedSource from "../../../crates/fs-couple/examples/material_modal_valve/paired-spatial.performance?raw";
import materialReedDgSource from "../../../crates/fs-couple/examples/material_modal_valve/paired-dg-chimney.performance?raw";
import tensorReedDgSource from "../../../crates/fs-couple/examples/material_modal_valve/paired-tensor-dg.performance?raw";
import solidReedDgSource from "../../../crates/fs-couple/examples/material_modal_valve/solid-dg.performance?raw";
import hereditarySolidReedSource from "../../../crates/fs-couple/examples/material_modal_valve/solid-hereditary-dg.performance?raw";
import surfaceSolidReedSource from "../../../crates/fs-couple/examples/material_modal_valve/solid-surface-dg.performance?raw";
import stringExampleSource from "../../../crates/fs-couple/examples/material_strings/pluck-and-bow.material-strings?raw";
import measuredStringSource from "../../../crates/fs-couple/examples/material_strings/measured-cello-g.material-strings?raw";
import cannoneStringSource from "../../../crates/fs-couple/examples/material_strings/cannone-dominant-g3.material-strings?raw";
import nonlinearPreloadStringSource from "../../../crates/fs-couple/examples/material_strings/nonlinear-preload.material-strings?raw";
import stoppedNonlinearStringSource from "../../../crates/fs-couple/examples/material_strings/nonlinear-stopped-preload.material-strings?raw";
import tensorBodyStringSource from "../../../crates/fs-couple/examples/material_strings/tensor-body.material-strings?raw";
import observedStringSource from "../../../crates/fs-couple/examples/material_strings/rayleigh-observed.material-strings?raw";
import regionalCavityStringSource from "../../../crates/fs-couple/examples/material_strings/regional-cavity.material-strings?raw";
import layeredStringSource from "../../../crates/fs-couple/examples/material_strings/relaxing-layered-strings.material-strings?raw";
import shearStringSource from "../../../crates/fs-couple/examples/material_strings/shear-layer-bow.material-strings?raw";
import compliantRibbonSource from "../../../crates/fs-couple/examples/material_strings/compliant-ribbon.material-strings?raw";
import finiteGasStringSource from "../../../crates/fs-couple/examples/finite_gas_string/browser-feedback-flow.string?raw";
import plateMeshSource from "../../../crates/fs-couple/examples/plate-mesh.performance?raw";
import { nativeWindStatus, renderNativePerformance, type NativeWindStatus, type NativeWindAttachment, type NativeWindGasSources, type NativeStringProfiles, type NativeCoatingStrainGuard, type NativeFiniteGasStringSources, type NativeMaterialManifest, type NativeRenderer } from "./native-wind-client.mjs";
import { el } from "./util";
import { createNativeGasControls } from "./native-wind-gases";
import { NATIVE_GAS_LIBRARY, loadNativeGasSource, mergeNativeGasSource, prepareNativeVoiceExperiment } from "./native-gas-library.mjs";
import { createNativeMaterialManifests } from "./native-material-manifests";
import tractMeasurements from "../../../data/instruments/descriptions/players/kaburagi2021-saxophonists-tract-area-functions.tsv?raw";
import { applyMeasuredTract, measuredTracts, supportsMeasuredTract } from "./native-player-tract.mjs";
import { createNativeAtmosphereControls } from "./native-atmosphere";
import { createNativeGestureControls } from "./native-gestures";
import { createVoiceTracePanel } from "./native-voice-trace.ts";
import { createLipWindowPanel } from "./native-lip-windows.ts";
import { createPassivePanel } from "./native-passive.ts";
import { createWindTracePanel } from "./native-flue-trace.ts";
import { nativeGestureTracks, editNativeGestureTrack } from "./native-gesture-records.mjs";
import whistleD5 from "../../../data/instruments/descriptions/tin-whistle/release/d5-resumed.performance?raw";
import { createNativeStringProfiles } from "./native-string-profiles";
import { createNativeFiniteGasStringControls } from "./native-finite-gas-string";
import { createNativeComparisonPanel } from "./native-comparison";
import { MAX_ATTACHMENTS, MAX_REQUEST_BYTES, editableAttachmentText, editedAttachmentBytes, performanceRenderer, prepareNativeTextExperiment, serializeNativeExperiment, validateInput } from "./native-experiment.mjs";
import stringStarterSources from "./native-string-starters.json";
import reedStarterSources from "./native-reed-starters.json";
import bassDescription from "../../../data/instruments/descriptions/double-bass/description.tsv?raw";

// Bundle the original text assets, loading only those used by the chosen
// experiment. The native compiler still owns parsing and material resolution.
const starterSourceFiles = import.meta.glob<string>([
  "../../../crates/fs-couple/examples/material_strings/*.tsv",
  "../../../crates/fs-couple/examples/material_strings/*.body",
  "../../../crates/fs-couple/examples/material_strings/*.stops",
  "../../../crates/fs-couple/examples/material_strings/*.assembly",
  "../../../crates/fs-couple/examples/material_modal_valve/*.tsv",
  "../../../data/matdb/seed-v1/cello-g-strings-whole-lampis-2024/*.tsv",
  "../../../data/matdb/seed-v1/bow-hair-horse-pitteroff-woodhouse-acustica1998/*.tsv",
  "../../../data/matdb/seed-v1/violin-*-shell/*.tsv",
  "../../../data/matdb/seed-v1/violin-*-shell-declared-lowband/*.tsv",
  "../../../data/matdb/seed-v1/bass-strings-thomastik-spirocore-orchestra-catalogue-2019/*.tsv",
  "../../../data/instruments/geometry/double-bass-johannsson-shell/bass-h19-*.{tsv,assembly}",
  "../../../data/instruments/geometry/double-bass-johannsson-shell/bass-shell-lb-eq13-*.material-strings",
  "../../../data/matdb/seed-v1/violin-string-dominant-*-pickering1985-section/*.tsv",
  "../../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026/shell-assembly-h8.tsv",
], {query: "?raw", import: "default"});
// The instrument description pairs each open string with its own bridge
// point. Only the shell mesh and material compilation bindings are shared.
const bassRows = new Map<string, string>();
for (const line of bassDescription.split(/\r?\n/)) {
  const [key, value] = line.split("\t");
  if (key && value && !key.startsWith("#")) bassRows.set(key, value);
}
const {"double-bass": bassMaterials, ...stringMaterials} = stringStarterSources;
const bassNotes = (bassRows.get("instrument.default_notes")?.split(",") ?? []).flatMap(note => {
  const name = bassRows.get(`note.${note}.performance`);
  const options = bassRows.get(`note.${note}.assembly_options`);
  const table = bassRows.get("instrument.shell_table");
  return name && options && table ? [{note, name, options, table}] : [];
});
const materialStarters: Readonly<Record<string, {
  sources: Readonly<Record<string, string>>;
  materialManifests: NativeMaterialManifest[];
  stringProfiles?: NativeStringProfiles;
}>> = {...stringMaterials, ...reedStarterSources,
  ...Object.fromEntries(bassNotes.map(({name, options, table}) => [name, {
    ...bassMaterials, sources: {...bassMaterials.sources,
      [bassMaterials.stringProfiles.shellTablePath]: table,
      [bassMaterials.stringProfiles.shellOptionsPath]: options},
  }])),
};

// Bundle the existing gas source tables lazily. The library declares complete
// source triples; the browser neither copies nor evaluates their coefficients.
const gasSourceFiles = import.meta.glob<string>([
  "../../../data/matdb/seed-v1/*/species.tsv",
  "../../../data/matdb/seed-v1/{nitrogen,oxygen,carbon-dioxide,helium,argon,neon,sulfur-hexafluoride,water-vapor}/manifest.tsv",
  "../../../data/matdb/seed-v1/*-nasa9-mcbride2002/*.tsv",
  "../../../data/matdb/seed-v1/*-transport-{lemmon2004,laesecke2017-huber2016,hurly-mehl2007,kestin1984,quinones2012-assael2012,iapws2008-2011}/*.tsv",
], {query:"?raw", import:"default"});
const readGasSource = async (path: string): Promise<string> => {
  const read = gasSourceFiles[`../../../${path}`];
  if (!read) throw new Error(`Original gas source is unavailable: ${path}`);
  return read();
};

const initialExample = {
  name: "reed-two-medium-tone-hole.performance",
  label: "Reed — two-medium tone hole",
  renderer: "wind",
  source: reedExampleSource,
  decimate: false,
  intro: "Starter: two-medium tone hole — a short boundary diagnostic with a reed and three tube sections in different gas regions. Change the gas mixtures, temperature, geometry or gestures in the description.",
  help: "ambient sets the inlet and chimney gas; a segment’s gas entry overrides its local medium; exterior sets the surrounding gas. The interior and exterior must share a static pressure because this boundary model omits mean flow. This short numerical fixture is not a measured clarinet or oboe.",
};
const clarinetFiles = import.meta.glob<string>("../../../data/instruments/descriptions/clarinet/performances/*.performance", {query: "?raw", import: "default"});
const voiceRigs = import.meta.glob<string>("../../../data/instruments/descriptions/voice/dvtd-*-rig-*.performance", {query: "?raw", import: "default"});
const voiceWords = import.meta.glob<string>("../../../data/instruments/descriptions/voice/dvtd-s1-*-C3-{vcv,word}.performance", {query: "?raw", import: "default"});
const readClarinet = async (path: string): Promise<string> => {
  const read = clarinetFiles[`../../../${path}`];
  if (!read) throw new Error(`Original clarinet performance is unavailable: ${path}`);
  return read();
};
const brassTables = import.meta.glob<string>("../../../data/instruments/descriptions/{trombone,trumpet,horn,tuba}/description.tsv",
  {query: "?raw", import: "default", eager: true});
const brassHeads = import.meta.glob<string>("../../../data/instruments/descriptions/{trombone,trumpet,horn,tuba}/*.head",
  {query: "?raw", import: "default"});
const brassStudies = ["trombone", "trumpet", "horn", "tuba"].flatMap(family =>
  brassStudyStarters(family, brassTables[`../../../data/instruments/descriptions/${family}/description.tsv`]!, async path => {
    const read = brassHeads[`../../../${path}`];
    if (!read) throw new Error(`Original brass head is unavailable: ${path}`);
    return read();
  }));

type NativeStarter = Omit<typeof initialExample, "source"> & {
  source: string | (() => Promise<string>);
  group?: string;
  canonicalPath?: string;
};

// Each condition retains the exact D5 source, including the original ramp durations and tail.
function whistleStudy(condition: "held" | "short" | "resumed", label:string): NativeStarter {
  return {
    name: `d5-${condition}.performance`,
    canonicalPath: "data/instruments/descriptions/tin-whistle/release/d5-resumed.performance",
    group: "Clare D whistle · D5 release study", label, renderer:"wind", decimate:false,
    source: async () => {
      const blow = nativeGestureTracks(whistleD5)?.tracks[0];
      if (blow?.kind !== "pressure-pa" || blow.events.length !== 4) throw new Error("Missing D5 breath sequence.");
      if (condition === "resumed") return whistleD5;
      return editNativeGestureTrack(whistleD5, blow, {initial:blow.initial,
        events:[blow.events[0]!, blow.events[condition === "short" ? 1 : 3]!]});
    },
    intro: label + ". The same whistle, gas, 288 kHz mechanics and 250 ms window are used in all three runs.",
    help: "Select Record flue pressure, flow and work, render the held breath and keep trace A. Render the short breath and inspect inlet pressure from 81 to 120 ms. Compare the short and resumed runs for re-entry. These are modelled commands. The held versus short difference includes the change in drive and cannot establish damping.",
  };
}

const EXAMPLES: NativeStarter[] = [
  initialExample,
  {
    name: "flue-nolle.performance",
    label: "Flute — Nolle/Price jet",
    renderer: "wind",
    source: flueExampleSource,
    decimate: false,
    intro: "Starter: flute jet — a short blowing-pressure phrase through a cylindrical tube, using the native Nolle/Price jet transfer. Change the gas, tube, mouth geometry or pressure gesture in the description.",
    help: "gas owns the internal medium; exterior sets the surrounding gas. jet_transfer selects the short-channel Nolle/Price source. The native description owns the mechanical and output clocks, and the jet and acoustic mouth are solved together. This synthetic example is not a measured flute.",
  },
  {
    name: "flue-dg-baffled.performance",
    label: "Flute — resolved duct and material atmosphere",
    renderer: "wind",
    source: flueDgSource,
    decimate: true,
    intro: "Starter: a flute jet drives a spatial duct with a radiating outlet and mouth. Change the bore and exterior gas compositions independently; the native pressure observer propagates each source through the declared exterior atmosphere.",
    help: "dg_exterior supplies density, sound speed, viscosity, conductivity and heat capacities to the shared Stokes–Kirchhoff propagation law. observer_gas selects that law and its numerical budgets; lossless is an explicit comparison. Native decimation observes the unchanged 96 kHz mechanics at 48 kHz. This short integration fixture uses an interim jet model and is not a measured flute.",
  },
  {
    name: "data/instruments/descriptions/flute/flute-d4.performance",
    label: "Flute — D4 reference study",
    renderer: "wind",
    source: fluteD4Source,
    decimate: false,
    intro: "The existing D4 flute study, with its complete bore network, gas mixture and blowing gesture. Change its atmosphere or source data and compare the native microphone pressure with the unchanged reference.",
    help: "This is the original reference description: 288 kHz mechanics and 48 kHz output, with an exterior that follows its declared gas. Its jet card is a published-parameter estimate, not resolved turbulent flow or a qualified measured flute. Changing the atmosphere does not add missing jet physics. Geometry, excitation, output scale and all numerical budgets remain explicit in the source.",
  },
  whistleStudy("held", "D5 · hold until 210 ms"),
  whistleStudy("short", "D5 · release at 70 ms"),
  whistleStudy("resumed", "D5 · release at 70 ms, resume at 120 ms"),
  ...clarinetTransitionStarters(readClarinet),
  ...clarinetStudyStarters(clarinetFingeringIndex, readClarinet),
  ...brassStudies,
  {
    name: "data/instruments/descriptions/voice/tom1999-a-C3-speech-comf-flanagan.performance",
    label: "Voice — measured vocal-tract study",
    renderer: "voice",
    source: voiceTractSource,
    decimate: false,
    intro: "The existing Tom et al. vocal-tract study, with its original area measurements, fold parameters, yielding wall and pressure history. Change the ambient gas or physical source records and render the native mouth-pressure radiation.",
    help: "The source keeps its provenance comments and declared 48 kHz output with 96 kHz mechanics. The fold remains the existing lumped two-mass model; this does not add tissue geometry, nasal branches or head diffraction. Shared mixture or attached thermochemical sources drive fold flow, tract losses and the exterior microphone. No spectral fit, retuning or playback-level matching is applied to your edits.",
  },
  ...Object.entries(voiceWords).map(([path, source]) => ({
    name: path.slice("../../../".length),
    label: "Voice — DVTD · sung /" + path.split("dvtd-s1-")[1]!.split("-")[0] + "/ · C3",
    renderer: "voice", source, decimate: false,
    intro: "Dresden Vocal Tract Dataset, subject 1. The tract moves between measured shapes. The pressure, timing and fold tension are authored inputs. C3 is the target pitch.",
    help: "Open Player gestures to edit breath pressure, fold opening, tension or tract timing. Rendering at 48 kHz requires music_render and the xtask material compiler for the five gas species. These studies can exceed the local server’s default 60-second limit. Save experiment to keep the full set of inputs.",
  })),
  ...Object.entries(voiceRigs).sort(([a], [b]) => a.localeCompare(b, "en", {numeric:true})).map(([path, source]) => ({
    name: path.slice("../../../".length),
    label: path.split("/").pop()!.replace(/^dvtd-s1-11-bass-s-rig-/, "/s/ · ").replace(/^dvtd-s1-12-schoen-sh-rig-/, "/ʃ/ · ")
      .replace(/mW(-stevens)?\.performance$/, (_, stevens) => stevens ? " mW · Stevens" : " mW"),
    renderer: "voice-rig", source, decimate: false,
    intro: "Dresden Vocal Tract Dataset, subject 1. A stationary flow rig drives air through a fixed opening and a measured tract. This is an unvoiced research study.",
    help: "Set FSIM_VOICE_RIG on the local server to the voice_rig executable. The original /s/ cards run at 40 kHz and /ʃ/ at 26 kHz. Edit the pressure at the tap or the chamber atmosphere, then compare the reported flow and pressure. The rig uses no external gas packs.",
  })),
  {
    name: "resolved-thermoviscous.performance",
    label: "Resolved flow — 3-D thermoviscous field and radiating bore",
    renderer: "resolved",
    source: resolvedThermoviscousSource,
    decimate: true,
    intro: "Starter: warm resolved nonlinear flow drives a complete three-dimensional thermoviscous acoustic volume before the original radiating DG bore. Edit the tetrahedral field, wall partition, source geometry or breath history and render through the same native resolved performer.",
    help: "The field mesh is explicit SI geometry and must sit outside the nonlinear NSF volume. Its source port must coincide with the selected NSF interface; its downstream port receives the original DG load. The native assembly retains attached finite gas inventories, prepared duct and escape microphones, and their material atmosphere response. Upstream-field and reciprocal-mouth attachments still require their own supported binding. This is manufactured integration geometry, not a measured flute or convergence claim.",
  },
  {
    name: "resolved-thermoviscous-breath.performance",
    label: "Resolved breath — finite gas through 3-D acoustics",
    renderer: "resolved",
    source: resolvedThermoviscousBreathSource,
    decimate: true,
    intro: "Starter: prescribed chamber volume motion and heat change a finite gas inventory, driving the original nonlinear flow, complete thermoviscous volume and radiating bore. A separate escape opening reaches the same microphone through its own physical flow and propagation path.",
    help: "Edit the original gas records, chamber actuation, field geometry or microphone placement. Source and exterior gases remain independently declared; attached thermochemical sources and duct-wall materials use the shared controls. Pressure and temperature follow the same finite inventory's mass and energy balances. Its existing first-order source/flow and heat/volume partition requires clock refinement. The original 96 kHz observation is explicitly decimated to 48 kHz. This manufactured integration specimen does not establish measured flute or reed accuracy.",
  },
  {
    name: "resolved-dg.performance",
    label: "Resolved gas — compressible fields and coupled duct",
    renderer: "resolved",
    source: resolvedDgSource,
    decimate: true,
    intro: "Starter: a small resolved gas field coupled to a spatial duct. Edit the original grid, stationary solids, physical initial states and incoming characteristic history, then render through the native flow solver.",
    help: "This canonical source observes pressure at 96 kHz, with native decimation selected for 48 kHz playback. Changing the gas retains grid geometry and may change the physical flow/duct timestep; the observation clock stays fixed. Attached thermochemical sources and duct-wall materials use the same controls as other performers. This exploratory field fixture is not a complete flute or reed instrument.",
  },
  {
    name: "resolved-dg-pressure.performance",
    label: "Resolved flow — physical blowing pressure",
    renderer: "resolved",
    source: pressureResolvedDgSource,
    decimate: true,
    intro: "Starter: a declared pressure history drives the original resolved gas field and spatial bore. The returning wave and actual gas properties determine inlet flow; the native exterior microphone observes the resulting pressure.",
    help: "boundary pressure gives pascals relative to the original source-face pressure. Change the gas, stationary geometry or pressure history in the source, keeping the declared numerical limits. This is an ideal pressure boundary in the existing local-linear characteristic domain, not finite airway storage or a measured flute. Native decimation preserves the physical solver clock.",
  },
  {
    name: "resolved-dg-warm-ramp.performance",
    label: "Resolved flow — warm breath ramps",
    renderer: "resolved",
    source: warmRampResolvedDgSource,
    decimate: true,
    intro: "Starter: pressure and incoming gas temperature rise and fall through the original resolved flow, bore and exterior microphone. Edit the ramp endpoints to explore breath onset and release.",
    help: "Each ramp acts on the physical source at the start of its existing solver interval. Pressure is in pascals relative to the source reference and temperature is in kelvin; output samples are not enveloped or normalized. This short synthetic source is not a measured player or flute.",
  },
  {
    name: "resolved-dg-split-aperture.performance",
    label: "Resolved flow — bore aperture and escaping air",
    renderer: "resolved",
    source: splitApertureResolvedDgSource,
    decimate: true,
    intro: "Starter: a pressure-driven gas field can flow into a declared bore aperture or escape through the surrounding opening. Change the aperture bounds, matching bore area or surrounding pressure to explore their effect on the coupled flow and microphone pressure.",
    help: "coupled_patch selects original boundary cells; its area must match the bore inlet. The remaining cells keep their explicit pressure or incoming-wave condition. The microphone observes bore-outlet radiation; escaped mouth flow has no separate radiation observer yet. This small numerical fixture is not measured flute geometry or a qualified turbulent jet. Native decimation preserves the physical solver clock.",
  },
  {
    name: "resolved-dg-side-aperture.performance",
    label: "Resolved flow — transverse opening to the atmosphere",
    renderer: "resolved",
    source: sideApertureResolvedDgSource,
    decimate: true,
    intro: "Starter: a pressure-driven gas field has a separate opening in its side wall, while the original end face feeds the bore. Change the gas or opening cells to explore ventilation through the same resolved flow; the microphone observes both openings.",
    help: "reservoir_aperture reference binds the quiescent opening to the original gas material, so pressure, temperature and composition changes also update its density. Explicit density, velocity and temperature remain available for an independent reservoir. Cells retain their original wall and characteristic collars; reservoir mass and energy have separate accounts. This coarse prescribed-boundary fixture does not qualify flute geometry or jet turbulence.",
  },
  {
    name: "resolved-dg-radiating-mouth.performance",
    label: "Resolved flow — mouth and bore radiation feedback",
    renderer: "resolved",
    source: radiatingMouthResolvedDgSource,
    decimate: false,
    intro: "Starter: the resolved side opening and bore outlets push back through one shared exterior radiation model. Change the source gas, matching exterior atmosphere, opening geometry or pressure history to change the physical flow and emitted pressure together.",
    help: "reservoir_feedback solves the original mouth pressure and bore flow together, including their mutual radiation. The reference aperture follows the original source gas; the joint exterior must use the same material state. Common pressure edits reach both gas records. This short 8 kHz numerical fixture retains its declared quadrature and work limits and is not a measured flute.",
  },
  {
    name: "resolved-dg-separate-openings.performance",
    label: "Resolved flow — separate breath and acoustic escape",
    renderer: "resolved",
    source: separateOpeningsResolvedDgSource,
    decimate: false,
    intro: "Starter: warm air enters through one transverse opening while a distinct opening exchanges sound with the exterior. The same resolved gas field couples to the bore and a finite duct on the cork side.",
    help: "boundary aperture selects the driven opening by its declared zero-based index; reservoir_observation aperture selects the escape opening that receives reservoir_feedback. Edit the pressure and temperature history, original gas data or opening cells. The microphone combines escape and bore radiation with their original paths. This short numerical integration fixture still requires physical geometry, grid and jet validation.",
  },
  {
    name: "resolved-dg-finite-reservoir.performance",
    label: "Resolved flow — finite breath chamber",
    renderer: "resolved",
    source: finiteReservoirResolvedDgSource,
    decimate: false,
    intro: "Starter: a finite 10 mL nitrogen chamber feeds one resolved opening while a separate opening radiates alongside the bore and cork duct. The chamber's mass and energy evolve with the actual flow, changing its pressure and temperature.",
    help: "Load the supplied nitrogen species, NASA9 and transport packs through Gas source files, with frozen phase and no water species. finite_reservoir declares the chamber volume and exchange limits; its boundary hold carries only an endpoint. Change volume or initial aperture density and temperature to alter the source. This 8 ms numerical fixture has no breathing pump, mean gas transport through the acoustic ducts, or measured flute qualification. See docs/RESOLVED_NSF_DG_COUPLING.md for the source-pack commands.",
  },
  {
    name: "resolved-dg-multiple-escapes.performance",
    label: "Resolved flow — multiple radiating openings",
    renderer: "resolved",
    source: multipleEscapesResolvedDgSource,
    decimate: true,
    intro: "Starter: the same resolved gas field feeds a bore and two atmospheric openings. The microphone combines each original signed tile flow with its declared placement, delay and exterior gas propagation.",
    help: "Repeat reservoir_observation aperture with each original aperture index. Changing the selected gas updates all exterior paths while retaining the original grid. Multiple observers require an explicit aperture index for each reservoir_feedback reaction. This starter observes both openings without adding reaction; the mutually coupled openings starter demonstrates the shared exterior feedback. These numerical fixtures do not establish measured flute geometry.",
  },
  {
    name: "resolved-dg-actuated-reservoir.performance",
    label: "Resolved flow — chamber work and heat",
    renderer: "resolved",
    source: actuatedReservoirResolvedDgSource,
    decimate: false,
    intro: "Starter: compress and expand a finite nitrogen chamber while adding heat. Its original gas law converts the work and heat into pressure and temperature changes that drive the resolved opening, bore, cork duct and separate radiating escape.",
    help: "Attach the same nitrogen species, NASA9 and transport packs as the finite-chamber starter. boundary finite-reservoir-actuation holds or ramps volume rate in m³/s and heat power in watts; positive rate expands and positive power heats. The native solver integrates those controls on its physical clock and checks the gas, work and exchange budgets before accepting each interval. This 8 ms numerical fixture uses a well-mixed source; it does not supply player anatomy or measured flute validation.",
  },
  {
    name: "resolved-dg-coupled-escapes.performance",
    label: "Resolved flow — mutually coupled openings",
    renderer: "resolved",
    source: coupledEscapesResolvedDgSource,
    decimate: false,
    intro: "Starter: a finite actuated nitrogen chamber drives the resolved fluid, bore and cork duct while two separate openings react through one shared exterior radiation field. Each opening's pressure responds to the other openings' flow.",
    help: "Attach the same nitrogen species, NASA9 and transport packs as the chamber starters. Each reservoir_feedback row selects an observed opening; reservoir_feedback_solve supplies the joint solve limits. The microphone retains every original tile's signed flow and material propagation path. All coupled pressure and work checks precede acceptance. This 8 ms numerical fixture needs native execution and physical refinement before instrument claims.",
  },
  {
    name: "resolved-dg-slit-edge.performance",
    label: "Resolved flow — slit jet and solid edge",
    renderer: "resolved",
    source: slitEdgeResolvedDgSource,
    decimate: true,
    intro: "Starter: blowing pressure drives air through a solid slit nozzle, across a free gap and past a solid edge. The same fluid field feeds a bore aperture and a separate atmospheric opening; the microphone observes the bore outlet.",
    help: "This manufactured geometry uses a 0.5 mm grid, a 1 mm slit and an explicit solid wedge. Edit solids, pressure or gas to change the original flow; no jet card or noise generator supplies the sound. The physical solver keeps its own clock while native decimation produces 48 kHz playback. This short coarse example needs grid and interface refinement before edge-tone or instrument claims.",
  },
  {
    name: "resolved-dg-si-slit-edge.performance",
    label: "Resolved flow — slit and edge in physical coordinates",
    renderer: "resolved",
    source: siSlitEdgeResolvedDgSource,
    decimate: true,
    intro: "Starter: edit the nozzle, slit and solid edge in metres while the original gas solver resolves their flow. The atmospheric opening follows the selected gas material and the bore retains its original radiation and microphone.",
    help: "solid_geometry rasterizes the declared boxes and wedge on the selected grid; changing geometry or mesh data changes the original solid mask. reservoir_aperture_m reference binds the opening's physical bounds and original gas state without reauthoring cells or density. This manufactured 0.5 mm example remains subject to grid, interface and jet refinement; native decimation preserves the physical clock.",
  },
  {
    name: "resolved-dg-upstream.performance",
    label: "Resolved flow — upstream acoustic feedback",
    renderer: "resolved",
    source: upstreamResolvedDgSource,
    decimate: true,
    intro: "Starter: a resolved gas source sits between a finite upstream duct and a downstream bore. Change the upstream geometry, gas or pressure-rise history to change the returning waves and the resulting downstream microphone pressure.",
    help: "upstream_dg declares the original upstream acoustic load. boundary upstream-pressure supplies a pressure rise in pascals between that duct and the resolved zone; both face pressures and flows remain coupled unknowns. Material walls and gas relaxation use the existing source records. This acoustic interface does not transport mean mass or enthalpy into the ducts, and this manufactured fixture does not qualify a complete player airway or flute. Native decimation preserves the 96 kHz solver clock.",
  },
  {
    name: "flue-dg-molecular.performance",
    label: "Flue tube — molecular gas relaxation (exploration)",
    renderer: "wind",
    source: molecularFlueSource,
    decimate: true,
    intro: "Starter: a generic flue-driven tube uses one explicitly declared terrestrial-air relaxation law in its spatial bore and exterior microphone paths. Native decimation retains the 96 kHz mechanics. This numerical fixture uses an interim jet model; it is not a measured flute.",
    help: "dg_molecular and observer_gas molecular select the shared native relaxation law. The ISO terrestrial-air declaration has a limited composition domain: enriching oxygen or adding other gases may be refused until a compatible molecular-law declaration is supplied. The atmosphere editor changes the original gas records and preserves the selected law; it never substitutes an air law or invents molecular coefficients.",
  },
  {
    name: "flue-dg-nolle-molecular.performance",
    label: "Flute — Nolle jet, viscous windway and molecular gas",
    renderer: "wind",
    source: nolleMolecularFlueSource,
    decimate: true,
    intro: "Starter: the existing Nolle/Price jet source drives a spatial bore through a viscous windway. The bore and microphone paths retain molecular gas relaxation. Change the original atmosphere, windway, mouth or bore data and render through the shared native owners.",
    help: "jet_transfer selects the small-signal long-channel source; windway slit derives the channel flow from gas density and viscosity. Internal and exterior gases remain separate. The ISO terrestrial-air relaxation law has a bounded composition domain. This numerical fixture is not a resolved turbulent jet or a measured flute; native decimation retains its 96 kHz mechanics.",
  },
  {
    name: "flue-dg-conical-molecular.performance",
    label: "Conical flue — material gas dynamics (exploration)",
    renderer: "wind",
    source: conicalMolecularFlueSource,
    decimate: true,
    intro: "Starter: a flue drives a conical bore with coupled molecular and wall heat exchange. Change the cone geometry or its uniform gas data, then render the resulting pressure through the original exterior atmosphere.",
    help: "The dg_segment record owns the taper; dg_molecular owns the selected gas relaxation law. The atmosphere controls preserve both. The ISO terrestrial-air law may refuse enriched or additional species until a compatible law is supplied. This example uses a local cylindrical wall approximation and an interim jet source; it does not establish measured oboe, saxophone or flute accuracy. Native decimation retains the 96 kHz mechanics.",
  },
  {
    name: "flue-dg-field-molecular.performance",
    label: "Wind bore — temperature and composition gradients",
    renderer: "wind",
    source: fieldMolecularFlueSource,
    decimate: true,
    intro: "Starter: a conical bore with independently editable temperature and composition stations. Attach the N2 and CO2 species, NASA-9 and transport packs using the axial-gas example recipe. Each local gas state enters the native molecular and wall dynamics; the exterior has its own atmosphere.",
    help: "Select a gas_station in Regional atmosphere to edit its temperature and mole fractions. The dg_bore header owns the shared species columns, and gas owns the common static pressure. This exploration uses manufactured relaxation coefficients and an interim jet; it is not a measured breath field or a qualified instrument. Native decimation retains the 96 kHz mechanics.",
  },
  {
    name: "material_modal_valve/paired-walls.performance",
    label: "Material reeds — paired blades and compliant duct walls",
    renderer: "wind",
    source: materialReedSource,
    decimate: false,
    intro: "Starter: two material-derived reed blades coupled to an upstream tract, downstream bore and material walls. Original blade and wall source tables are included and compile when you render. Edit either attached material table or change each blade region and wall source independently.",
    help: "The original meshes, thickness regions, material stiffness and loss determine blade motion, aperture flow and external microphone pressure. This source already observes its 768 kHz mechanics at 48 kHz; leave additional decimation off. Its manufactured materials are not measured cane or a qualified clarinet/oboe specimen.",
  },
  {
    name: "material_modal_valve/paired-spatial.performance",
    label: "Material reeds — distributed blade contact and opening",
    renderer: "wind",
    source: spatialReedSource,
    decimate: false,
    intro: "Starter: two original material blades meet through their declared nodal gap profile. Original blade source tables are included. Edit the material, local clearances or physical slit edges to change contact, aperture flow and the coupled microphone pressure.",
    help: "The native spatial closure retains every selected mode, local partial closure, signed pressure work and swept flow through the same upstream and downstream ducts. This source already observes its 768 kHz mechanics at 48 kHz, so additional decimation stays off. Its manufactured blade and contact geometry do not establish measured wet-cane or oboe accuracy.",
  },
  {
    name: "material_modal_valve/paired-dg-chimney.performance",
    label: "Material reeds — resolved duct, chimney and regional gases",
    renderer: "wind",
    source: materialReedDgSource,
    decimate: true,
    intro: "Starter: the same material-derived paired blades drive a spatially resolved duct with a side chimney. The original blade sources and native material-card binding are included. The bore, chimney and exterior have separately declared gases and feed the original radiating boundary.",
    help: "This canonical source runs at 96 kHz, with native decimation selected for 48 kHz playback. observer_gas propagates the outlet and chimney sound through dg_exterior using the shared Stokes–Kirchhoff law. Change the material pack or gas data in the source; the same native solver derives the pressure output.",
  },
  {
    name: "material_modal_valve/paired-tensor-dg.performance",
    label: "Material reeds — full directional relaxation",
    renderer: "wind",
    source: tensorReedDgSource,
    decimate: true,
    intro: "Starter: two material reeds carry a complete three-dimensional relaxation tensor through the original plate motion, spatial bore and exterior microphone. Original tensor-blade source tables are included and compile when you render. Edit their directional stiffness or relaxation-time data to compare.",
    help: "loss tensor-maxwell names the source strain limit and complete Mandel branch coefficients, including explicit zeros. The native solver retains coupled normal-strain histories and every declared material point. Equilibrium elasticity stays owned by the same card; material, state-count and clock limits may refuse an unsupported change. This coarse manufactured specimen does not establish measured cane or clarinet/oboe accuracy.",
  },
  {
    name: "material_modal_valve/solid-hereditary-dg.performance",
    label: "Material reed — three-dimensional material memory",
    renderer: "wind",
    source: hereditarySolidReedSource,
    decimate: true,
    intro: "Starter: the original tetrahedral solid retains its source-derived relaxation history while driving the same spatial bore and exterior microphone. Original solid-valve source tables are included and compile when you render. Edit their material properties or the declared geometry, supports and loaded faces.",
    help: "solid_memory selects relaxed or unrelaxed initial material history and explicit projection budgets. Original tensor branches, source relaxation times, signed pressure work and every selected mode enter the existing exact structural solver. Source strain, clock and capacity limits remain active. This small manufactured soft solid does not establish measured cane or instrument accuracy.",
  },
  {
    name: "material_modal_valve/solid-surface-dg.performance",
    label: "Material reed — original solid surface contact",
    renderer: "wind",
    source: surfaceSolidReedSource,
    decimate: true,
    intro: "Starter: a three-dimensional material reed touches its lay along selected original solid faces. Its original solid-valve source tables are included. Change the attached material, local clearances or physical slit edges to hear their effect through the same bore and exterior microphone.",
    help: "solid_closure spatial retains each original nodal normal displacement, including modes whose average opening is zero. Partial slit closure, contact forces and material memory enter the shared native solve. This path uses fixed reference Tet4 faces with parallel normals; it does not resolve a moving fluid channel or establish measured reed accuracy. Native decimation preserves the 96 kHz mechanics.",
  },
  {
    name: "material_modal_valve/solid-dg.performance",
    label: "Material reed — three-dimensional solid",
    renderer: "wind",
    source: solidReedDgSource,
    decimate: true,
    intro: "Starter: an original tetrahedral solid drives the same spatial bore and exterior microphone as the material-plate reeds. Its original solid-valve source tables and native compilation binding are included. Edit the solid geometry, supports, loaded faces or attached material properties.",
    help: "The native solid owner derives mass, stiffness, signed pressure work and the complete coupled viscosity from the declared material tensor. Every selected mode remains, including modes with zero mean opening. This path uses a frozen-frequency material image with explicit dispersion checks; it does not evolve full solid relaxation histories or establish measured reed accuracy. Native decimation preserves the mechanical clock.",
  },
  {
    name: "material_strings/pluck-and-bow.material-strings",
    label: "Strings — pluck and bow with a shared body",
    renderer: "strings",
    source: stringExampleSource,
    decimate: false,
    intro: "Starter: one material-derived string, body and cavity, with a physical preload and bow gesture. The original wire and body sources are included and compile when you render. Edit their attached tables or open your own complete material-string performance.",
    help: "The string performer accepts the same full material cards as the reed and wall solvers, along with legacy claim packs. Replace an attached source at its declared path to change the solved material without browser coefficients. Optional profiles add body geometry, fingers/frets and contact heat. This is a numerical integration fixture, not a measured violin, cello or bass.",
  },
  ...bassNotes.map(({note, name}) => ({
    name, group: "Double bass · open strings", label: `Double bass — bowed ${note}`,
    renderer: "strings", decimate: false,
    source: async () => {
      const read = starterSourceFiles[`../../../${name}`];
      if (!read) throw new Error(`Original bass performance is unavailable for ${note}.`);
      return read();
    },
    intro: `Open ${note} on a single Spirocore string with its own bridge point, horsehair bow and shared shell model. Record connection forces to inspect the attack before the compact pressure observer.`,
    help: "This offline study maps a maker’s double-bass dimensions onto a scaled violin outline. It extrapolates wood properties at low frequencies and specifies no intrinsic string loss. The 256 requested modes and 5 kHz search limit do not establish the retained bandwidth. Check the native solve before interpreting high frequencies.",
  })),
  {
    name: "material_strings/cannone-dominant-g3.material-strings",
    label: "Violin — il Cannone shell and four material strings",
    renderer: "strings",
    source: cannoneStringSource,
    decimate: true,
    intro: "Offline il Cannone G3 study, with its original 8 mm shell assembly, four material strings and six material-source tables. Change the shell geometry, assembly choices, material data or atmosphere; the native renderer rebuilds their shared physical response.",
    help: "The original two-second study retains 144 kHz mechanics, 30 body modes in the 15–2000 Hz window, and all four coupled strings. It uses sourced substitute tonewoods, homogenized string sections, an authored Stribeck bow law, a lumped cavity and a compact pressure observer. This model does not establish full-band or measured-instrument accuracy. A full solve can exceed an hour on the documented host. Use a shorter study within your compute budget. The source table and assembly options own body and cavity dimensions.",
  },
  {
    name: "material_strings/measured-cello-g.material-strings",
    label: "Strings — measured cello G coefficients on a laboratory plate",
    renderer: "strings",
    source: measuredStringSource,
    decimate: false,
    intro: "Starter: published whole-string mass and bending-stiffness estimates drive a manufactured laboratory plate. The original Lampis source table, attribution, plate sources and compilation bindings are included. Render with the native material compiler configured, then edit a source table to compare.",
    help: "The measured setup and property selectors describe one published string on a laboratory receiver. Its temperature_known=0 stays independent of body and gas temperature. No intrinsic loss law or reference-fluid inertial correction is inferred; sampled gas resistance remains. A replacement measured source must supply matching length, radius, fixed tension and explicit selectors. This fixture does not establish complete cello acoustics or measured recording accuracy.",
  },
  {
    name: "material_strings/nonlinear-preload.material-strings",
    label: "Strings — force-loaded nonlinear pizzicato",
    renderer: "strings",
    source: nonlinearPreloadStringSource,
    decimate: false,
    intro: "Starter: a force-loaded material string with bonded layers, two transverse planes, torsion, geometric stretching and a coupled body/cavity. Original wire, sleeve and body sources are included. The force is released at sample zero from the solved coupled equilibrium.",
    help: "Change material sources, geometry or the declared preload force. The native solver derives the initial deformation from the same storage law used during playback, retaining the original relaxed material histories. Longitudinal-wave descriptions use this same preload path. This manufactured specimen does not establish measured violin, cello or bass accuracy.",
  },
  {
    name: "material_strings/nonlinear-stopped-preload.material-strings",
    label: "Strings — force-loaded contact and nonlinear material",
    renderer: "strings",
    source: stoppedNonlinearStringSource,
    decimate: false,
    intro: "Starter: a force-loaded layered string equilibrates against the original compliant stop while retaining geometric stretching, torsion, body and cavity motion. Original wire, sleeve and body sources are included, with stopped-pluck.stops already selected as the contact profile.",
    help: "The native solver balances material, support and normal-contact forces together before releasing the declared load at sample zero. Change material sources or the attached stop profile to change the initial shape and ensuing pressure. The supplied stop is manufactured data; material-stop profiles use source-bound normal contact through the same solver. This is not a measured violin, cello or bass.",
  },
  {
    name: "material_strings/tensor-body.material-strings",
    label: "Strings — full tensor body memory",
    renderer: "strings",
    source: tensorBodyStringSource,
    decimate: false,
    intro: "Starter: a material string drives a body with complete three-dimensional tensor relaxation. Original wire and tensor-body material sources are included, with tensor-body.body selected. Replace the profile with the canonical finer tensor-body-shared.body to explore spatial refinement.",
    help: "The native body retains all six source strain histories, including out-of-plane effects and reciprocal string reactions. The shared profile uses exact equal-time history coordinates so its finer mesh fits the same state cap; every original material-point history remains reconstructible. Change branch_33 or relaxation_time in the source and rebuild its pack to compare pressure. This fixed-state manufactured cantilever is not a measured violin, cello or bass. Its 48 kHz clock needs no decimation.",
  },
  {
    name: "material_strings/rayleigh-observed.material-strings",
    label: "Strings — material plate and exterior microphone",
    renderer: "strings",
    source: observedStringSource,
    decimate: false,
    intro: "Starter: a plucked material string drives a regional orthotropic plate, with reciprocal acoustic loading and a microphone at its declared position. Original wire and directional-body sources are included, with orthotropic.body already selected as the body profile.",
    help: "The native observer integrates signed plate motion over source-to-microphone paths through the original gas. Change material sources or atmosphere data and render again. The body uses an infinite baffle and synthetic specimen data; this flat-plate fixture does not represent a complete measured violin, cello or bass.",
  },
  {
    name: "material_strings/regional-cavity.material-strings",
    label: "Strings — independent cavity and exterior gases",
    renderer: "strings",
    source: regionalCavityStringSource,
    decimate: false,
    intro: "Starter: a material string and closed shell with a helium-filled interior and a separately declared exterior atmosphere. Original wire and shell sources are included, with closed-shell-cavity.body selected so both gas regions reach the native coupled solve.",
    help: "cavity_gas supplies the original interior acoustic field; gas supplies the exterior and string drag. Change either atmosphere independently while keeping their static pressures equal, or apply a common pressure with the atmosphere editor. The body profile is required for the cavity declaration. This manufactured shell fixture is not a measured violin, cello or bass.",
  },
  {
    name: "material_strings/relaxing-layered-strings.material-strings",
    label: "Strings — bonded layers with original relaxation spectra",
    renderer: "strings",
    source: layeredStringSource,
    decimate: false,
    intro: "Starter: layered strings with independent source relaxation spectra. Original relaxing-wire and body sources are included. Change their attached tables or the layer geometry in the performance; the shared constitutive solver retains each layer's history.",
    help: "This perfectly bonded concentric-section model retains original per-layer moduli and relaxation times. It does not add sliding helical windings. Keep the stated end-load or displacement comparison and pressure scale when comparing material substitutions.",
  },
  {
    name: "material_strings/compliant-ribbon.material-strings",
    label: "Strings — material bow-hair compliance",
    renderer: "strings",
    source: compliantRibbonSource,
    decimate: false,
    intro: "Starter: the bow drives a finite ribbon of compliant hair coupled to the original string, body and cavity. Original wire, body and horsehair sources are included. Change the attached hair material table, radius, length, contacting-hair count or contact position in the source to change its mechanical response.",
    help: "The native solver derives hair stiffness and damping from the selected material properties and geometry, retaining spring energy and contact history during gestures and release. The source explicitly selects the published quasistatic spring-dashpot continuation; it omits fiber inertia and uses a prescribed normal load. The fixture retains an authored Coulomb interface, so it does not establish rosin-contact physics or realistic violin/cello sound. Keep the pressure scale fixed when comparing variants.",
  },
  {
    name: "material_strings/shear-layer-bow.material-strings",
    label: "Strings — material shear layer and distributed bow contact",
    renderer: "strings",
    source: shearStringSource,
    decimate: false,
    intro: "Starter: a material shear layer drives distributed bow contact on the original string/body/cavity system. Original wire, body and manufactured shear-layer sources are included; editing the attached material tables changes the native contact law when rendered.",
    help: "Layer shear modulus, yield stress and plastic viscosity control retained elastic/plastic history and the actual pressure output. The native instructions describe geometric stretching, longitudinal waves and optional contact heat. Heat feedback requires the same materials to supply caloric and transport data; this isothermal fixture does not invent them.",
  },
  {
    name: "plate-mesh.performance",
    label: "Plate — triangular mesh, material sections and force history",
    renderer: "plate",
    source: plateMeshSource,
    decimate: false,
    intro: "Starter: the original two-region flat plate, with explicit mesh, supports and a distributed force history. Change the geometry, material sections or ambient gas, then render through the native plate solver. Frequencies and radiation areas derive from the assembled plate.",
    help: "The supplied sections are labelled illustrative fixtures, not measured material. Replace a section with section material isotropic THICKNESS_M PACK STATE [AXIS=VALUE ...], or the native orthotropic form, and attach its material pack or original compilation sources. The ambient record controls the compact baffled observer. Add radiation-load baffled-piston immediately after observer to include the existing gas-dependent mechanical reaction. This linear flat-plate model does not establish full-instrument realism, mutual radiation or continuum convergence; its declared damping remains an explicit research input. The original 48 kHz clock is retained.",
  },
  {
    name: "finite_gas_string/browser-feedback-flow.string",
    label: "Heated string — electrical feedback and finite gas",
    renderer: "finite-gas-string",
    source: finiteGasStringSource,
    decimate: false,
    intro: "Starter: a current heats a vibrating material string while its resistance, material loss and surrounding gas evolve. The same accepted trajectory exchanges heat and transfers gas through a nozzle. Attach the original string pack, nitrogen source packs, initial gas record and nitrogen-reservoir.gas from the native example recipe.",
    help: "electrical_feedback closes deposited Joule heat against endpoint resistance. The 48 kHz source preserves vibration and observes compact pressure while the finite gas temperature, composition and transport state change. Download its synchronized CSV for temperatures, source work, heat transfer and energy residuals. This manufactured short fixture uses first-order heat-then-flow integration and a diagnostic pressure observer; it is not measured wire data or a chamber acoustics model.",
  },
];
const exampleUrl = (name: string): string =>
  `https://github.com/Dicklesworthstone/frankensim/blob/main/${name.startsWith("data/") ? name : `crates/fs-couple/examples/${name}`}`;
const LOCAL_FILE_LIMIT = 1_048_576; // Bound file reading even on a static host without a renderer.
const message = (error: unknown): string => error instanceof Error ? error.message : String(error);

/** A source editor and native render client. Synthesis stays in the Rust renderer. */
export function createNativeWindPanel(): HTMLElement {
  let selectedExample: typeof EXAMPLES[number] = initialExample;
  const renderer = el("select", {id: "native-performance-renderer", class: "btn"},
    el("option", {value: "wind"}, "Wind — reeds, jets and material valves"),
    el("option", {value: "lip"}, "Brass — lip valve, bore and radiated pressure"),
    el("option", {value: "voice"}, "Voice — glottal source and vocal tract"),
    el("option", {value: "voice-rig"}, "Research — voice flow rig at its original sample rate"),
    el("option", {value: "resolved"}, "Resolved flow — physical gas fields and spatial duct"),
    el("option", {value: "strings"}, "Strings — materials, bow/contact and shared body"),
    el("option", {value: "plate"}, "Plate — mesh, material sections and physical forces"),
    el("option", {value: "finite-gas-string"}, "Heated string — electrical, thermal and finite-gas feedback"));
  const selectedRenderer = (): NativeRenderer =>
    renderer.value === "strings" || renderer.value === "resolved" || renderer.value === "finite-gas-string"
      || renderer.value === "lip" || renderer.value === "voice" || renderer.value === "voice-rig" || renderer.value === "plate" ? renderer.value : "wind";
  const rendererAvailable = (next: NativeWindStatus | null): boolean => {
    const selected = selectedRenderer();
    return Boolean(next?.available && (selected === "wind"
      ? next.renderers?.wind !== false : next.renderers?.[selected] === true));
  };
  const starter = el("select", { id: "native-wind-starter", class: "btn" });
  const clarinetGroup = el("optgroup", {label: "Buffet Prestige B♭ clarinet fingerings"});
  const rigGroup = el("optgroup", {label: "DVTD voice flow rigs · research"});
  const starterGroups = new Map<string, HTMLOptGroupElement>();
  for (const example of EXAMPLES) {
    const option = el("option", {value: example.name}, example.label);
    if (example.group) {
      let group = starterGroups.get(example.group);
      if (!group) {
        group = el("optgroup", {label: example.group});
        starterGroups.set(example.group, group);
        starter.append(group);
      }
      group.append(option);
    } else if (example.renderer === "voice-rig") {
      if (!rigGroup.parentNode) starter.append(rigGroup);
      rigGroup.append(option);
    } else if (example.name.startsWith(CLARINET_STUDY_DIRECTORY + "/")) {
      if (!clarinetGroup.parentNode) starter.append(clarinetGroup);
      clarinetGroup.append(option);
    } else starter.append(option);
  }
  const introduction = el("p", { class: "nw-intro" }, selectedExample.intro);
  const sourceHelp = el("p", { id: "native-wind-source-help" }, selectedExample.help);
  const canonical = el("a", { href: exampleUrl(selectedExample.name), target: "_blank", rel: "noopener" }, "Canonical example");
  const source = el("textarea", { id: "native-wind-source", class: "nw-source", rows: "15",
    spellcheck: "false", autocapitalize: "off", autocomplete: "off", wrap: "off",
    "aria-describedby": "native-wind-source-help" });
  source.value = initialExample.source;
  // A textarea normalizes CRLF. Keep the loaded UTF-8 text until the user edits it.
  let loadedSource = initialExample.source;
  let loadedEditorValue = source.value;
  const currentSource = (): string => source.value === loadedEditorValue ? loadedSource : source.value;
  const sourceInfo = el("span", { class: "small muted" });
  const connection = el("span", { class: "nw-connection", role: "status", "aria-live": "polite" }, "Checking local renderer…");
  const result = el("p", { class: "nw-result small", role: "status", "aria-live": "polite", "aria-atomic": "true" });
  const render = el("button", { type: "button", class: "btn primary" }, "Render WAV");
  const cancel = el("button", { type: "button", class: "btn" }, "Cancel render");
  const check = el("button", { type: "button", class: "btn" }, "Check renderer");
  const open = el("button", { type: "button", class: "btn" }, "Open performance…");
  const openExperiment = el("button", {type:"button", class:"btn"}, "Open experiment…");
  const saveExperiment = el("button", {type:"button", class:"btn"}, "Save experiment");
  const experimentFile = el("input", {type:"file", accept:".json,application/json",
    "aria-label":"Open a complete native experiment with its material sources"});
  experimentFile.hidden = true;
  const reset = el("button", { type: "button", class: "btn" }, "Reset example");
  const attach = el("button", { type: "button", class: "btn" }, "Attach source files…");
  const attachmentFile = el("input", { type: "file", multiple: "",
    "aria-label": "Attach material packs or other referenced native source files" });
  attachmentFile.hidden = true;
  const decimate = el("input", { type: "checkbox", id: "native-wind-decimate" });
  const decimation = el("label", { for: "native-wind-decimate", class: "small nw-decimation" }, decimate,
    " Use native decimation for a performance above 48 kHz (mechanics keep their original clock)");
  const attachmentList = el("div", { class: "nw-attachments" });
  const attachmentInfo = el("p", { class: "small muted" });
  const attachmentPanel = el("section", { "aria-label": "Attached source files" },
    attachmentInfo, attachmentList);
  type Attached = NativeWindAttachment & { sha256: string };
  let attachments: Attached[] = [];
  let replacing: Attached | null = null;
  const replacementFile = el("input", {type:"file", "aria-label":"Replace an attached source without changing its path"});
  replacementFile.hidden = true;
  let editingAttachment: Attached | null = null;
  let loadedAttachmentSource = "", loadedAttachmentEditorValue = "";
  const attachmentEditorTitle = el("label", {for:"native-attachment-source"});
  const attachmentSource = el("textarea", {id:"native-attachment-source", class:"nw-source", rows:"12",
    spellcheck:"false", autocapitalize:"off", autocomplete:"off", wrap:"off"});
  const currentAttachmentSource = (): string => attachmentSource.value === loadedAttachmentEditorValue
    ? loadedAttachmentSource : attachmentSource.value;
  const applyAttachment = el("button", {type:"button", class:"btn primary"}, "Apply source edit");
  const cancelAttachment = el("button", {type:"button", class:"btn"}, "Cancel edit");
  const attachmentEditor = el("section", {"aria-label":"Edit attached physical source"},
    attachmentEditorTitle,
    el("p", {class:"small muted"}, "Edit original manifest, material table, profile, geometry or control records. Apply keeps this file's path and all profile associations; the native renderer checks the physical data. Binary material, interface and model packs use Replace."),
    attachmentSource, el("div", {class:"btn-row"}, applyAttachment, cancelAttachment));
  attachmentEditor.hidden = true;
  const attachmentIdentity = (): string => JSON.stringify(attachments.map(file => [file.path, file.sha256]));
  const materials = createNativeMaterialManifests(() => { refreshSourcePaths(); edited(); });
  const gas = createNativeGasControls(() => edited());
  const gasSourceChoice = el("select", {"aria-label":"Gas species from original material sources"},
    ...NATIVE_GAS_LIBRARY.map(entry => el("option", {value:entry.id}, entry.label)));
  const addGasSource = el("button", {type:"button", class:"btn"}, "Add original gas sources");
  const gasLibrary = el("section", {class:"nw-gas-controls", "aria-label":"Gas source library"},
    el("h4", {}, "Atmosphere from material data"),
    el("p", {class:"small muted"}, "Add the original species, heat-capacity and transport data from the material database. Each choice includes its source tables and compilation bindings. Set your mixture fractions in Regional atmosphere using the thermochemical model, then choose the phase policy and water identity below. Your existing source selections are retained."),
    el("div", {class:"btn-row"}, gasSourceChoice, addGasSource));
  const profiles = createNativeStringProfiles(() => edited());
  const finiteGasString = createNativeFiniteGasStringControls(() => edited());
  const writeSource = (next: string): void => {
    source.value = next; loadedSource = next; loadedEditorValue = source.value;
    edited();
  };
  const atmosphere = createNativeAtmosphereControls(currentSource, writeSource, () => controls());
  const passive = createPassivePanel();
  const gestures = createNativeGestureControls(currentSource, writeSource, () => controls());
  const tracts = measuredTracts(tractMeasurements);
  const posture = el("select", {"aria-label":"Measured player posture"}, ...tracts.map(p => {
    const [participant, tube, register] = p.name.split("_");
    return el("option", {value:p.name}, `Player ${participant} · ${tube} tube · ${register} note`);
  }));
  const existingReference = el("option", {value:"existing"}, "Keep the source’s player-tract pressure reference");
  const pressureSite = el("select", {"aria-label":"Pressure reference for the player tract"},
    el("option", {value:""}, "Choose pressure reference…"), existingReference,
    el("option", {value:"mouth"}, "Mouth pressure"), el("option", {value:"lung"}, "Pressure at the far end"));
  const tau = el("input", {type:"number", min:"0", step:"any", "aria-label":"Mouth-pressure regulation time in seconds"});
  const timing = el("label", {}, "Regulation time (s)", tau);
  const glottis = el("input", {type:"checkbox"});
  const glottisLabel = el("span");
  const sourceDetails = el("p", {class:"small muted"});
  const applyTract = el("button", {type:"button", class:"btn"}, "Apply player tract");
  const tractStatus = el("p", {class:"small", role:"status", "aria-live":"polite"});
  const tractInputs = el("fieldset", {class:"nw-gas-fields"}, el("legend", {}, "Measured player vocal tract"),
    el("p", {class:"small muted"}, "Use a saxophonist’s measured airway upstream of the valve. The study used a saxophone mouthpiece on an 18 or 28 cm tube. Selecting a posture replaces the tract sections in the performance source. ",
      el("a", {href:"https://doi.org/10.1250/ast.42.83", target:"_blank", rel:"noopener"}, "Kaburagi et al. (2021)")),
    el("label", {}, "MRI profile", posture), sourceDetails,
    el("label", {}, glottis, " ", glottisLabel),
    el("label", {}, "Where the gesture pressure acts", pressureSite), timing, applyTract, tractStatus);
  const chosenTract = () => tracts.find(p => p.name === posture.value)!;
  const refreshTractChoice = (): void => {
    const p = chosenTract();
    sourceDetails.textContent = `40 sections · ${(p.lengthM * 100).toFixed(1)} cm from the glottis to the mouthpiece.`;
    const measuredAt = p.glottis.posture.split("_").slice(1).join(" ");
    glottisLabel.textContent = p.glottis.posture === p.name ? "Include glottis measured in this posture"
      : `Use this player’s glottis from the ${measuredAt} posture as a proxy`;
    timing.hidden = pressureSite.value !== "mouth";
  };
  posture.addEventListener("change", () => { glottis.checked = false; refreshTractChoice(); });
  pressureSite.addEventListener("change", refreshTractChoice);
  refreshTractChoice();
  applyTract.addEventListener("click", () => {
    const p = chosenTract();
    try {
      if (!pressureSite.value) throw new Error("Choose where the performance’s blowing pressure acts.");
      const pressure = pressureSite.value === "mouth" ? {kind:"mouth" as const, tauS:tau.valueAsNumber}
        : {kind:pressureSite.value === "lung" ? "lung" as const : "existing" as const};
      writeSource(applyMeasuredTract(currentSource(), p, pressure, glottis.checked));
      tractStatus.textContent = `Applied ${p.name} to the performance source.`;
    } catch (error) { tractStatus.textContent = message(error); }
  });
  // Reuse the same record editor for original attached gas files. Applying the
  // gas draft changes this editor; Apply source edit publishes bytes and identity
  // together through replaceAttachedSource, preserving every source association.
  const attachmentAtmosphere = createNativeAtmosphereControls(currentAttachmentSource, next => {
    attachmentSource.value = next;
    loadedAttachmentSource = next; loadedAttachmentEditorValue = attachmentSource.value;
    attachmentAtmosphere.refresh(next);
    controls();
  }, () => controls());
  attachmentEditor.insertBefore(attachmentAtmosphere.element, attachmentSource);
  const file = el("input", { type: "file", accept: ".performance,.material-strings,.string,.txt,text/plain",
    "aria-label": "Open a native physical performance" });
  file.hidden = true;
  const audio = el("audio", { controls: "", preload: "metadata", "aria-label": "Your native physical render" });
  const download = el("a", { class: "btn", download: "wind-render.wav" }, "Download WAV");
  const historyDownload = el("a", {class:"btn", download:"string-history.csv"}, "Download synchronized CSV");
  historyDownload.hidden = true;
  const renderedFrom = el("p", { class: "small muted" });
  const renderedFiles = el("p", { class: "small muted nw-file-identities" });
  const playback = el("div", { class: "nw-playback" }, audio, download, historyDownload, renderedFrom, renderedFiles);
  playback.hidden = true;
  cancel.hidden = true;
  const comparison = createNativeComparisonPanel(() => audio.pause());
  const folds = createVoiceTracePanel();
  const windTrace = createWindTracePanel();
  const lips = createLipWindowPanel(audio);
  audio.addEventListener("play", () => comparison.stop());

  let status: NativeWindStatus | null = null;
  let checking: AbortController | null = null;
  let rendering: AbortController | null = null;
  let loadingFile = false;
  let previewUrl: string | null = null;
  let historyUrl: string | null = null;
  let renderedSource: string | null = null;
  let renderedAttachmentIdentity: string | null = null;
  let renderedDecimate = false;
  let renderedGasIdentity: string | null = null;
  let renderedProfileIdentity: string | null = null;
  let renderedFiniteGasIdentity: string | null = null;
  let renderedMaterialIdentity: string | null = null;
  let renderedRenderer: string | null = null;
  let sourceName = selectedExample.name;

  const controls = (): void => {
    const active = rendering !== null;
    const otherEdit = active || loadingFile || editingAttachment !== null;
    const locked = otherEdit || atmosphere.hasDraft() || gestures.hasDraft();
    render.disabled = locked || checking !== null || !rendererAvailable(status) || Boolean(status?.busy) || !source.value.trim();
    cancel.hidden = !active;
    check.disabled = active || checking !== null;
    open.disabled = locked;
    openExperiment.disabled = locked;
    saveExperiment.disabled = locked || !source.value.trim();
    reset.disabled = locked;
    starter.disabled = locked;
    renderer.disabled = locked;
    const rig = selectedRenderer() === "voice-rig";
    folds.controls.hidden = selectedRenderer() !== "voice";
    folds.setDisabled(locked);
    windTrace.update(selectedRenderer(), currentSource(), decimate.checked, locked);
    lips.controls.hidden = selectedRenderer() !== "lip";
    lips.setDisabled(locked);
    attach.disabled = locked || rig;
    const heated = selectedRenderer() === "finite-gas-string";
    const sourceClock = heated || rig || ["lip", "voice", "plate"].includes(selectedRenderer());
    decimate.disabled = locked || sourceClock;
    decimation.hidden = sourceClock;
    gas.setDisabled(locked);
    gasSourceChoice.disabled = addGasSource.disabled = locked || rig;
    gasLibrary.hidden = rig;
    materials.setDisabled(locked);
    materials.setAvailable(status?.supportsMaterialManifests === true);
    tractInputs.hidden = selectedRenderer() !== "wind" || !supportsMeasuredTract(currentSource());
    tractInputs.disabled = locked;
    atmosphere.setDisabled(otherEdit || gestures.hasDraft());
    gestures.setDisabled(otherEdit || atmosphere.hasDraft());
    atmosphere.element.hidden = heated;
    passive.hidden = selectedRenderer() !== "wind";
    profiles.element.hidden = selectedRenderer() !== "strings";
    profiles.setDisabled(locked || selectedRenderer() !== "strings");
    finiteGasString.element.hidden = !heated;
    finiteGasString.setDisabled(locked || !heated);
    attachmentList.querySelectorAll<HTMLInputElement | HTMLButtonElement>("input,button")
      .forEach(control => { control.disabled = locked; });
    source.readOnly = locked;
    source.setAttribute("aria-busy", String(active));
    attachmentAtmosphere.setDisabled(active || loadingFile || editingAttachment === null);
    attachmentSource.readOnly = active || loadingFile || attachmentAtmosphere.hasDraft();
    applyAttachment.disabled = active || loadingFile || attachmentAtmosphere.hasDraft();
    cancelAttachment.disabled = active || loadingFile;
    render.textContent = active ? "Rendering…" : "Render WAV";
  };
  const edited = (): void => {
    tractStatus.textContent = "";
    existingReference.disabled = !/^[ \t]*player_tract[ \t]/m.test(currentSource());
    if (existingReference.disabled && pressureSite.value === "existing") pressureSite.value = "";
    else if (!existingReference.disabled && !pressureSite.value) pressureSite.value = "existing";
    refreshTractChoice();
    atmosphere.refresh(currentSource());
    gestures.refresh(currentSource());
    sourceInfo.textContent = `${sourceName} · ${new TextEncoder().encode(currentSource()).byteLength.toLocaleString()} bytes`;
    if (renderedSource !== null) {
      renderedFrom.textContent = currentSource() === renderedSource && attachmentIdentity() === renderedAttachmentIdentity && decimate.checked === renderedDecimate && gas.identity() === renderedGasIdentity && selectedRenderer() === renderedRenderer && profiles.identity() === renderedProfileIdentity && finiteGasString.identity() === renderedFiniteGasIdentity && materials.identity() === renderedMaterialIdentity
        ? "This WAV was rendered from the performance and source files currently shown."
        : "This WAV is from your previous performance or source files. Render again to hear your edits.";
    }
    controls();
  };
  const clearPreview = (): void => {
    folds.clear();
    lips.clear();
    audio.pause();
    audio.removeAttribute("src");
    audio.load();
    download.removeAttribute("href");
    historyDownload.removeAttribute("href");
    historyDownload.hidden = true;
    playback.hidden = true;
    renderedSource = null;
    renderedAttachmentIdentity = null;
    renderedGasIdentity = null;
    renderedProfileIdentity = null;
    renderedFiniteGasIdentity = null;
    renderedMaterialIdentity = null;
    renderedRenderer = null;
    renderedFiles.textContent = "";
    if (previewUrl !== null) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    if (historyUrl !== null) URL.revokeObjectURL(historyUrl);
    historyUrl = null;
  };
  const showResult = (text: string, refused = false): void => {
    result.textContent = text;
    result.classList.toggle("nw-refused", refused);
  };

  const checkConnection = async (): Promise<void> => {
    checking?.abort();
    const controller = new AbortController();
    checking = controller;
    status = null;
    connection.textContent = "Checking local renderer…";
    controls();
    const timeout = window.setTimeout(() => controller.abort(), 5000);
    try {
      const next = await nativeWindStatus(controller.signal);
      if (checking !== controller) return;
      status = next;
      connection.textContent = !rendererAvailable(next) ? "Selected native renderer unavailable"
        : next.busy ? "Local renderer is busy" : "Local renderer ready";
      if (!rendererAvailable(next)) {
        showResult(selectedRenderer() === "voice-rig"
          ? "Set FSIM_VOICE_RIG to the absolute path of the voice_rig example before starting the local server."
          : "Configure the selected native executable in the local Instrument Lab server to render and listen. You can edit the source here.");
      } else if (next.busy) {
        showResult("Another render is running. Check the renderer again when it finishes.");
      } else {
        showResult(`Ready to render. The local render limit is ${Math.ceil(next.timeoutMs / 1000)} seconds.`);
      }
    } catch {
      if (checking !== controller) return;
      connection.textContent = "Native renderer unavailable";
      showResult("This host has no native renderer connection. Open the local Instrument Lab server to render and listen.");
    } finally {
      window.clearTimeout(timeout);
      if (checking === controller) {
        checking = null;
        controls();
      }
    }
  };

  render.addEventListener("click", () => {
    if (!status || !rendererAvailable(status) || status.busy || rendering || checking || loadingFile) return;
    const connected = status;
    const submitted = currentSource();
    const submittedFiles = attachments.map(file => ({ ...file }));
    const submittedAttachmentIdentity = attachmentIdentity();
    const submittedDecimate = decimate.checked;
    const submittedRenderer = selectedRenderer();
    let submittedMaterials: NativeMaterialManifest[] | undefined;
    let submittedGas: NativeWindGasSources | undefined;
    let submittedProfiles: NativeStringProfiles | undefined;
    let submittedCoatingGuard: NativeCoatingStrainGuard | undefined;
    let submittedFiniteGas: NativeFiniteGasStringSources | undefined;
    try {
      submittedMaterials = materials.read();
      submittedGas = gas.read();
      submittedProfiles = submittedRenderer === "strings" ? profiles.read() : undefined;
      submittedCoatingGuard = submittedRenderer === "strings" ? profiles.readCoatingStrainGuard() : undefined;
      submittedFiniteGas = submittedRenderer === "finite-gas-string" ? finiteGasString.read() : undefined;
    }
    catch (error) { showResult(message(error), true); return; }
    const submittedGasIdentity = gas.identity();
    const submittedProfileIdentity = profiles.identity();
    const submittedFiniteGasIdentity = finiteGasString.identity();
    const submittedMaterialIdentity = materials.identity();
    const controller = new AbortController();
    rendering = controller;
    audio.pause();
    comparison.stop();
    showResult("Rendering your performance from its material, gas and geometry data…");
    controls();
    let timedOut = false;
    const timeout = window.setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, connected.timeoutMs + 5000);
    void (async () => {
      try {
        const native = await renderNativePerformance(submitted, submittedFiles, connected, {renderer:submittedRenderer,
          decimate:submittedDecimate, gasSources:submittedGas, stringProfiles:submittedProfiles,
          coatingStrainGuard:submittedCoatingGuard, glottalTrace:submittedRenderer === "voice" && folds.record.checked,
          flueTrace:windTrace.capture === "flue", reedTrace:windTrace.capture === "reed", bridgeTrace:windTrace.capture === "bridge",
          finiteGasString:submittedFiniteGas, materialManifests:submittedMaterials}, controller.signal);
        if (rendering !== controller || controller.signal.aborted) return;
        let details = submittedFiles.length
          ? "Rendered source files: " + submittedFiles.map(file => `${file.path} · ${file.bytes.byteLength.toLocaleString()} bytes · SHA-256 ${file.sha256}`).join("\n")
          : "This render used no attached source files.";
        if (native.voiceRig) {
          const rig = native.voiceRig, flow = rig.mean_glottal_flow_last_2_s_m3_s;
          const span = rig.samples > 2 * rig.output_rate_hz ? "the final 2 s" : "the full render";
          details = `Research rig · ${rig.output_rate_hz.toLocaleString()} Hz · ${rig.rms_pa.toPrecision(5)} Pa RMS`
            + (flow === null ? "" : ` · mean flow over ${span} ${flow.toPrecision(5)} m³/s`)
            + ` · ${rig.clipped} of ${rig.samples} samples clipped.`;
        }
        if (submittedMaterials) details += "\nCompiled material sources: " + submittedMaterials.map(binding =>
          `${binding.packPath} from ${binding.manifestPath}` + (binding.materialState
            ? ` · material ${binding.materialState.chemistry} / ${binding.materialState.phase} / ${binding.materialState.process} / revision ${binding.materialState.revision}`
            : " · original source envelope")).join("; ");
        if (submittedGas) details += "\nGas associations: " + submittedGas.components
          .map(component => `${component.speciesPath} / ${component.nasa9Path} / ${component.transportPath}`).join("; ")
          + ` · phase ${submittedGas.phase} · water ${submittedGas.waterSpecies ?? "none"}`;
        if (submittedProfiles) details += "\nString profiles: " + Object.entries(submittedProfiles)
          .map(([role, path]) => `${role}: ${path}`).join("; ");
        if (submittedCoatingGuard) details += `\nCoating strain checks: maximum bytes ${submittedCoatingGuard.maximumBytes}, maximum work ${submittedCoatingGuard.maximumWork}`;
        if (submittedFiniteGas) details += `\nHeated string: ${submittedFiniteGas.solidPath} · initial gas: ${submittedFiniteGas.gasRecordPath}`;
        await comparison.setCurrent(native, sourceName,
          `Performer: ${submittedRenderer} · native decimation: ${submittedDecimate}\n${details}\n\nOriginal performance:\n${submitted}`, controller.signal);
        if (rendering !== controller || controller.signal.aborted) return;
        const nextUrl = URL.createObjectURL(native.wave);
        clearPreview();
        previewUrl = nextUrl;
        renderedSource = submitted;
        renderedAttachmentIdentity = submittedAttachmentIdentity;
        renderedDecimate = submittedDecimate;
        renderedGasIdentity = submittedGasIdentity;
        renderedProfileIdentity = submittedProfileIdentity;
        renderedFiniteGasIdentity = submittedFiniteGasIdentity;
        renderedMaterialIdentity = submittedMaterialIdentity;
        renderedRenderer = submittedRenderer;
        renderedFiles.textContent = details;
        audio.src = nextUrl;
        download.href = nextUrl;
        download.download = `${sourceName.replace(/\.[^.]*$/, "") || "physical"}-render.wav`;
        if (native.voiceTrace) folds.show(native.voiceTrace, download.download.slice(0, -4), submitted);
        const mechanics = native.flueTrace ?? native.reedTrace ?? native.bridgeTrace;
        if (mechanics) windTrace.rendered(mechanics, download.download.slice(0, -4));
        if (native.lipWindows) lips.show(native.lipWindows, download.download.slice(0, -4));
        if (native.history) {
          historyUrl = URL.createObjectURL(native.history);
          historyDownload.href = historyUrl;
          historyDownload.download = `${sourceName.replace(/\.[^.]*$/, "") || "physical"}-history.csv`;
          historyDownload.hidden = false;
        }
        playback.hidden = false;
        edited();
        if (native.voiceRig) {
          const clipped = native.voiceRig.clipped > 0;
          showResult(clipped ? "The rig WAV clipped. Increase full_scale_pa and render again."
            : "Rig render complete. Flow and pressure readings are shown beside the WAV.", clipped);
        } else if (mechanics) {
          showResult((mechanics.kind === "reed" ? "Reed" : "Flue") + " render complete. Inspect the mechanical trace below or keep trace A to compare another breath.");
        } else if (submittedRenderer === "lip") {
          const clipped = native.receipt?.clippedSamples;
          showResult(clipped ? `Brass WAV clipped on ${clipped} samples. Increase full_scale_pa and render again.`
            : native.lipWindows ? "Brass render complete. Inspect the mouthpiece pressure and lip gap below."
            : "Brass render complete. This renderer returned audio without lip measurements.", Boolean(clipped));
        } else showResult(`Render complete${native.receipt ? ` at ${native.receipt.sampleRateHz.toLocaleString()} Hz` : ""}. Listen or keep this result as reference A to compare a gesture, material or atmosphere change below.`);
      } catch (error) {
        if (rendering !== controller) return;
        showResult(controller.signal.aborted
          ? timedOut ? "The render timed out. Check the local renderer before trying again." : "Render cancelled."
          : message(error), !controller.signal.aborted || timedOut);
      } finally {
        window.clearTimeout(timeout);
        if (rendering === controller) {
          rendering = null;
          controls();
        }
      }
    })();
  });
  cancel.addEventListener("click", () => {
    rendering?.abort();
    showResult("Cancelling render…");
  });
  audio.addEventListener("error", () => {
    if (previewUrl) showResult("This browser cannot play the returned native WAV. Its original download is still available. For a supported high-rate source, select native decimation and render again.", true);
  });
  check.addEventListener("click", () => void checkConnection());
  source.addEventListener("input", edited);
  open.addEventListener("click", () => file.click());
  const loadExample = async (example: typeof EXAMPLES[number]): Promise<void> => {
    if (rendering || loadingFile || editingAttachment || atmosphere.hasDraft() || gestures.hasDraft()) return;
    const previousStarter = canonical.hidden ? "" : selectedExample.name;
    loadingFile = true; controls();
    showResult("Loading the original performance and its physical sources…");
    try {
      const description = typeof example.source === "function" ? await example.source() : example.source;
      const inputs = materialStarters[example.name];
      let experiment;
      if (example.renderer === "voice") {
        experiment = await prepareNativeVoiceExperiment(description, readGasSource);
      } else if (inputs) {
        experiment = await prepareNativeTextExperiment(description, inputs.sources, {
          renderer: example.renderer as NativeRenderer, decimate: example.decimate,
          materialManifests: inputs.materialManifests, stringProfiles: inputs.stringProfiles,
        }, async path => {
          const read = starterSourceFiles[`../../../${path}`];
          if (!read) throw new Error(`Original starter source is unavailable: ${path}`);
          return read();
        });
      } else {
        experiment = {attachments: [], materialManifests: undefined, stringProfiles: undefined, gasSources: undefined};
      }
      const nextAttachments = await Promise.all(experiment.attachments.map(async attached => {
        const digest = await crypto.subtle.digest("SHA-256", new Uint8Array(attached.bytes));
        const sha256 = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, "0")).join("");
        return {...attached, sha256};
      }));
      // Publish the model only after all original sources, paths and bindings
      // have loaded. A failed chunk keeps the user's current experiment intact.
      selectedExample = example;
      source.value = description; loadedSource = description; loadedEditorValue = source.value;
      sourceName = example.name.split("/").pop()!;
      renderer.value = example.renderer; starter.value = example.name;
      introduction.textContent = example.intro; sourceHelp.textContent = example.help;
      canonical.href = exampleUrl(example.canonicalPath ?? example.name); canonical.hidden = false;
      attachments = nextAttachments;
      decimate.checked = example.decimate;
      materials.load(experiment.materialManifests);
      profiles.reset(); finiteGasString.reset();
      drawAttachments();
      gas.load(experiment.gasSources);
      profiles.load(experiment.stringProfiles);
      edited();
      await checkConnection();
      if (experiment.gasSources) {
        showResult(`${attachments.length} original gas files loaded for ${experiment.gasSources.components.length} species. Edit a gesture or atmosphere, then render with the native material compiler configured.`);
      } else {
        showResult(inputs
          ? `${attachments.length} original source files loaded with their material compilation and profile bindings. Edit a table, atmosphere or gesture, then render with the native material compiler configured.`
          : "Example loaded. Edit the source or render it.");
      }
    } catch (error) {
      starter.value = previousStarter;
      showResult(`Example was not loaded: ${message(error)} Your current sources are unchanged.`, true);
    } finally { loadingFile = false; controls(); }
  };
  reset.addEventListener("click", () => { void loadExample(selectedExample); });
  starter.addEventListener("change", () => {
    if (rendering || loadingFile) return;
    const selected = EXAMPLES.find((example) => example.name === starter.value);
    if (!selected) return;
    void loadExample(selected);
  });
  renderer.addEventListener("change", () => {
    if (["finite-gas-string", "lip", "voice", "voice-rig", "plate"].includes(selectedRenderer())) decimate.checked = false;
    edited(); void checkConnection();
  });
  const refreshSourcePaths = (): void => {
    const originalPaths = attachments.map(file => file.path);
    materials.setAttachments(originalPaths);
    const sourcePaths = [...originalPaths, ...materials.packPaths()];
    gas.setAttachments(sourcePaths);
    profiles.setAttachments(sourcePaths);
    finiteGasString.setAttachments(sourcePaths);
  };
  const drawAttachments = (): void => {
    attachmentInfo.textContent = attachments.length
      ? `${attachments.length} source files · ${attachments.reduce((sum, file) => sum + file.bytes.byteLength, 0).toLocaleString()} bytes. Paths must match the performance exactly.`
      : "Attach the original material packs or artifacts referenced by your performance. Keep their source paths; edit a path below when the description uses a subdirectory.";
    attachmentList.replaceChildren();
    refreshSourcePaths();
    for (const attached of attachments) {
      const path = el("input", { type: "text", value: attached.path, spellcheck: "false",
        "aria-label": `Source path for ${attached.path}` });
      path.addEventListener("input", () => {
        attached.path = path.value; refreshSourcePaths(); edited();
      });
      const editText = el("button", {type:"button", class:"btn"}, "Edit text…");
      editText.addEventListener("click", () => {
        if (rendering || loadingFile || editingAttachment) return;
        try {
          const text = editableAttachmentText(attached.bytes);
          attachmentSource.value = text;
          loadedAttachmentSource = text; loadedAttachmentEditorValue = attachmentSource.value;
          attachmentAtmosphere.refresh(text);
          attachmentAtmosphere.element.hidden = !attachmentAtmosphere.hasRegions();
          editingAttachment = attached;
          attachmentEditorTitle.textContent = `Editing ${attached.path}`;
          attachmentEditor.hidden = false;
          controls(); attachmentSource.focus();
          showResult("Apply or cancel the attached-source edit before rendering or saving.");
        } catch (error) { showResult(message(error), true); }
      });
      const replace = el("button", {type:"button", class:"btn"}, "Replace…");
      replace.addEventListener("click", () => {
        if (rendering || loadingFile) return;
        replacing = attached; replacementFile.click();
      });
      const remove = el("button", { type: "button", class: "btn" }, "Remove");
      remove.addEventListener("click", () => {
        attachments = attachments.filter(file => file !== attached);
        drawAttachments(); edited();
      });
      attachmentList.append(el("div", { class: "nw-attachment" }, path,
        el("span", { class: "small muted", title: `SHA-256 ${attached.sha256}` },
          `${attached.bytes.byteLength.toLocaleString()} bytes · ${attached.sha256.slice(0, 12)}…`), editText, replace, remove));
    }
    controls();
  };
  addGasSource.addEventListener("click", () => {
    if (rendering || loadingFile || editingAttachment || atmosphere.hasDraft() || gestures.hasDraft()) return;
    const id = gasSourceChoice.value;
    const entry = NATIVE_GAS_LIBRARY.find(item => item.id === id);
    if (!entry) return;
    let bindings: NativeMaterialManifest[] | undefined;
    try { bindings = materials.read(); }
    catch (error) { showResult(message(error), true); return; }
    loadingFile = true; controls();
    showResult(`Loading original ${entry.label} material sources…`);
    void loadNativeGasSource(id, readGasSource).then(async added => {
      const merged = mergeNativeGasSource(attachments, bindings, added, status?.maximumAttachments);
      const nextAttachments = await Promise.all(merged.attachments.map(async file => {
        const previous = attachments.find(item => item === file);
        if (previous) return previous;
        const digest = await crypto.subtle.digest("SHA-256", new Uint8Array(file.bytes));
        const sha256 = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, "0")).join("");
        return {...file, sha256};
      }));
      // Publish all original files and bindings together. A missing chunk,
      // conflicting source, or exceeded budget leaves the current model intact.
      attachments = nextAttachments;
      materials.load(merged.materialManifests);
      drawAttachments();
      gas.addSource(added.component);
      edited();
      showResult(`${entry.label} sources added. Use the exact species ID ${entry.species} in your thermochemical gas records. Choose the phase policy and water identity, then render with the native material compiler configured.`);
    }).catch(error => {
      showResult(`Gas sources were not added: ${message(error)} Your current sources are unchanged.`, true);
    }).finally(() => { loadingFile = false; controls(); });
  });
  const replaceAttachedSource = async (target: Attached, bytes: Uint8Array): Promise<void> => {
    const maximumFile = Math.min(8 * 1024 * 1024, status?.maximumAttachmentFileBytes ?? 8 * 1024 * 1024);
    const maximumTotal = Math.min(32 * 1024 * 1024, status?.maximumAttachmentBytes ?? 32 * 1024 * 1024);
    const otherBytes = attachments.reduce((sum, file) => sum + (file === target ? 0 : file.bytes.byteLength), 0);
    if (!bytes.length || bytes.length > maximumFile || otherBytes + bytes.length > maximumTotal)
      throw new Error("Replacement exceeds the source-file limit. The original source remains attached.");
    const digest = await crypto.subtle.digest("SHA-256", new Uint8Array(bytes));
    const sha256 = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, "0")).join("");
    const index = attachments.indexOf(target);
    if (index === -1) throw new Error("The source is no longer attached.");
    // Publish bytes and identity together; paths, associations and prior audio stay intact.
    attachments[index] = {path:target.path, bytes, sha256};
    drawAttachments(); edited();
  };
  const closeAttachmentEditor = (): void => {
    editingAttachment = null;
    loadedAttachmentSource = ""; loadedAttachmentEditorValue = "";
    attachmentSource.value = "";
    attachmentAtmosphere.refresh("");
    attachmentEditor.hidden = true;
    controls();
  };
  attachmentSource.addEventListener("input", () => {
    attachmentAtmosphere.refresh(currentAttachmentSource());
    attachmentAtmosphere.element.hidden = !attachmentAtmosphere.hasRegions();
    controls();
  });
  cancelAttachment.addEventListener("click", () => {
    if (rendering || loadingFile) return;
    closeAttachmentEditor();
    showResult("Edit cancelled. The original attached source is unchanged.");
  });
  applyAttachment.addEventListener("click", () => {
    const target = editingAttachment;
    if (!target || rendering || loadingFile || attachmentAtmosphere.hasDraft()) return;
    let bytes: Uint8Array;
    try {
      bytes = editedAttachmentBytes(target.bytes, currentAttachmentSource());
    }
    catch (error) { showResult(message(error), true); return; }
    if (bytes === target.bytes) {
      closeAttachmentEditor();
      showResult("No source change. The original bytes and line endings are retained.");
      return;
    }
    loadingFile = true; controls();
    void replaceAttachedSource(target, bytes).then(() => {
      closeAttachmentEditor();
      showResult(`Updated ${target.path}. Render again to hear the new physical configuration; reference A is unchanged.`);
    }).catch(error => {
      showResult(`Edit was not applied: ${message(error)}`, true);
    }).finally(() => { loadingFile = false; controls(); });
  });
  decimate.addEventListener("change", edited);
  attach.addEventListener("click", () => attachmentFile.click());
  openExperiment.addEventListener("click", () => experimentFile.click());
  saveExperiment.addEventListener("click", () => {
    if (rendering || loadingFile) return;
    try {
      const packet = serializeNativeExperiment(currentSource(), attachments, {
        renderer:selectedRenderer(), decimate:decimate.checked, gasSources:gas.read(),
        materialManifests:materials.read(),
        stringProfiles:selectedRenderer() === "strings" ? profiles.read() : undefined,
        coatingStrainGuard:selectedRenderer() === "strings" ? profiles.readCoatingStrainGuard() : undefined,
        finiteGasString:selectedRenderer() === "finite-gas-string" ? finiteGasString.read() : undefined,
      });
      // Use the service's same envelope checks before saving an unusable packet.
      // Native physics admission remains at render time.
      validateInput(new TextEncoder().encode(packet), true);
      const url = URL.createObjectURL(new Blob([packet], {type:"application/json"}));
      const link = el("a", {href:url, download:sourceName.replace(/(?:\.native)?\.json$|\.(?:performance|material-strings|string)$/, "") + ".native.json"});
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      showResult("Experiment saved with the original performance, source files, material bindings, profiles and gas associations. Open it to continue this material comparison.");
    } catch (error) { showResult(message(error), true); }
  });
  experimentFile.addEventListener("change", () => {
    const selected = experimentFile.files?.[0];
    experimentFile.value = "";
    if (!selected || rendering || loadingFile) return;
    if (selected.size > MAX_REQUEST_BYTES) {
      showResult(`Choose an experiment no larger than ${MAX_REQUEST_BYTES.toLocaleString()} bytes.`, true);
      return;
    }
    loadingFile = true; controls();
    void selected.arrayBuffer().then(async buffer => {
      const experiment = validateInput(new Uint8Array(buffer), true);
      const text = new TextDecoder("utf-8", {fatal:true, ignoreBOM:true}).decode(experiment.source);
      const nextAttachments = await Promise.all(experiment.attachments.map(async attached => {
        const digest = await crypto.subtle.digest("SHA-256", new Uint8Array(attached.bytes));
        const sha256 = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, "0")).join("");
        return {...attached, sha256};
      }));
      // Commit the complete imported experiment only after every byte and
      // association was admitted. A bad file leaves the current model intact.
      attachments = nextAttachments;
      materials.load(experiment.materialManifests);
      source.value = text; loadedSource = text; loadedEditorValue = source.value;
      sourceName = selected.name;
      renderer.value = experiment.renderer ?? "wind";
      decimate.checked = experiment.decimate;
      drawAttachments();
      gas.load(experiment.gasSources);
      profiles.load(experiment.stringProfiles, experiment.coatingStrainGuard);
      finiteGasString.load(experiment.finiteGasString);
      starter.value = ""; canonical.hidden = true;
      introduction.textContent = `Loaded ${selected.name}: the complete performance and ${attachments.length} original source files.`;
      sourceHelp.textContent = "This experiment keeps its original performer, mechanical clock, pressure scale, material paths, specimen profiles and gas-source associations. Replace an attached source or edit the performance to run another physical configuration.";
      edited();
      await checkConnection();
      showResult("Experiment loaded. Render to hear it; earlier comparison audio is unchanged.");
    }).catch(error => {
      showResult(`Experiment was not loaded: ${message(error)} Your current sources are unchanged.`, true);
    }).finally(() => { loadingFile = false; controls(); });
  });
  attachmentFile.addEventListener("change", () => {
    const selected = Array.from(attachmentFile.files ?? []);
    attachmentFile.value = "";
    if (!selected.length || rendering || loadingFile) return;
    const maxFiles = Math.min(MAX_ATTACHMENTS, status?.maximumAttachments ?? MAX_ATTACHMENTS);
    const maxFileBytes = Math.min(8 * 1024 * 1024, status?.maximumAttachmentFileBytes ?? 8 * 1024 * 1024);
    const maxBytes = Math.min(32 * 1024 * 1024, status?.maximumAttachmentBytes ?? 32 * 1024 * 1024);
    const total = attachments.reduce((sum, file) => sum + file.bytes.byteLength, 0)
      + selected.reduce((sum, file) => sum + file.size, 0);
    if (attachments.length + selected.length + materials.packPaths().length > maxFiles || total > maxBytes
        || selected.some(file => !file.size || file.size > maxFileBytes)) {
      showResult(`Choose at most ${maxFiles} nonempty files, ${maxFileBytes.toLocaleString()} bytes per file and ${maxBytes.toLocaleString()} bytes combined.`, true);
      return;
    }
    loadingFile = true; controls();
    void Promise.all(selected.map(async file => {
      const buffer = await file.arrayBuffer();
      const digest = await crypto.subtle.digest("SHA-256", buffer);
      const sha256 = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, "0")).join("");
      return {path:file.name, bytes:new Uint8Array(buffer), sha256};
    })).then(added => {
      attachments.push(...added);
      drawAttachments(); edited();
      showResult("Source files attached. Check that each path matches the performance, then render.");
    }).catch(() => {
      showResult("Source files could not be read. Your previous attachments are unchanged.", true);
    }).finally(() => { loadingFile = false; controls(); });
  });
  replacementFile.addEventListener("change", () => {
    const selected = replacementFile.files?.[0], target = replacing;
    replacementFile.value = ""; replacing = null;
    if (!selected || !target || !attachments.includes(target) || rendering || loadingFile) return;
    const maximumFile = Math.min(8 * 1024 * 1024, status?.maximumAttachmentFileBytes ?? 8 * 1024 * 1024);
    const maximumTotal = Math.min(32 * 1024 * 1024, status?.maximumAttachmentBytes ?? 32 * 1024 * 1024);
    const otherBytes = attachments.reduce((sum, file) => sum + (file === target ? 0 : file.bytes.byteLength), 0);
    if (!selected.size || selected.size > maximumFile || otherBytes + selected.size > maximumTotal) {
      showResult("Replacement exceeds the source-file limit. The original material remains attached.", true);
      return;
    }
    loadingFile = true; controls();
    void selected.arrayBuffer().then(buffer => replaceAttachedSource(target, new Uint8Array(buffer)))
      .then(() => showResult(`Replaced ${target.path}. Render again to hear the new source; reference A is unchanged.`))
      .catch(error => showResult(`The replacement was not applied: ${message(error)}`, true))
      .finally(() => { loadingFile = false; controls(); });
  });
  file.addEventListener("change", () => {
    const selected = file.files?.[0];
    file.value = "";
    if (!selected || rendering || loadingFile) return;
    const limit = Math.min(LOCAL_FILE_LIMIT, status?.maximumSourceBytes ?? LOCAL_FILE_LIMIT);
    if (selected.size > limit) {
      showResult(`Choose a performance file no larger than ${limit.toLocaleString()} bytes.`, true);
      return;
    }
    loadingFile = true;
    controls();
    void selected.arrayBuffer().then(async (bytes) => {
      const text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes);
      const detected = performanceRenderer(text);
      const switching = detected !== undefined && detected !== selectedRenderer();
      if (switching) {
        if (attachments.length && !window.confirm(`Open ${selected.name} with a different renderer? This replaces the current performance and clears its ${attachments.length} attached files and bindings from the editor. Cancel to keep the current experiment.`)) return;
        renderer.value = detected;
        decimate.checked = false;
        attachments = [];
        materials.load(undefined);
        profiles.reset(); finiteGasString.reset();
        drawAttachments();
        gas.load(undefined);
      }
      source.value = text;
      loadedSource = text;
      loadedEditorValue = source.value;
      sourceName = selected.name;
      starter.value = ""; canonical.hidden = true;
      introduction.textContent = `Loaded performance: ${selected.name}. ` + (switching
        ? "The renderer was selected from the file. Attach any required physical sources."
        : "Existing source attachments and profile choices are retained.");
      sourceHelp.textContent = detected
        ? "The original performance is ready to edit. Check its clock, gas and material sources before rendering."
        : "Unrecognized performance header. Check the source and select the matching renderer before rendering.";
      edited();
      if (switching) await checkConnection();
      else showResult(detected ? "Performance loaded. Edit the source or render it." : sourceHelp.textContent, !detected);
    }).catch(() => {
      showResult("This performance could not be read as UTF-8 text. Your previous source is still in the editor.", true);
    }).finally(() => {
      loadingFile = false;
      controls();
    });
  });
  window.addEventListener("pagehide", () => {
    checking?.abort();
    rendering?.abort();
    clearPreview();
    comparison.dispose();
  });
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) void checkConnection();
  });

  const panel = el("section", { class: "panel nw-panel", "aria-labelledby": "native-wind-title" },
    el("div", { class: "panel-head" },
      el("div", {}, el("h3", { id: "native-wind-title" }, "Render a material-driven performance"),
        el("p", { class: "small muted" }, "Edit the source, run the native physics, and listen to your result.")),
      connection),
    el("div", {class: "nw-source-head"}, el("label", {for: "native-performance-renderer"}, "Physical performer"), renderer),
    el("div", { class: "nw-source-head" }, el("label", { for: "native-wind-starter" }, "Starter performance"), starter),
    introduction,
    el("details", { class: "nw-help small" },
      el("summary", {}, "About the source and local renderer"),
      sourceHelp,
      el("p", {}, "Wind and material-string descriptions use their original native loaders. Attach the exact material packs and artifacts named by the source, including subdirectory paths. Changing a pack changes its physical properties; missing data and unsupported states remain native refusals. Keep the same declared pressure scale when comparing renders."),
      el("p", {}, "Material strings retain their authored output clock, including 44.1, 96, 192 and 384 kHz when admitted by the native solver. Leave native decimation unchecked to keep those original samples. For supported integer multiples above 48 kHz, native decimation filters the accepted pressure to 48 kHz while the mechanics keep their original timestep. Downloads and pressure measurements preserve the returned clock; browser playback support may differ."),
      el("p", {}, "Rendering uses the local music_render, voice_rig, material_strings or finite_gas_string executable. The heated string performer evolves its material and finite atmosphere together and returns synchronized CSV observations with the WAV. The hosted review page can show and edit the source. Audio is available through the local renderer server. Wind and material-string decimation retains the original mechanics. Heated strings require a declared 48 kHz clock."),
      el("p", {}, "Choose a steady trombone, trumpet, horn or tuba study, or open a native brass performance with your own gestures. Brass keeps the declared output rate. Voice uses 48 kHz with authored mechanics substeps, and voice flow rigs keep their original clocks."),
      el("p", {}, "Open experiment loads a complete native source packet, including its original material files, manifest bindings, gas associations and specimen profiles. Save experiment keeps the current configuration in that same format; neither action renders sound. The material-string launcher can prepare these packets directly from a physical assembly."),
      el("p", {}, canonical,
        " · ", el("a", {href: "https://github.com/Dicklesworthstone/frankensim/tree/main/crates/fs-couple/examples/material_strings", target: "_blank", rel: "noopener"}, "String source-pack instructions"),
        " · ", el("a", {href: "https://github.com/Dicklesworthstone/frankensim/blob/main/crates/fs-couple/examples/material_strings/MEASURED_STRINGS.md", target: "_blank", rel: "noopener"}, "Measured string source recipe"),
        " · ", el("a", {href: "https://github.com/Dicklesworthstone/frankensim/tree/main/crates/fs-couple/examples/finite_gas_string", target: "_blank", rel: "noopener"}, "Heated string source-pack instructions"),
        " · ", el("a", { href: "https://github.com/Dicklesworthstone/frankensim/tree/main/apps/instrument-lab#native-wind-and-string-renderer", target: "_blank", rel: "noopener" }, "Local renderer setup"))),
    atmosphere.element, tractInputs, gestures.element, passive,
    el("div", { class: "nw-source-head" }, el("label", { for: "native-wind-source" }, "Performance source"),
      sourceInfo),
    source, attachmentPanel, attachmentEditor, materials.element, profiles.element, finiteGasString.element, gasLibrary, gas.element, decimation,
    folds.controls, lips.controls, windTrace.controls,
    el("div", { class: "btn-row nw-actions" }, render, cancel, openExperiment, saveExperiment, open, attach, reset, check,
      file, experimentFile, attachmentFile, replacementFile),
    result, playback, folds.view, lips.view, windTrace.view, comparison.element);
  drawAttachments();
  edited();
  void checkConnection();
  return panel;
}
