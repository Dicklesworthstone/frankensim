#!/usr/bin/env python3
"""Write the project files of the blind heat-sink prediction (frankensim-rc-1109-root-3gc12.29.10).

Usage: gen_fsim.py OUTDIR CARD_HASH CARD_STATE STL_HASH_RF7 STL_HASH_PF7
Writes one .fsim per case and variant, and variants.json describing each. Every number a variant changes
is a declared assumption of the predictor, fixed before any result was seen.

Flow model. The channel flow Q = U_hotwire * probe * 0.002 m2 enters FrankenSim's flow network through a
steep declared curve (100 kPa at no flow, zero pressure at Q), so the network takes Q almost exactly (the
network's own pressure is a few Pa). Inside, the flow splits between the fin passage (the vent) and the
open bypass (the airflow leakage) by FrankenSim's sharp-edged orifice law, which divides it in proportion
to the declared areas. With the real free areas the passage takes 57 % (plate fins) or 39 % (pins): an
upper bound, because the passage also has wall friction that the bypass lacks. A parallel-path estimate
with apparent laminar friction for the plate passage (fRe about 57 at L+ = 0.004) and Zukauskas in-line
pressure loss for the pin bank puts it near 30 % and 15 %. The nominal run takes the middle of each range
by declaring an effective bypass area; the two ends are separate runs.
"""
import json
import os
import sys

CH_AREA = 0.002  # m2, 50 x 40 mm channel
BYPASS = 0.000632  # m2, 2 x (7 x 40) mm side gaps + 36 x 2 mm above the fins
CASES = {
    'rf7': dict(name='RF-7 plate fins', stl='rf7.stl', u=3.7, vent=834.6666666666666e-6,
                dh=6.678270634475014e-3, length=0.036, card='convection.circular-duct-hausen-developing',
                low_share=0.30),
    'pf7': dict(name='PF-7 in-line pins', stl='pf7.stl', u=3.3, vent=404.17658679674366e-6,
                dh=3.6233962902378054e-3, length=0.036, card='convection.churchill-bernstein-cylinder',
                low_share=0.15),
}
POWER_W = 24.35  # middle of the specified 24.0-24.7 W
INLET_K = 294.65  # specified laboratory air, about 21.5 C
PROBE = (0.85, 0.925, 1.0)  # bulk mean over hot-wire reading: low, nominal, high (spec assumption 6)
HOTWIRE = 0.26  # m/s, manufacturer accuracy
K_REL = 25.0 / 145.0  # card k = 145 +- 25 W/(m K)


def leak_for_share(vent, share):
    return vent * (1.0 - share) / share


def project(case, c, flow, leak, card_hash, card_state, stl_hash, fidelity, label):
    s = (f'(fsim-project :version 8 (metadata :name "blind-heatsink-{case}-{label}" :created "2026-12-23" '
         f':context-of-use "blind prediction of a published experiment before its results are read" '
         f':intended-decision "predict the measured thermal resistance with an interval" '
         f':decision-gate "scoping-estimate" :consequence "advisory") '
         f'(versions :schema 8 :constellation "0000000000000000000000000000000000000000000000000000000000000000" '
         f':workspace "1111111111111111111111111111111111111111") (seeds :root 0x7) '
         f'(budgets :solve-time 900.0s :memory-bytes 4294967296 :accuracy-rel 0.01) '
         f'(capabilities "thermal.conduction-solve") (units :storage "si-base" :display "engineering") '
         f'(geometry (artifact :role "heatsink" :format "stl" :source-hash "{stl_hash}" :parser "0.0.1" '
         f':surface-offset-m 0.0001 :offset-basis "assumed-casting-tolerance" '
         f':offset-source "predictor assumption: +-0.1 mm per surface for wax-pattern and casting tolerances; not measured")) '
         f'(assignments '
         f'(assign :artifact "heatsink" :target "metal" :length-unit "m" :selector (half-space :normal (vec3 1.0 0.0 0.0) :offset 1.0 :side at-most :tolerance 0.0) :allow-overlap true) '
         f'(assign :artifact "heatsink" :target "heater" :length-unit "m" :selector (box :min (vec3 0.085 -0.025 -0.003) :max (vec3 0.135 0.025 -0.003) :tolerance 1e-6) :allow-overlap true) '
         f'(assign :artifact "heatsink" :target "edge-upstream" :length-unit "m" :selector (box :min (vec3 0.085 -0.025 -0.003) :max (vec3 0.085 0.025 0.0) :tolerance 1e-6) :allow-overlap true) '
         f'(assign :artifact "heatsink" :target "edge-downstream" :length-unit "m" :selector (box :min (vec3 0.135 -0.025 -0.003) :max (vec3 0.135 0.025 0.0) :tolerance 1e-6) :allow-overlap true) '
         f'(assign :artifact "heatsink" :target "edge-right" :length-unit "m" :selector (box :min (vec3 0.085 -0.025 -0.003) :max (vec3 0.135 -0.025 0.0) :tolerance 1e-6) :allow-overlap true) '
         f'(assign :artifact "heatsink" :target "edge-left" :length-unit "m" :selector (box :min (vec3 0.085 0.025 -0.003) :max (vec3 0.135 0.025 0.0) :tolerance 1e-6) :allow-overlap true)) '
         f'(assembly (assembly-decl :name "assembly" :display "Assembly") (part :parent "assembly" :name "heatsink" :display "{c["name"]}") '
         f'(region :parent "heatsink" :name "metal" :display "Cast AlSi12 body") '
         f'(surface :parent "heatsink" :name "heater" :display "Base underside, heated through the sensor stack") '
         f'(surface :parent "heatsink" :name "edge-upstream" :display "Base edge in the insulated floor") '
         f'(surface :parent "heatsink" :name "edge-downstream" :display "Base edge in the insulated floor") '
         f'(surface :parent "heatsink" :name "edge-right" :display "Base edge in the insulated floor") '
         f'(surface :parent "heatsink" :name "edge-left" :display "Base edge in the insulated floor")) '
         f'(materials (binding :region "metal" :card "{card_hash}" :state "{card_state}" :temp-lo 273.15K :temp-hi 373.15K '
         f':source "blind-heatsink-prediction" :conductivity-tolerance-rel {K_REL!r} :tolerance-basis "predictor-assumption" '
         f':tolerance-source "120-170 W/(m K): filler-wire guide value 150-170 at 20 C, lowered for possible casting porosity")) '
         f'(interface-cards) (power (dissipation :region "heater" :watts {POWER_W!r}kg·m^2·s^-3 :duty 1.0)) '
         f'(cooling (fans) (vents (vent :region "metal" :area {c["vent"]!r}m^2)) (leakage :watts 0.0kg·m^2·s^-3) '
         f'(airflow-leakage :area {leak!r}m^2) '
         f'(fan-system :banks (banks (bank :id "channel" :count 1 :arrangement "series" :speed-ratio 1.0 :speed-domain-lo 0.5 :speed-domain-hi 2.0 '
         f':curve (curve :pressure-tolerance-rel 0.01 :tolerance-basis "engineering" '
         f':source "steep stand-in for the measured channel flow: 100 kPa at no flow, zero pressure at the measured flow; not a fan curve" '
         f':source-id "blind-heatsink-imposed-flow-v1" :min-flow 1e-5m^3·s^-1 '
         f':points (points (point :flow 0.0m^3·s^-1 :static-pressure 100000.0kg·m^-1·s^-2) '
         f'(point :flow {flow!r}m^3·s^-1 :static-pressure 0.0kg·m^-1·s^-2))))) :topology (topology single)) '
         f'(conduction :adiabatic-remainder false :regions (regions (region :name "metal" :seed (vec3 0.11m 0.0m -0.0015m))) '
         f':boundaries (boundaries '
         f'(heat-flux :target "edge-upstream" :outward-flux 0.0kg·s^-3) (heat-flux :target "edge-downstream" :outward-flux 0.0kg·s^-3) '
         f'(heat-flux :target "edge-right" :outward-flux 0.0kg·s^-3) (heat-flux :target "edge-left" :outward-flux 0.0kg·s^-3) '
         f'(airflow-convection :target "metal" :branch "metal" :order 0 :inlet-temperature {INLET_K!r}K '
         f':hydraulic-diameter {c["dh"]!r}m :flow-area {c["vent"]!r}m^2 :channel-length {c["length"]!r}m :correlation "{c["card"]}")))) '
         f'(envelope :ambient-lo 293.15K :ambient-hi 297.15K :pressure 101325.0kg·m^-1·s^-2) '
         f'(requirements (t-limit :qoi "temperature-max" :class "surface" :region "metal" :direction "at-most" :limit 373.15K :margin 5.0K '
         f':source-kind "user-declaration" :source-document "blind-heatsink-prediction-harness" :source-version "1" :source-locator "not a design limit; the stage needs one" '
         f':safety-factor 1.0 :safety-source-kind "user-declaration" :safety-source-document "blind-heatsink-prediction-harness" :safety-source-version "1" '
         f':safety-source-locator "factor" :severity "reliability-derating")) '
         f'(solver :fidelity "{fidelity}" :tolerance-rel 1e-6) (outputs (qoi :name "temperature-max" :kind "scalar")))')  # canonical bytes end without a newline
    return s


def main():
    out, card_hash, card_state, h_rf7, h_pf7 = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    hashes = {'rf7': h_rf7, 'pf7': h_pf7}
    variants = {}
    for case, c in CASES.items():
        top = c['vent'] / (c['vent'] + BYPASS)
        mid = (top + c['low_share']) / 2
        q = lambda probe, du=0.0: (c['u'] + du) * probe * CH_AREA
        rows = {
            'nominal': (q(PROBE[1]), leak_for_share(c['vent'], mid), 'auto'),
            'ladder': (q(PROBE[1]), leak_for_share(c['vent'], mid), 'ladder'),
            'flow-low': (q(PROBE[0], -HOTWIRE), leak_for_share(c['vent'], mid), 'auto'),
            'flow-high': (q(PROBE[2], HOTWIRE), leak_for_share(c['vent'], mid), 'auto'),
            'share-low': (q(PROBE[1]), leak_for_share(c['vent'], c['low_share']), 'auto'),
            'share-high': (q(PROBE[1]), BYPASS, 'auto'),
        }
        for label, (flow, leak, fidelity) in rows.items():
            name = f'{case}-{label}.fsim'
            with open(os.path.join(out, name), 'w', encoding='utf-8') as f:
                f.write(project(case, c, flow, leak, card_hash, card_state, hashes[case], fidelity, label))
            variants[name] = {'case': case, 'stl': c['stl'], 'channel_flow_m3_s': flow, 'leak_area_m2': leak,
                              'passage_share': c['vent'] / (c['vent'] + leak), 'fidelity': fidelity,
                              'power_w': POWER_W, 'inlet_k': INLET_K}
    with open(os.path.join(out, 'variants.json'), 'w', encoding='utf-8') as f:
        json.dump(variants, f, indent=2, sort_keys=True)
        f.write('\n')
    for k, v in variants.items():
        print(k, json.dumps(v))


if __name__ == '__main__':
    main()
