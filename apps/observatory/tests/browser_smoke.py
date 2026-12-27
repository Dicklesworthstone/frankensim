"""Optional real-Chromium interaction smoke test. Requires Python Playwright.

--assembly-wasm uses the loopback server and a real Rust assembly worker.
--assembly-native uses the loopback server and the native frankensim CLI.
Other API responses below are synthetic test doubles.
Normal mode exercises served assets; --in-memory loads identical assets with only
module/stylesheet URLs rewritten when browser navigation is prohibited by the test host.
That mode does not establish browser/HTTP/CSP integration or persistent storage.
The Node server tests separately exercise real loopback HTTP and child processes.
"""
import argparse
import base64
import copy
import json
import math
import os
import re
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
args = argparse.ArgumentParser(description=__doc__)
args.add_argument('--url', default='http://127.0.0.1:7070')
args.add_argument('--in-memory', action='store_true')
args.add_argument('--assembly-wasm', action='store_true', help='Run the real .fsim round trip')
args.add_argument('--assembly-native', action='store_true', help='Compare real stationary .fsim reports')
args.add_argument('--system-native', action='store_true', help='Run an edited system example through the native CLI')
args.add_argument('--browser', default=os.environ.get('CHROMIUM_PATH'))
args.add_argument('--screenshots', type=Path)
options = args.parse_args()
times = [i / 16000 for i in range(800)]
fixture = {'schema': 'frankensim.observatory/v1', 'title': 'UI test fixture · not native physics',
    'source': {'model': 'Browser integration fixture', 'material': 'Synthetic test values only',
        'notes': ['This input tests the viewer. It is not a Rust solver result.']},
    'inputs': {'voltage': .2, 'duration': .1, 'resistivity': 2, 'support': 'strain', 'strain': .0001, 'limit': .01},
    'section': {'kind': 'concentric-section', 'length_m': .65, 'radii_m': [.00025, .0005],
        'cold_temperature_k': [300, 300], 'hot_temperature_k': [307.3, 302.9], 'hot_stress_pa': [-4e6, 1.8e7]},
    'metrics': {'cold_tension_n': 15.7, 'hot_tension_n': 9.8, 'cold_axial_n': 157000, 'hot_axial_n': 153000,
        'stored_heat_j': .53, 'electrical_energy_j': .530000001, 'thermal_residual_j': 1e-9},
    'traces': {'time_s': times, 'series': [{'label': name, 'unit': 'Pa',
        'values': [.002 * math.sin(2 * math.pi * frequency * t) * math.exp(-t * 18) for t in times]}
        for name, frequency in [('Cold pressure', 330), ('Heated pressure', 270)]]}}

def module(path):
    text = path.read_text()
    for name in re.findall(r"from\s+['\"]\./([^'\"]+)['\"]", text):
        text = text.replace("'./" + name + "'", repr(module(path.parent / name)))
    stylesheet = {'mesh-ui.mjs': 'mesh.css', 'analysis-ui.mjs': 'analysis.css'}.get(path.name)
    if stylesheet:
        css = base64.b64encode((ROOT / stylesheet).read_bytes()).decode()
        text = re.sub(r"link\.href\s*=\s*['\"]/" + re.escape(stylesheet) + r"['\"]",
            lambda _: "link.href='data:text/css;base64," + css + "'", text)
    return 'data:text/javascript;base64,' + base64.b64encode(text.encode()).decode()

def assembly_round_trip(page):
    """G5. An edited source file must replay independently of the run library."""
    posts = []
    page.on('request', lambda r: posts.append(r.url) if r.method == 'POST' else None)
    page.goto(options.url)
    source = (ROOT.parents[1] / 'examples/assemblies/two_mass_chain.fsim').read_text()
    edited = source.replace('constant 10N', 'constant 20N')
    assert edited != source

    def download(button):
        with page.expect_download() as event:
            page.locator(button).click()
        return event.value.path().read_bytes()

    def solve():
        page.locator('#assembly-browser').click()
        expect(page.locator('#dialog')).not_to_be_visible(timeout=15000)
        expect(page.locator('#assembly-inspector')).to_be_visible()
        return json.loads(download('#export-json'))

    page.locator('#file-input').set_input_files({'name': 'renamed.fsim', 'mimeType': 'text/plain',
                                                  'buffer': source.encode()})
    expect(page.locator('#assembly-select')).to_have_value('two_mass_chain')
    editor = page.locator('#assembly-source')
    expect(editor).to_have_value(source)
    expect(page.locator('#assembly-inspector')).not_to_be_visible()
    editor.fill(edited)
    assert download('#assembly-save') == edited.encode()
    page.locator('#assembly-file').set_input_files({'name': 'unknown.fsim', 'mimeType': 'text/plain',
                                                   'buffer': b'(assembly "no_such_model")'})
    expect(page.locator('#assembly-notice')).to_contain_text('gallery assembly ID')
    page.locator('#assembly-file').set_input_files({'name': 'other.fsim', 'mimeType': 'text/plain',
                                                   'buffer': source.encode()})
    expect(page.locator('#assembly-notice')).to_contain_text('pending edits')
    expect(editor).to_have_value(edited)
    first = solve()
    assert first['assembly']['source'] == edited and first['assembly']['steps'] == 1000
    assert len(first['traces']['time_s']) == 1001
    assert max(first['traces']['series'][0]['values']) > 0
    ledger = first['assembly']['ledger_json'].encode()
    page.locator('#assembly-ledger summary').click()
    expect(page.locator('#assembly-energy dd')).to_have_count(6)
    assert download('#ledger-download') == ledger
    page.reload()
    expect(page.locator('#assembly-origin')).to_contain_text('Restored')
    expect(page.locator('#assembly-precision')).to_have_text('f64')
    expect(page.locator('#precision-edit')).to_be_hidden()
    expect(page.locator('#step-check')).to_be_hidden()
    expect(page.locator('#assembly-inputs')).not_to_be_visible()
    page.locator('#assembly-ledger summary').click()
    assert download('#ledger-download') == ledger
    saved = download('#assembly-download')
    assert saved == edited.encode()
    page.locator('#file-input').set_input_files({'name': 'invalid.fsim', 'mimeType': 'text/plain',
                                               'buffer': b'\xff'})
    expect(page.locator('#notification')).to_contain_text('UTF-8')
    assert json.loads(download('#export-json')) == first
    page = page.context.browser.new_page()
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.on('request', lambda r: posts.append(r.url) if r.method == 'POST' else None)
    page.goto(options.url)
    page.evaluate("""source => {
        const dataTransfer = new DataTransfer();
        dataTransfer.items.add(new File([source], 'copy.FSIM'));
        document.dispatchEvent(new DragEvent('drop', {dataTransfer}));
    }""", saved.decode())
    expect(page.locator('#assembly-source')).to_have_value(edited)
    again = solve()
    assert again['traces'] == first['traces'] and again['assembly'] == first['assembly']
    # Change the actual force at a sampled instant. Keep the original as a
    # pinned comparison, and replay the saved step without any viewer state.
    panel = page.locator('#assembly-inputs')
    expect(panel).to_be_visible()
    panel.locator('summary').click()
    expect(page.locator('#source-input option:checked')).to_contain_text('load')
    value = page.locator('#source-value')
    expect(value).to_have_value('20')
    page.locator('#source-review').click()
    expect(page.locator('#notification')).to_contain_text('different input')
    value.fill('-5')
    cursor = page.locator('#cursor')
    cursor.fill('1000')
    expect(page.locator('#source-review')).to_be_disabled()
    cursor.fill('500')
    expect(page.locator('#source-time')).to_contain_text('0.5 s')
    page.locator('#assembly-reopen').click()
    editor = page.locator('#assembly-source')
    expect(editor).to_be_enabled()
    editor.fill(edited + '; separate pending edit')
    page.locator('#close-dialog').click()
    page.locator('#source-review').click()
    expect(page.locator('#assembly-notice')).to_contain_text('pending edits')
    expect(editor).to_have_value(edited + '; separate pending edit')
    expect(page.locator('#baseline-label')).to_have_text('No baseline selected')
    page.locator('#close-dialog').click()
    page.locator('#assembly-solver summary').click()
    expect(page.locator('#assembly-rungs')).to_contain_text('outer · lumped')
    page.locator('#precision-review').click()
    expect(editor).to_have_value(edited + '; separate pending edit')
    expect(page.locator('#baseline-label')).to_have_text('No baseline selected')
    editor.fill(edited)
    page.locator('#close-dialog').click()
    page.locator('#source-review').click()
    changed = edited.replace('(constant 20N)', '(step :t 0.5s :before 20N :after -5N)')
    expect(page.locator('#assembly-source')).to_have_value(changed)
    assert download('#assembly-save') == changed.encode()
    variant = solve()
    assert 'load → -5 N' in variant['title']
    expect(page.locator('#baseline-label')).to_have_text(first['title'])
    expect(panel).not_to_be_visible()
    base_times, changed_times = first['traces']['time_s'], variant['traces']['time_s']
    assert changed_times[:501] == base_times[:501] and changed_times[500] == 0.5
    for a, b in zip(base_times[501:], changed_times[501:], strict=True):
        assert abs(a - b) <= math.ulp(a), (a, b)
    for original, branch in zip(first['traces']['series'], variant['traces']['series'], strict=True):
        assert branch['values'][:500] == original['values'][:500]
        # A scheduled event can cap the interval at the switch itself.
        at_switch = original['values'][500]
        assert abs(branch['values'][500] - at_switch) <= math.ulp(at_switch)
        assert branch['values'][-1] != original['values'][-1]
    saved_step = download('#assembly-download')
    assert saved_step == changed.encode()
    page = page.context.browser.new_page()
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.on('request', lambda r: posts.append(r.url) if r.method == 'POST' else None)
    page.goto(options.url)
    page.locator('#file-input').set_input_files({'name': 'reversal.fsim', 'mimeType': 'text/plain',
                                                  'buffer': saved_step})
    expect(page.locator('#assembly-source')).to_have_value(changed)
    replay = solve()
    assert replay['traces'] == variant['traces'] and replay['assembly'] == variant['assembly']
    prefixed = changed.replace(':horizon 1.0s :dt 0.001s :sample-rate 1000Hz',
                               ':sample-rate 1kHz :dt 1000us :horizon 1000ms')
    assert prefixed != changed
    page.locator('#assembly-reopen').click()
    expect(page.locator('#assembly-source')).to_be_enabled()
    page.locator('#assembly-source').fill(prefixed)
    equivalent = solve()
    assert equivalent['assembly']['source'] == prefixed
    assert equivalent['traces'] == replay['traces']
    assert equivalent['assembly']['ledger_json'] == replay['assembly']['ledger_json']
    page.locator('#assembly-solver summary').click()
    page.locator('#precision-mode').select_option('mixed')
    page.locator('#precision-review').click()
    mixed = prefixed.replace('(version 1)', '(version 1) (precision mixed)')
    expect(page.locator('#assembly-source')).to_have_value(mixed)
    lower = solve()
    assert lower['assembly']['solver']['precision'] == 'mixed'
    expect(page.locator('#baseline-label')).to_have_text(equivalent['title'])
    expect(page.locator('#assembly-precision')).to_have_text('mixed')
    peaks = page.locator('#probe-peaks button')
    expect(peaks).to_have_count(2)
    times = lower['traces']['time_s']
    assert times == equivalent['traces']['time_s']
    for j, (a, b) in enumerate(zip(equivalent['traces']['series'], lower['traces']['series'], strict=True)):
        delta = [abs(x - y) for x, y in zip(a['values'], b['values'], strict=True)]
        peak = max(delta)
        assert peak > 0 and a['label'] == b['label']
        instant = times[delta.index(peak)]
        expect(peaks.nth(j)).to_contain_text(b['label'])
        expect(peaks.nth(j)).to_contain_text(f'{peak:.2e}'.replace('e-0', 'e-') + ' m')
        peaks.nth(j).click()
        expect(page.locator('#cursor-value')).to_have_text(f'{instant:g} s')
        expect(page.locator('#trace')).to_be_focused()
    saved_mixed = download('#assembly-download')
    assert saved_mixed == mixed.encode()
    page = page.context.browser.new_page()
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.on('request', lambda r: posts.append(r.url) if r.method == 'POST' else None)
    page.goto(options.url)
    page.locator('#file-input').set_input_files({'name': 'mixed.fsim', 'mimeType': 'text/plain',
                                                 'buffer': saved_mixed})
    expect(page.locator('#assembly-source')).to_have_value(mixed)
    replayed = solve()
    assert replayed['assembly'] == lower['assembly'] and replayed['traces'] == lower['traces']

    # Cancel after the first solve has finished. Neither run should be added.
    page.locator('#assembly-reopen').click()
    page.locator('#assembly-source').fill(edited)
    coarse = solve()
    page.locator('#run-assembly').click()
    page.locator('#assembly-source').fill(prefixed)
    page.locator('#close-dialog').click()
    page.locator('#step-check summary').click()
    page.evaluate("""() => {
        const button = document.querySelector('#check-step');
        const observer = new MutationObserver(() => {
            if (!button.textContent.includes('2 of 2')) return;
            observer.disconnect();
            document.querySelector('#cancel').click();
        });
        observer.observe(button, {childList:true});
    }""")
    page.locator('#check-step').click()
    expect(page.locator('#notification')).to_contain_text('Step check cancelled')
    cards = page.locator('#run-list button')
    expect(cards).to_have_count(2)
    expect(page.locator('#baseline-label')).to_have_text('No baseline selected')
    assert json.loads(download('#export-json')) == coarse
    page.locator('#check-step').click()
    expect(cards).to_have_count(4, timeout=15000)
    expect(page.locator('#step-results')).to_contain_text('0.001 → 0.0005 → 0.00025')
    fine = json.loads(download('#export-json'))
    cards.nth(1).click()
    half = json.loads(download('#export-json'))
    expect(page.locator('#baseline-label')).to_have_text(half['title'])
    cards.first.click()
    for snapshot, count, token in [(half, 2000, '0.0005s'), (fine, 4000, '0.00025s')]:
        assert snapshot['assembly']['steps'] == count
        assert snapshot['assembly']['source'] == edited.replace(':dt 0.001s', ':dt ' + token)
        assert snapshot['traces']['time_s'] == coarse['traces']['time_s']
    for a, b, c in zip(*(s['traces']['series'] for s in (coarse, half, fine)), strict=True):
        deltas = [max(abs(x - y) for x, y in zip(u['values'], v['values'], strict=True))
                  for u, v in [(a, b), (b, c)]]
        changes = ' → '.join(f'{value:.2e}'.replace('e-0', 'e-') for value in deltas)
        expect(page.locator('#step-results')).to_contain_text(a['label'] + ' · ' + changes + ' m')
    page.locator('#run-assembly').click()
    expect(page.locator('#assembly-source')).to_have_value(prefixed)
    page.locator('#assembly-source').fill(fine['assembly']['source'])
    repeated = solve()
    assert repeated['traces'] == fine['traces'] and repeated['assembly'] == fine['assembly']

    # The gallery design example's velocity cap excludes the nearest displacement.
    page = page.context.browser.new_page()
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.on('request', lambda r: posts.append(r.url) if r.method == 'POST' else None)
    page.goto(options.url)
    oscillator = (ROOT.parents[1] / 'examples/assemblies/forced_oscillator.fsim').read_text()
    page.locator('#file-input').set_input_files({'name': 'oscillator.fsim', 'mimeType': 'text/plain',
                                                'buffer': oscillator.encode()})
    original = solve()
    page.locator('#run-assembly').click()
    draft = oscillator.replace('constant 10N', 'constant 11N')
    page.locator('#assembly-source').fill(draft)
    page.locator('#close-dialog').click()
    page.locator('#trial-panel summary').click()
    run = page.locator('#run-trials')
    results = page.locator('#trial-results')
    cards = page.locator('#run-list button')
    page.locator('#trial-target').fill('0.009')
    page.locator('#trial-cap-probe').select_option(label='mass_vel (m/s)')
    page.locator('#trial-cap').fill('0.32')
    page.locator('#trial-values').fill('13,13')
    run.click()
    expect(page.locator('#notification')).to_contain_text('distinct')
    page.locator('#trial-values').fill('13, 14, 15')
    page.evaluate("""() => {
        document.querySelector('#run-trials').click();
        document.querySelector('#cancel').click();
    }""")
    expect(page.locator('#notification')).to_contain_text('Trial comparison cancelled')
    expect(cards).to_have_count(1)
    expect(page.locator('#trial-values')).to_have_value('13, 14, 15')
    run.click()
    expect(results).to_contain_text('Closest within limit · load = 13 N', timeout=15000)
    expect(cards).to_have_count(4)
    expect(page.locator('#baseline-label')).to_have_text(original['title'])
    selected = json.loads(download('#export-json'))
    saved = download('#assembly-download')
    assert saved == oscillator.replace('constant 10N', 'constant 13N').encode()
    trial_rows = results.locator('button')
    expect(trial_rows).to_have_count(4)
    for i, force in enumerate([10, 13, 14, 15]):
        expect(trial_rows.nth(i)).to_contain_text('over limit' if force > 13 else 'within limit')
        trial_rows.nth(i).click()
        actual = json.loads(download('#export-json'))
        for ref, channel in zip(original['traces']['series'], actual['traces']['series'], strict=True):
            final = channel['values'][-1]
            assert math.isclose(final, ref['values'][-1] * force / 10, rel_tol=1e-10)
            expect(trial_rows.nth(i)).to_contain_text(f'{final:.7g}')
    # Changing the goal must reuse the same four real runs even from row four.
    workers = []
    page.on('worker', lambda w: workers.append(w.url))
    page.locator('#trial-cap').fill('0.2')
    run.click()
    expect(results).to_contain_text('No trial meets the limit.')
    assert json.loads(download('#export-json')) == original
    page.locator('#trial-cap-probe').select_option(label='No limit')
    run.click()
    expect(results).to_contain_text('Closest · load = 15 N')
    expect(cards).to_have_count(4)
    assert not workers, workers
    page.locator('#trial-values').fill('13, 14, 12')
    run.click()
    expect(results).to_contain_text('Closest · load = 14 N')
    expect(cards).to_have_count(5)
    assert len(workers) == 1 and workers[0].endswith('/assembly-worker.mjs'), workers
    assert not posts, posts
    if options.assembly_native:
        # Run from a trial row. The study starts at the original 10 N, leaving
        # both the unrelated 11 N draft and the trial group intact.
        page.locator('#trial-values').fill('2, 25')
        page.locator('#trial-cap-probe').select_option(label='mass_vel (m/s)')
        optimize = page.locator('#run-study')
        page.locator('#trial-cap').fill('0')
        optimize.click()
        expect(page.locator('#notification')).to_contain_text('Study budget exhausted', timeout=15000)
        expect(cards).to_have_count(5)
        expect(results).to_contain_text('Closest · load = 14 N')
        expect(page.locator('#trial-cap')).to_have_value('0')
        assert len(workers) == 1
        page.locator('#trial-cap').fill('0.32')
        page.evaluate("""() => {
            const button = document.querySelector('#run-study');
            const observer = new MutationObserver(() => {
                if (!button.textContent.startsWith('Replaying')) return;
                observer.disconnect();
                document.querySelector('#cancel').click();
            });
            observer.observe(button, {childList:true});
            button.click();
        }""")
        expect(page.locator('#notification')).to_contain_text('Design study cancelled', timeout=15000)
        expect(cards).to_have_count(5)
        expect(results).to_contain_text('Closest · load = 14 N')
        expect(page.locator('#trial-values')).to_have_value('2, 25')
        with page.expect_response('**/api/assembly/study') as response:
            optimize.click()
        study = page.locator('#study-result')
        expect(study).to_contain_text('Nominally within limit · robustness indeterminate', timeout=15000)
        expect(study).to_contain_text('kkt-converged')
        expect(page.locator('#baseline-label')).to_have_text(original['title'])
        expect(cards).to_have_count(6)
        assert response.value.request.post_data_json['model']['source'] == oscillator
        report = download('#study-download')
        assert report == response.value.json()['report'].encode()
        receipt = json.loads(report)['receipt']
        best = receipt['best_design']
        load = best['x'][0]
        assert 13 < load < 14 and receipt['gradient_verification']['pass']
        selected_source = download('#assembly-download')
        assert selected_source == oscillator.replace('constant 10N', f'constant {load}N').encode()
        measured = json.loads(download('#export-json'))
        x, v = [channel['values'][-1] for channel in measured['traces']['series']]
        assert math.isclose(x, best['raw_objective_qoi'], abs_tol=1e-12, rel_tol=0)
        assert math.isclose(v, best['constraint_values'][0], abs_tol=1e-12, rel_tol=0) and v <= 0.32
        page.locator('#run-assembly').click()
        expect(page.locator('#assembly-source')).to_have_value(draft)
        page.locator('#assembly-source').fill(selected_source.decode())
        assert solve()['traces'] == measured['traces']
        print(f'case=source-study native={load:.8g}N final={x:.8g}m velocity={v:.8g}m/s robust=indeterminate budget=withheld cancel=atomic replay=match')
    page.locator('#run-assembly').click()
    if not options.assembly_native:
        expect(page.locator('#assembly-source')).to_have_value(draft)
    page.locator('#assembly-source').fill(saved.decode())
    again = solve()
    assert again['traces'] == selected['traces'] and again['assembly'] == selected['assembly']
    print('case=input-trials closest=13N rows=4/4 cap=0.32 no-match=0.2 cap-only=0-workers changed=1-worker cancel=atomic draft=retained replay=match')
    assert len(posts) == (3 if options.assembly_native else 0) and all(url.endswith('/api/assembly/study') for url in posts), posts
    print('case=step-check steps=1000/2000/4000 samples=1001 peaks=2/2 abort-second=atomic draft=retained replay=match')
    print('case=precision f64->mixed peak-values+cursor=2/2 source+traces+ledger=match')
    print('case=unit-equivalence dt=1000us rate=1kHz horizon=1000ms traces+ledger=match')
    print('case=cursor-step force=20N->-5N time=0.5s before=500/500 switch<=1ulp replay=match')
    print('case=assembly-round-trip model=two_mass_chain steps=1000 samples=1001 source+traces+ledger=match restored=match posts=0')


def system_gallery(page):
    """G1/G5. The heat pulse should half-melt the store, then replay from saved JSON."""
    submitted = []
    page.on('request', lambda r: submitted.append(r.post_data_json['scene'])
            if r.url.endswith('/api/system/run') and r.method == 'POST' else None)
    page.goto(options.url)
    page.locator('#run-system').click()
    editor = page.locator('#system-scene-text')
    picker = page.locator('#system-example')
    editor.fill('unfinished local input')
    picker.select_option('phase_change_store')
    source = (ROOT.parents[1] / 'examples/system/phase_change_store.json').read_text()
    expect(editor).to_have_value(source)
    edited = source.replace('10000.0', '5000')
    assert edited != source
    page.locator('#system-field').select_option('heater · power_w')
    value = page.locator('#system-value')
    expect(value).to_have_value('10000')
    value.fill('5000')
    page.locator('#system-inputs button').click()
    expect(editor).to_have_value(edited)
    picker.select_option('radiative_exchange')
    expect(editor).to_have_value(re.compile('gray_radiation'))
    picker.select_option('')
    expect(editor).to_have_value('unfinished local input')
    picker.select_option('phase_change_store')
    expect(editor).to_have_value(edited)

    def download(button):
        with page.expect_download() as event:
            page.locator(button).click()
        return event.value.path().read_bytes()

    assert download('#system-save-draft') == edited.encode()
    page.locator('#system-run').click()
    expect(page.locator('#import-channels')).to_contain_text('store.specific_enthalpy_j_kg (J/kg)')
    page.locator('#confirm-signal-import').click()
    expect(page.locator('#system-inspector')).to_be_visible()
    expect(page.locator('#experiment-heading')).to_be_hidden()
    expect(page.locator('#system-steps')).to_contain_text('96 steps')
    expect(page.locator('#system-residual')).to_have_text('0 J')
    expect(page.locator('#system-energy')).to_contain_text('Stored energy change')
    report = download('#export-native-report')
    final = json.loads(report)['samples'][-1]['values']
    assert final['store.temperature_k'] == 300 and final['store.liquid_mass_fraction'] == 0.5
    page.locator('#run-system').click()
    editor.fill(source)
    page.locator('#close-dialog').click()
    page.locator('#system-reselect').click()
    page.locator('#import-channels button').filter(has_text='heater.energy_in_j').click()
    page.locator('#confirm-signal-import').click()
    traces = json.loads(download('#export-json'))['traces']
    assert len(traces['series']) == 4 and all(s['label'] != 'heater.energy_in_j' for s in traces['series'])
    saved = download('#system-download')
    assert submitted == [edited] and saved == edited.encode() and download('#export-native-report') == report
    page.reload()
    expect(page.locator('#system-origin')).to_contain_text('unverified')
    expect(page.locator('#system-download')).to_be_hidden()
    page.locator('#run-system').click()
    page.locator('#system-file-input').set_input_files({'name': 'saved.json', 'mimeType': 'application/json', 'buffer': saved})
    expect(editor).to_have_value(edited)
    page.locator('#system-run').click()
    page.locator('#confirm-signal-import').click()
    assert submitted == [edited, edited]
    assert json.loads(download('#export-native-report'))['samples'] == json.loads(report)['samples']
    print('case=system-gallery phase-change=0.5 at 300K drafts=retained channels=5->4 posts=2 replay=match')


def geometry_design(page):
    """G3. Replay the selected geometry, including a target beyond the allowed range."""
    page.goto(options.url)
    page.locator('#run-assembly').click()
    select = page.locator('#assembly-select')
    editor = page.locator('#assembly-source')
    target = page.locator('#geometry-target')
    size = page.locator('#geometry-run')
    result = page.locator('#geometry-result')
    def reopen(panel):
        with page.expect_download() as saved:
            panel.get_by_text('Download study', exact=True).click()
        posts = []
        def record(request):
            if request.method == 'POST':
                posts.append(request.url)
        page.on('request', record)
        page.locator('#assembly-file').set_input_files(
            {'name': 'renamed.fsim', 'mimeType': 'text/plain', 'buffer': saved.value.path().read_bytes()})
        expect(page.locator('#assembly-notice')).to_contain_text('Study opened')
        page.remove_listener('request', record)
        assert not posts, posts

    select.select_option('gas_piston')
    expect(page.locator('#assembly-geometry')).not_to_be_visible()
    page.locator('#assembly-analysis').select_option('modal')
    page.set_viewport_size({'width': 375, 'height': 812})
    target.fill('0')
    expect(size).to_be_disabled()
    target.fill('30')
    size.click()
    expect(result).to_contain_text('120 mm · lower bound', timeout=15000)
    expect(result).to_contain_text('Target 30 Hz · replay 15.52')
    expect(result).to_contain_text('/20 evaluations · Search interval narrowed to tolerance')
    expect(result).to_contain_text('ruchardt_freq · at-least 11.5 Hz · indeterminate')
    assert page.locator('#dialog').evaluate('d => d.scrollWidth <= d.clientWidth')
    if options.screenshots:
        options.screenshots.mkdir(parents=True, exist_ok=True)
        page.locator('#assembly-geometry').screenshot(path=str(options.screenshots / 'design-phone.png'))
    target.fill('13.5')
    expect(page.locator('#geometry-hint')).to_contain_text('different target')
    with page.expect_request('**/api/assembly/study'):
        size.click()
    page.wait_for_function("async () => (await (await fetch('/api/status')).json()).busy")
    # Retry at the first opportunity, before a second user interaction can mask a busy child.
    with page.expect_response('**/api/assembly/study', timeout=15000) as resumed:
        prior = size.evaluate("""button => new Promise((resolve, reject) => {
            const watch = new MutationObserver(() => {
                if (button.disabled) return;
                watch.disconnect();
                clearTimeout(bound);
                resolve(['assembly-notice', 'geometry-result', 'geometry-target'].map(id => {
                    const el = document.getElementById(id);
                    return el.value ?? el.innerText;
                }));
                button.click();
            });
            const bound = setTimeout(() => {
                watch.disconnect();
                reject(new Error('Sizing controls stayed disabled after cancellation'));
            }, 4000);
            watch.observe(button, {attributes:true, attributeFilter:['disabled']});
            document.getElementById('assembly-cancel').click();
        })""")
    assert 'cancelled' in prior[0] and 'Target 30 Hz' in prior[1] and prior[2] == '13.5', prior
    assert resumed.value.ok, resumed.value.text()
    expect(result).to_contain_text('Target 13.5 Hz')
    print('case=cancel-restart previous=retained draft=13.5Hz immediate=ok')
    target.fill('26')
    reopen(result)
    expect(target).to_have_value('13.5')
    expect(target).to_be_focused()
    expect(page.locator('#assembly-analysis')).to_have_value('modal')
    select.select_option('balance_hairspring')
    expect(page.locator('#assembly-geometry')).to_contain_text('40 µm to 65 µm')
    original = (ROOT.parents[1] / 'examples/assemblies/balance_hairspring.fsim').read_text()
    expect(editor).to_have_value(original)
    with page.expect_response('**/api/assembly/study', timeout=15000) as response:
        size.click()
    assert response.value.ok, response.value.text()
    expect(result).to_contain_text('Target 4 Hz · replay 4.0017', timeout=15000)
    expect(result).to_contain_text('28812 beats per hour')
    expect(result).to_contain_text('swing_cap · at-most 4.5 rad · indeterminate')
    with page.expect_download() as receipt:
        result.get_by_text('Download design receipt').click()
    best = json.loads(receipt.value.path().read_bytes())['receipt']['best_design']
    with page.expect_download() as saved:
        result.get_by_text('Download selected .fsim').click()
    selected = saved.value.path().read_text()
    blade = re.search(r':blade-thickness (\S+)m ', selected).group(1)
    assert float(blade) == best['x'][0] and selected == original.replace('0.00005m', blade + 'm')
    expect(editor).to_have_value(original)
    assert page.locator('#dialog').evaluate('d => d.scrollWidth <= d.clientWidth')
    if options.screenshots:
        page.locator('#assembly-geometry').screenshot(path=str(options.screenshots / 'balance.png'))
    target.fill('8')
    size.click()
    expect(result).to_contain_text('65 µm · upper bound', timeout=15000)
    expect(result).to_contain_text('Target 8 Hz · replay 5.')
    target.fill('4')
    reopen(result)
    expect(target).to_have_value('8')
    print(f"case=balance-rate replay={best['raw_objective_qoi']:.6f}Hz upper=65um export=exact")
    select.select_option('pires_fonseca_laminar_fin_cht')
    original = (ROOT.parents[1] / 'examples/assemblies/pires_fonseca_laminar_fin_cht.fsim').read_text()
    expect(editor).to_have_value(original)
    for goal, width in [('fin_peak_temp', '1.1'), ('base_power', '0.9525')]:
        page.locator('#size-' + goal).click()
        panel = page.locator('#result-' + goal)
        expect(panel).to_contain_text(f'Channel half-width · {width} mm', timeout=15000)
        expect(panel).to_contain_text('fin_temp_cap · at-most 313.15 K · indeterminate')
        expect(panel).to_contain_text('At 20 s')
        with page.expect_download() as saved:
            panel.get_by_text('Download selected .fsim').click()
        assert goal in saved.value.suggested_filename
        assert saved.value.path().read_text() == original.replace('0.00093m', str(float(width) / 1000) + 'm')
        reopen(panel)
        expect(page.locator('#size-' + goal)).to_be_focused()
    with page.expect_response('**/api/assembly/study', timeout=15000) as rerun:
        page.keyboard.press('Enter')
    assert rerun.value.ok and rerun.value.request.post_data_json == {
        'model': {'id': 'pires_fonseca_laminar_fin_cht', 'analysis': 'transient'}, 'objective': 'base_power'}
    print('case=design-reopen saved-targets=2/2 fin-actions=2/2 auto-run=no rerun=base_power')
    expect(page.locator('#result-fin_peak_temp')).to_contain_text('313.07569 K')
    expect(page.locator('#result-base_power')).to_contain_text('0.927018 W')
    expect(editor).to_have_value(original)
    assert page.locator('#dialog').evaluate('d => d.scrollWidth <= d.clientWidth')
    if options.screenshots:
        page.set_viewport_size({'width': 375, 'height': 1200})
        page.locator('#assembly-geometry').screenshot(path=str(options.screenshots / 'fin.png'))
    print('case=fin-spacing goals=2/2 replay=20s export=exact')
    page.set_viewport_size({'width': 1600, 'height': 1200})
    select.select_option('srm1453_slab')
    original = (ROOT.parents[1] / 'examples/assemblies/srm1453_slab.fsim').read_text()
    expect(editor).to_have_value(original)
    expect(target).to_have_value('3.16')
    compare = page.locator('#slab-compare')
    expect(compare).not_to_be_visible()
    target.fill('3.2')
    size.click()
    expect(page.locator('#uncertainty-hint')).to_contain_text('outside 12.86–13.88 mm', timeout=15000)
    expect(compare).to_be_disabled()
    target.fill('3.16')
    size.click()
    expect(result).to_contain_text('Target 3.16 W', timeout=15000)
    expect(result).to_contain_text('Optimality tolerance met')
    expect(result).to_contain_text('slab_heat_limit · at-most 3.35 W · pass')
    expect(editor).to_have_value(original)
    target.fill('3.22')
    reopen(result)
    expect(target).to_have_value('3.16')
    page.set_viewport_size({'width': 375, 'height': 812})
    limit = page.locator('#uncertainty-limit')
    limit.fill('3.13')
    with page.expect_response('**/api/assembly/study') as request:
        compare.click()
    pair = request.value.json()
    selected_result = page.locator('#slab-selected')
    board = json.loads(pair['comparison']['report'])['receipt']
    base = json.loads(pair['report'])['receipt']
    assert board['compliance_prob'] < base['compliance_prob']
    expect(selected_result).to_contain_text(f"{board['compliance_prob']:.2%} at or below 3.13 W")
    expect(page.locator('#uncertainty-result')).to_contain_text(f"13.43 mm · {base['compliance_prob']:.2%}")
    assert page.locator('#dialog').evaluate('d => d.scrollWidth <= d.clientWidth')
    if options.screenshots:
        page.locator('#uncertainty-result').screenshot(path=str(options.screenshots / 'boards.png'))
    limit.fill('3.35')
    expect(selected_result).not_to_be_visible()
    limit.fill('3.13')
    with page.expect_request('**/api/assembly/study'):
        compare.click()
    page.locator('#assembly-cancel').click()
    expect(page.locator('#assembly-notice')).to_contain_text('cancelled')
    expect(selected_result).to_contain_text(f"{board['compliance_prob']:.2%}")
    target.fill('3.17')
    expect(selected_result).not_to_be_visible()
    target.fill('3.16')
    expect(selected_result).to_be_visible()
    page.set_viewport_size({'width': 1600, 'height': 1200})
    print(f"case=slab-tolerance original={base['compliance_prob']:.2%} selected={board['compliance_prob']:.2%} limit=3.13W")
    with page.expect_download() as saved:
        result.get_by_text('Download selected .fsim').click()
    selected = saved.value.path().read_bytes()
    with page.expect_download() as receipt:
        result.get_by_text('Download design receipt').click()
    best = json.loads(receipt.value.path().read_bytes())['receipt']['best_design']
    assert best['x'][0] == pair['comparison']['thickness_m']
    assert selected.decode() == original.replace('0.01343m', str(best['x'][0]) + 'm')
    result.get_by_text('View replay').click()
    expect(page.locator('#analysis-requirements [data-part=table] .outcome-pass')).to_be_visible()
    with page.expect_download() as exported:
        page.locator('#export-native-report').click()
    replay = json.loads(exported.value.path().read_bytes())
    assert replay['qoi_budget']['requirements'][0]['nominal'] == best['raw_objective_qoi']
    page.locator('#run-assembly').click()
    page.locator('#assembly-file').set_input_files(
        {'name': 'selected.fsim', 'mimeType': 'text/plain', 'buffer': selected})
    expect(editor).to_have_value(selected.decode())
    expect(size).to_be_disabled()
    expect(result).not_to_be_visible()
    print('case=geometry-design piston=bounded cancellation=retained slab=adjoint replay=matched reopen=exact')


def slab_comparison(page):
    """G3. Compare fixed and independently varying faces at identical nominal heat flow."""
    page.goto(options.url)
    page.locator('#run-assembly').click()
    page.locator('#assembly-select').select_option('gas_piston')
    page.set_viewport_size({'width': 375, 'height': 812})
    page.locator('#uncertainty-limit').fill('300')
    page.locator('#uncertainty-run').click()
    expect(page.locator('#uncertainty-result')).to_contain_text('50.00% at or below 300 K', timeout=15000)
    expect(page.locator('#uncertainty-result')).to_contain_text('First-order estimate')
    assert page.locator('#dialog').evaluate('d => d.scrollWidth <= d.clientWidth')
    if options.screenshots:
        options.screenshots.mkdir(parents=True, exist_ok=True)
        page.locator('#assembly-uncertainty').screenshot(path=str(options.screenshots / 'piston-phone.png'))
    page.locator('#assembly-analysis').select_option('modal')
    expect(page.locator('#assembly-uncertainty')).not_to_be_visible()
    page.set_viewport_size({'width': 1600, 'height': 1200})
    page.locator('#assembly-select').select_option('srm1453_slab')
    editor = page.locator('#assembly-source')
    fixed = page.locator('#slab-fixed')
    tracked = (ROOT.parents[1] / 'examples/assemblies/srm1453_slab.fsim').read_text()
    expect(editor).to_have_value(tracked)
    study = page.locator('#uncertainty-run')
    result = page.locator('#uncertainty-result')
    page.locator('#uncertainty-limit').fill('3.13')
    study.click()
    expect(result).to_contain_text('95% anytime confidence', timeout=15000)
    with page.expect_download() as receipt:
        result.get_by_text('Download receipt').click()
    recorded = receipt.value.path().read_bytes()
    r = json.loads(recorded)['receipt']
    assert r['requirement_limit'] == 3.13 and r['unit'] == 'W'
    expect(result).to_contain_text(f"{r['compliance_prob']:.2%}")
    if options.screenshots:
        page.locator('#assembly-uncertainty').screenshot(path=str(options.screenshots / 'slab.png'))
    with page.expect_download() as spec:
        result.get_by_text('Download study').click()
    original = (ROOT.parents[1] / 'examples/studies/srm1453_slab_uq.fsim').read_bytes()
    saved = spec.value.path().read_bytes()
    assert saved == original.replace(b'3.35W', b'3.13W')
    posts = []
    def record_post(request):
        if request.method == 'POST':
            posts.append(request.post_data_json)
    page.on('request', record_post)
    def reopen(data):
        page.locator('#assembly-file').set_input_files(
            {'name': 'renamed.fsim', 'mimeType': 'text/plain', 'buffer': data})
    notice = page.locator('#assembly-notice')
    reopen(saved.replace(b'packs/', b'elsewhere/'))
    expect(notice).to_contain_text('differs from the gallery')
    expect(result).to_contain_text(f"{r['compliance_prob']:.2%}")
    expect(editor).to_have_value(tracked)
    editor.fill(tracked.replace('3.35W', '3.20W'))
    expect(study).to_be_disabled()
    expect(result).not_to_be_visible()
    expect(fixed).to_be_disabled()
    reopen(saved)
    expect(notice).to_contain_text('pending edits')
    expect(editor).to_have_value(tracked.replace('3.35W', '3.20W'))
    page.locator('#assembly-reset').click()
    expect(editor).to_have_value(tracked)
    # Start with no cached results and a different assembly and analysis.
    page.reload()
    page.evaluate("""text => {
        const dataTransfer = new DataTransfer();
        dataTransfer.items.add(new File([text], 'saved.json'));
        document.dispatchEvent(new DragEvent('drop', {dataTransfer}));
    }""", recorded.decode())
    dialog = page.locator('#dialog')
    expect(dialog).to_contain_text('Unverified import')
    expect(dialog).to_contain_text(f"{r['compliance_prob']:.2%} at or below 3.13 W")
    expect(dialog.get_by_text('Download study')).to_have_count(0)
    with page.expect_download() as copy_receipt:
        dialog.get_by_text('Download receipt').click()
    assert copy_receipt.value.path().read_bytes() == recorded
    page.locator('#close-dialog').click()
    page.locator('#run-assembly').click()
    page.locator('#assembly-select').select_option('gas_piston')
    page.locator('#assembly-analysis').select_option('modal')
    expect(editor).to_be_enabled()
    reopen(saved)
    expect(notice).to_contain_text('Study opened')
    expect(page.locator('#assembly-analysis')).to_have_value('stationary')
    expect(page.locator('#uncertainty-limit')).to_have_value('3.13')
    expect(editor).to_have_value(tracked)
    expect(result).to_be_empty()
    assert not posts
    study.click()
    expect(result).to_contain_text('95% anytime confidence', timeout=15000)
    assert posts == [{'model': {'id': 'srm1453_slab', 'analysis': 'stationary'}, 'limit': {'value': 3.13, 'unit': 'W'}}]
    page.remove_listener('request', record_post)
    with page.expect_download() as replay:
        result.get_by_text('Download receipt').click()
    rerun = json.loads(replay.value.path().read_bytes())['receipt']
    for key in ('study_id', 'source', 'assembly_source', 'trace_hash', 'anytime_cs', 'mean', 'q05', 'q50', 'q95'):
        assert rerun[key] == r[key], key
    print('case=study-replay reimport=renamed edited=refused draft=protected auto-run=no post=limit-only')
    page.locator('#assembly-run').click()
    expect(page.locator('#dialog')).not_to_be_visible(timeout=15000)
    requirements = page.locator('#analysis-requirements')
    expect(requirements.locator('[data-part=table] .outcome-pass')).to_be_visible()
    expect(requirements.locator('[data-part=terms]')).to_contain_text('Independent face inputs span 19.9 to 20.1 K')
    with page.expect_download() as exported:
        page.locator('#export-native-report').click()
    report = json.loads(exported.value.path().read_bytes())
    page.locator('#pin-baseline').click()
    page.locator('#run-assembly').click()
    fixed.click()
    assert ':target "environment.ambient-temp"' in editor.input_value()
    expect(fixed).to_be_disabled()
    page.locator('#assembly-run').click()
    expect(page.locator('#dialog')).not_to_be_visible(timeout=15000)
    expect(requirements.locator('[data-part=compare-table] tbody td')).to_have_text([
        'slab_heat_limit', 'Same definition', 'PASS', 'PASS', '0 W'])
    model = requirements.locator('[data-part=terms] tbody tr').filter(has=page.get_by_text('model-form', exact=True))
    expect(model.locator('td').nth(1)).to_have_text('negligible')
    expect(model.locator('td').nth(5)).to_have_text('measured')
    expect(model.locator('td').nth(6)).to_contain_text('0.00178')
    # A pass that lacks a number for one term must be withheld.
    edited = report['qoi_budget']['requirements'][0]
    assert edited['outcome'] == 'pass'
    edited['unmeasured_terms'] = ['model-form']
    next(t for t in edited['terms'] if t['kind'] == 'model-form').update(state='no-data', value=None)
    page.locator('#file-input').set_input_files({'name': 'contradiction.json',
        'mimeType': 'application/json', 'buffer': json.dumps(report).encode()})
    expect(requirements.locator('[data-part=summary]')).to_contain_text('unmeasured terms')
    expect(requirements.locator('[data-part=compare-table]')).not_to_be_visible()
    expect(requirements.locator('[data-part=csv]')).to_be_disabled()
    heat = page.locator('#analysis-stationary-table tbody tr').filter(has_text='slab_heat_rate')
    expect(heat).to_be_visible()
    assert math.isclose(float(heat.locator('td').last.inner_text()), 3.122100707371556, rel_tol=1e-12)
    with page.expect_download() as retained:
        page.locator('#export-native-report').click()
    assert json.loads(retained.value.path().read_bytes()) == report
    print('case=slab-comparison native=2/2 tracked=pass fixed=pass margin-change=0W draft=protected invalid-pass=withheld')


with sync_playwright() as playwright:
    browser = playwright.chromium.launch(headless=True, executable_path=options.browser)
    page = browser.new_page(viewport={'width': 1600, 'height': 1200}, reduced_motion='reduce')
    page.set_default_timeout(4000)
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    if options.assembly_wasm or options.assembly_native or options.system_native:
        if options.in_memory:
            args.error('Real engine checks require the loopback server')
        if options.system_native:
            system_gallery(page)
        if options.assembly_native:
            geometry_design(page)
            slab_comparison(page)
        if options.assembly_wasm:
            assembly_round_trip(page)
        assert not errors, errors
        browser.close()
        raise SystemExit(0)
    setup = """data => {
      const original = window.fetch.bind(window);
      window.qa = {ready:false, delay:20, reject:false, data};
      window.fetch = async (url, opts = {}) => {
        if (url === '/api/status') return Response.json({ready:qa.ready,material:'synthetic',token:'test-only'});
        if (url === '/api/run') return new Promise((resolve,reject) => {
          const timer=setTimeout(()=>resolve(Response.json(qa.reject ? {error:'Test-double refusal'} : {snapshot:qa.data}, {status:qa.reject?400:200})),qa.delay);
          opts.signal.addEventListener('abort',()=>{clearTimeout(timer);reject(new DOMException('Aborted','AbortError'));},{once:true});
        });
        return original(url,opts);
      };
    }"""
    if options.in_memory:
        html = (ROOT / 'index.html').read_text()
        html = re.sub(r'<link[^>]+href="/?styles.css"[^>]*>', '', html)
        html = re.sub(r'<script[^>]+src="/?app.mjs"[^>]*></script>', '', html)
        page.set_content(html)
        page.add_style_tag(content=(ROOT / 'styles.css').read_text())
        page.evaluate(setup, fixture)
        # about:blank is not a secure context. Production loopback has native UUIDs.
        page.evaluate("if(!crypto.randomUUID)crypto.randomUUID=()=>Math.random().toString(36).slice(2)")
        page.add_script_tag(url=module(ROOT / 'app.mjs'), type='module')
    else:
        page.add_init_script('(' + setup + ')(' + json.dumps(fixture) + ')')
        page.goto(options.url)
    expect(page.locator('#engine-label')).to_have_text('Local viewer mode')
    expect(page.locator('#run')).to_be_disabled()
    expect(page.locator('#metric-temperature')).to_have_text('—')

    def load(value, name='fixture.json'):
        contents = value if isinstance(value, str) else json.dumps(value)
        page.locator('#file-input').set_input_files({'name': name, 'mimeType': 'text/plain', 'buffer': contents.encode()})

    load(fixture)
    expect(page.locator('#scene-state')).to_have_text('IMPORTED · HOT PHYSICAL STATE')
    expect(page.locator('#metric-temperature')).to_have_text('307.3K')
    if not options.in_memory:
        template = (ROOT.parents[1] / 'examples/heatsink-fan/heatsink-compliance.fsim').read_text()
        quick = template.replace(':samples 32', ':samples 8').replace('600s', '50s')
        target = page.locator('#cooling-target')
        for value in ('50', '80'):
            load(quick.replace('0.8 :alpha', f'{int(value) / 100} :alpha'), 'renamed.fsim')
            expect(page.locator('#cooling-case')).to_have_value('heatsink-compliance')
            expect(target).to_have_value(value)
            expect(target).to_be_focused()
        load(quick.replace('heatsink.stl', 'other.stl'), 'changed.fsim')
        expect(page.locator('#notification')).to_contain_text('Open an unedited heatsink study with a 50% or 80% target')
        expect(target).to_have_value('80')
        expect(page.locator('#metric-temperature')).to_have_text('307.3K')
        print('case=heatsink-reopen targets=2/2 changed-mesh=refused current=retained')
    page.locator('#cold').click()
    expect(page.locator('#metric-temperature')).to_have_text('300K')
    page.locator('#hot').click()
    page.locator('#field').select_option('stress')
    expect(page.locator('#core-value')).to_contain_text('-4.00e+6 Pa')
    page.locator('#sleeve').click()
    expect(page.locator('#selected-layer')).to_have_text('Sleeve')
    page.locator('#scene').focus()
    old = page.locator('#scene').evaluate('c=>c.toDataURL()')
    page.keyboard.press('ArrowLeft')
    page.wait_for_timeout(40)
    assert page.locator('#scene').evaluate('c=>c.toDataURL()') != old
    page.locator('#reset-view').click()
    page.locator('#field').select_option('temperature')
    page.locator('#core').click()
    page.locator('#trace').focus()
    page.keyboard.press('ArrowRight')
    expect(page.locator('#cursor-value')).to_have_text('6.25e-5 s')
    page.locator('#zoom').select_option('4')
    page.locator('#pin-baseline').click()
    shifted = copy.deepcopy(fixture)
    shifted['title'] = 'Shifted UI test fixture'
    shifted['traces']['time_s'] = [t + 1 for t in times]
    load(shifted)
    expect(page.locator('#channels')).to_contain_text('outside recorded time range')
    page.locator('#clear-baseline').click()
    count = page.locator('.run-card').count()
    load('time_s,p_pa\n0,1\n0,2', 'invalid.csv')
    expect(page.locator('#notification')).to_contain_text('Import refused')
    assert page.locator('.run-card').count() == count
    load('time_s,pressure_pa,temperature_k\n0,1,300\n1,2,301', 'mixed.csv')
    expect(page.locator('#plot-tabs button')).to_have_count(2)
    page.locator('#plot-tabs').get_by_role('button', name='K', exact=True).click()
    expect(page.locator('#channels')).to_contain_text('300 K')
    assert 'pressure' not in page.locator('#channels').inner_text()
    expect(page.locator('#listen-cold')).to_be_disabled()
    load({**fixture, 'title': '<img src=x onerror=alert(1)>'})
    expect(page.locator('img')).to_have_count(0)
    page.locator('#command').click()
    page.get_by_placeholder('Search actions…').fill('evidence')
    page.keyboard.press('Enter')
    expect(page.locator('#dialog-title')).to_have_text('Evidence, not decoration')
    expect(page.locator('#dialog-content')).to_contain_text('not authenticated')
    page.keyboard.press('Escape')
    load(fixture)
    with page.expect_download() as exported:
        page.locator('#export-json').click()
    assert json.loads(Path(exported.value.path()).read_text())['title'] == fixture['title']
    with page.expect_download() as exported:
        page.locator('#export-csv').click()
    assert len(Path(exported.value.path()).read_text().splitlines()) == 801
    with page.expect_download() as exported:
        page.locator('#snapshot-image').click()
    assert Path(exported.value.path()).read_bytes().startswith(b'\x89PNG')
    # The first click opens the system audio device.
    page.locator('#listen-cold').click(timeout=15000)
    expect(page.locator('#audio-level')).to_contain_text('0 clipped samples')
    expect(page.locator('#stop-audio')).to_be_disabled()
    for width in [390, 768, 1024, 1440, 1600]:
        page.set_viewport_size({'width': width, 'height': 1200})
        assert page.evaluate('document.documentElement.scrollWidth') <= width
    page.locator('#theme').click()
    expect(page.locator('html')).to_have_attribute('data-theme', 'light')
    page.locator('#theme').click()
    if options.screenshots:
        options.screenshots.mkdir(parents=True, exist_ok=True)
        page.wait_for_timeout(5100)  # Let the transient import notification expire.
        page.screenshot(path=str(options.screenshots / 'observatory-test-input.png'), full_page=True)
    page.evaluate('qa.ready=true')
    page.locator('#engine-status').click()
    expect(page.locator('#run')).to_be_enabled()
    page.locator('#run').click()
    expect(page.locator('#notification')).to_contain_text('Accepted native result')
    # This only verifies the UI state transition with an explicit API test double.
    count = page.locator('.run-card').count()
    page.evaluate('qa.reject=true')
    page.locator('#run').click()
    expect(page.locator('#notification')).to_contain_text('Test-double refusal')
    assert page.locator('.run-card').count() == count
    page.evaluate('qa.reject=false;qa.delay=10000')
    page.locator('#run').click()
    expect(page.locator('#cancel')).to_be_visible()
    page.locator('#cancel').click()
    expect(page.locator('#notification')).to_contain_text('cancelled')
    assert page.locator('.run-card').count() == count
    if not options.in_memory:
        page.reload()
        expect(page.locator('.run-card').first).to_contain_text('RESTORED')

    # Synthetic assembly transport fixtures; these do not establish native physics.
    def analysis_probe(name, values, unit, kind):
        return {'name': name, 'kind': kind, 'unit': unit, 'count': len(values),
            'final': values[-1], 'peak': max(values), 'values': values}

    stationary = {'schema': 'frankensim.cli.assembly-probe-series.v1', 'analysis': 'stationary',
        'probes': [analysis_probe('wall', [2], 'W', 'field-quantity'),
                   analysis_probe('liner', [3], 'W', 'field-quantity')]}
    load(stationary, 'pinned.json')
    table = page.locator('#analysis-stationary-table')
    expect(table).to_be_visible()
    page.locator('#pin-baseline').click()
    changed = {**stationary, 'probes': [analysis_probe('liner', [5], 'mW', 'field-quantity'),
                                      analysis_probe('wall', [0], 'W', 'field-quantity')]}
    load(changed, 'changed.json')
    expect(table.locator('tbody td')).to_have_text([
        'liner', 'field-quantity', 'mW', '—', '—', '5',
        'wall', 'field-quantity', 'W', '2', '-2', '0'])
    load({'schema': 'frankensim.cli.result.v1', 'command': 'explain', 'status': 'ok',
          'stages': [{'stage': 'probe'}], 'probe_series': changed}, 'partial.json')
    expect(page.locator('#analysis-boundary')).to_contain_text('Partial run')
    expect(table.locator('thead th')).to_have_count(4)
    if not options.in_memory:
        # Select an older run. The latest one is partial and cannot compare.
        page.locator('.run-card').nth(1).click()
        page.reload()
        expect(page.locator('.run-card').nth(1)).to_have_attribute('aria-pressed', 'true')
        expect(page.locator('.run-card.active')).to_contain_text('RESTORED')
        expect(table.locator('tbody td')).to_have_text([
            'liner', 'field-quantity', 'mW', '—', '—', '5',
            'wall', 'field-quantity', 'W', '2', '-2', '0'])
    page.locator('#clear-baseline').click()
    if not options.in_memory:
        page.reload()
        expect(table.locator('thead th')).to_have_count(4)
        expect(page.locator('#clear-baseline')).to_be_hidden()

    def panel_reading(length_ratio, watts):
        return {'schema': 'frankensim.cli.result.v1', 'command': 'explain', 'status': 'ok',
            'probe_series': {**stationary, 'probes': [analysis_probe('wall', [watts], 'W', 'field-quantity'),
                analysis_probe('close', [1 if length_ratio == 10 else 1.000000000000001], 'W', 'field-quantity')]},
            'lowering_receipt': {'schema': 'frankensim.lowering_receipt.v1',
                'body': {'assembly_name': 'wall', 'components': [{'part_name': 'brick',
                    'parameter_sources': [{'parameter': 'area_over_length', 'value': length_ratio,
                        'dims': [1,0,0,0,0,0], 'source': {'kind': 'geometry_derived', 'formula': 'A/L'}}]}]}}}

    load(panel_reading(10, 7.199999999999999), 'brick.json')
    page.locator('#pin-baseline').click()
    load(panel_reading(5, 3.5999999999999996), 'thick.json')
    expect(page.locator('#analysis-input-value')).to_be_visible()
    expect(page.locator('#analysis-input-value')).to_contain_text('Current 5 m')
    expect(page.locator('#analysis-input-origin')).to_contain_text('A/L')
    expect(table.locator('tbody tr.changed')).to_have_count(2)
    expect(table.locator('tbody tr').first.locator('td').last).to_have_text('3.6')
    expect(table.locator('tbody tr').last.locator('td').last).to_have_text('1.000000000000001')
    page.locator('#analysis-exact').check()
    expect(table.locator('tbody tr').first.locator('td').last).to_have_text('3.5999999999999996')
    page.locator('#analysis-exact').uncheck()
    page.locator('#clear-baseline').click()

    modal = {'schema': 'frankensim.cli.assembly-probe-series.v1', 'analysis': 'modal', 'probes': [
        analysis_probe('modal.frequency_hz', [12.345678901234567, 20], 'Hz', 'modal-spectrum'),
        analysis_probe('modal.natural_rad_s', [77.6, 125.6], 'rad/s', 'modal-spectrum'),
        analysis_probe('modal.damping_ratio', [.02, .03], '1', 'modal-spectrum')]}
    load(modal, 'synthetic-modal.json')
    expect(page.locator('#analysis-workspace')).to_be_visible()
    expect(page.locator('#analysis-kind')).to_have_text('Modal analysis')
    expect(page.locator('#analysis-boundary')).to_contain_text('recorded mode order, not time')
    expect(page.locator('#analysis-index-label')).to_have_text('Mode order')
    expect(page.locator('#analysis-values-table thead th')).to_have_text([
        'Mode order', 'modal.frequency_hz (Hz)', 'modal.natural_rad_s (rad/s)', 'modal.damping_ratio (1)'])
    expect(page.locator('#analysis-values-table tbody tr').first.locator('td')).to_have_text([
        '1', '12.345678901234567', '77.6', '0.02'])
    page.locator('#analysis-plot').focus()
    page.keyboard.press('ArrowRight')
    expect(page.locator('#analysis-inspected')).to_have_text('Mode order 2: 20 Hz')

    transient = {'schema': modal['schema'], 'analysis': 'transient', 'probes': [
        analysis_probe('hot.temperature', [300, 301, 300], 'K', 'temperature')]}
    load(transient, 'synthetic-transient.json')
    expect(page.locator('#analysis-index-label')).to_have_text('Recorded row')
    expect(page.locator('#analysis-boundary')).to_contain_text('does not supply sample times')
    expect(page.locator('#analysis-values-table thead th')).to_have_text(['Recorded row', 'hot.temperature (K)'])
    expect(page.locator('#analysis-values-table tbody tr')).to_have_count(3)
    expect(page.locator('#analysis-inspected')).to_have_text('Recorded row 1: 300 K')
    expect(page.locator('#analysis-requirements [data-part=summary]')).to_have_text('No requirement assessment supplied in this report.')

    kinds = ['roundoff', 'solver-algebraic', 'discretization', 'geometry',
        'parameters', 'boundary-conditions', 'model-form', 'measurement']
    terms = [{'kind': kind, 'state': 'negligible' if i == 0 else 'no-data' if i == 4 else 'measured',
        'value': 0 if i == 0 else None if i == 4 else .5,
        'reason': 'Synthetic: material range unavailable' if i == 4 else 'Synthetic numeric bound',
        'owner': 'synthetic-owner'} for i, kind in enumerate(kinds)]
    requirement = {'id': 'temperature.limit', 'probe': 'hot.temperature', 'stat': 'max',
        'qoi': 'hot.temperature.max', 'unit': 'K', 'relation': 'at-most', 'limit': 310,
        'nominal': 301, 'nominal_margin': 9, 'outcome': 'indeterminate',
        'budget_hash': 'synthetic-unverified-hash', 'decision_headroom': 5.5,
        'unmeasured_terms': ['parameters'], 'terms': terms}
    explanation = {'schema': 'frankensim.cli.result.v1', 'command': 'explain', 'status': 'ok',
        'run': 'synthetic-run', 'probe_series': transient, 'qoi_budget': {
            'schema': 'frankensim.cli.assembly-qoi-budget.v1', 'wall_budget_s': 5,
            'requirements': [requirement], 'extra_runs': []}}
    original_report = '\n' + json.dumps(explanation, indent=2) + '\n'
    load(original_report, 'synthetic-explain.json')
    requirements = page.locator('#analysis-requirements')
    expect(requirements.locator('[data-part=summary]')).to_contain_text('1 indeterminate')
    expect(requirements.locator('.outcome-indeterminate')).to_have_text('INDETERMINATE')
    requirements.get_by_role('button', name='temperature.limit', exact=True).click()
    expect(requirements.locator('[data-part=facts] dd')).to_have_text([
        'hot.temperature.max', 'INDETERMINATE', '9 K', '5.5 K'])
    expect(requirements.locator('[data-part=terms] tbody tr')).to_have_count(8)
    expect(requirements.locator('[data-part=terms] tbody tr').nth(4).locator('td')).to_have_text([
        'parameters', 'no-data', 'No data', 'Synthetic: material range unavailable', 'synthetic-owner'])
    expect(requirements.locator('[data-part=trust]')).to_contain_text('Source claims are unverified')
    with page.expect_download() as exported:
        page.locator('#export-native-report').click()
    assert Path(exported.value.path()).read_bytes() == original_report.encode()

    malformed = copy.deepcopy(explanation)
    malformed['qoi_budget']['requirements'][0]['terms'] = []
    load(malformed, 'synthetic-malformed-budget.json')
    expect(requirements.locator('[data-part=summary]')).to_contain_text('Requirement results unavailable:')
    expect(requirements.locator('[data-part=summary]')).to_contain_text('Recorded probes remain available')
    expect(page.locator('#analysis-values-table tbody tr')).to_have_count(3)
    expect(page.locator('#analysis-inspected')).to_have_text('Recorded row 1: 300 K')
    expect(requirements.locator('[data-part=csv]')).to_be_disabled()
    load('time_s,temperature_k\n0,300\n1,301\n', 'returned-signal.csv')
    expect(page.locator('#analysis-workspace')).to_be_hidden()
    expect(page.locator('#trace')).to_be_visible()
    expect(page.locator('#scene-state')).to_contain_text('SIGNALS ONLY · NO GEOMETRY')
    expect(page.locator('#plot-tabs button')).to_have_count(1)
    assert not errors, errors
    browser.close()
print('Browser interaction checks passed (' + ('in-memory assets; HTTP/CSP and persistence not covered' if options.in_memory else 'served assets') + '). API fixture is not a Rust execution.')
