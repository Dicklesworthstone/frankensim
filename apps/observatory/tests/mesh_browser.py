"""Actual-browser mesh checks. Optional --cooling-report adds a real CLI field export.
Requires Python Playwright and Chromium. --in-memory rewrites only module/style
URLs to load the same assets on hosts that prohibit navigation; it does not test
served-asset CSP integration or durable localStorage. No security flags are disabled.
"""
import argparse
import base64
import copy
import csv
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--in-memory',action='store_true')
parser.add_argument('--url',default='http://127.0.0.1:7070')
parser.add_argument('--browser',default='/usr/bin/chromium')
parser.add_argument('--screenshots',type=Path)
parser.add_argument('--cooling-report',type=Path,help='Reference cooling .report.json with adjacent .field.vtu')
parser.add_argument('--compare-cooling',type=Path,help='Second report with the same mesh and final time')
parser.add_argument('--native-cooling',action='store_true',help='Run the plate and heatsink studies through the local CLI companion')
parser.add_argument('--native-duct',action='store_true',help='Exercise the steady duct and heated wake through the local CLI')
parser.add_argument('--native-board',action='store_true',help='Solve the compact board and inspect an idle junction')
parser.add_argument('--native-sensitivity',action='store_true',help='Continue the plate study and replay a mixed input')
args=parser.parse_args()
if (args.native_cooling or args.native_duct or args.native_board or args.native_sensitivity) and args.in_memory:
    parser.error('Native cooling checks require the local companion')
if args.compare_cooling and not args.cooling_report:
    parser.error('--compare-cooling requires --cooling-report as the baseline')

def make_fixture():
    # A synthetic curved sheet for UI geometry/field mapping only. Not a simulation.
    nx,ny=30,20
    p=[[i/nx*1.4-.7,j/ny-.5,.06*math.sin(i/nx*math.pi)*math.sin(j/ny*math.pi)] for j in range(ny+1) for i in range(nx+1)]
    tri=[]
    for j in range(ny):
        for i in range(nx):
            a=j*(nx+1)+i; tri.extend([[a,a+1,a+nx+2],[a,a+nx+2,a+nx+1]])
    time=[0,.15,.4,.8]
    temperatures=[[300+f*12+65*(i/nx)*(1-j/ny) for j in range(ny+1) for i in range(nx+1)] for f in range(4)]
    vectors=[[v for _ in p for v in [3,4+f,0]] for f in range(4)]
    cells=[[100*frame+(idx%2)*35 for idx in range(len(tri))] for frame in range(4)]
    displacement=[[v for x,y,z in p for v in [0,0,frame*.02*(x+.7)]] for frame in range(4)]
    return {'schema':'frankensim.observatory/mesh-v1','title':'UI fixture · not native physics',
      'source':{'model':'Explicit browser test fixture','material':'Synthetic UI values; no material prediction','notes':['These frames exercise browser rendering only. They are not a Rust solver result.']},
      'mesh':{'positions_m':p,'triangles':tri,'triangle_cells':list(range(len(tri))),'cell_count':len(tri),
      'source_cells':copy.deepcopy(tri),'source_types':[5]*len(tri),'time_s':time,'displacement_field':3,'fields':[
      {'label':'Temperature','unit':'K','association':'point','components':1,'values':temperatures},
      {'label':'Heat flux','unit':'W/m²','association':'point','components':3,'values':vectors},
      {'label':'Cell stress','unit':'Pa','association':'cell','components':1,'values':cells},
      {'label':'Displacement','unit':'m','association':'point','components':3,'values':displacement}]}}

@lru_cache(None)
def module(name):
    text=(ROOT/name).read_text()
    for dep in re.findall(r"from\s+['\"]\./([^'\"]+)['\"]",text):
        text=text.replace("'./"+dep+"'",repr(module(dep)))
    if name=='mesh-ui.mjs':
        css=base64.b64encode((ROOT/'mesh.css').read_bytes()).decode()
        text=text.replace("link.href='/mesh.css'", "link.href='data:text/css;base64,"+css+"'")
    return 'data:text/javascript;base64,'+base64.b64encode(text.encode()).decode()

fixture=make_fixture()
volume=copy.deepcopy(fixture)
volume['title']='Tetrahedral section UI fixture · not native physics'
volume['mesh']={'positions_m':[[0,0,0],[1,0,0],[0,1,0],[0,0,1]],
    'triangles':[[0,2,1],[0,1,3],[0,3,2],[1,2,3]],'triangle_cells':[0,0,0,0],
    'cell_count':1,'source_cells':[[0,1,2,3]],'source_types':[10],
    'time_s':[0,1],'displacement_field':2,'fields':[
        {'label':'Temperature','unit':'K','association':'point','components':1,
            'values':[[300,400,500,600],[310,410,510,610]]},
        {'label':'Cell stress','unit':'Pa','association':'cell','components':1,'values':[[42],[43]]},
        {'label':'Displacement','unit':'m','association':'point','components':3,
            'values':[[0]*12,[v for _ in range(4) for v in [0,0,.05]]]}]}
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=args.browser,headless=True)
    page=browser.new_page(viewport={'width':1600,'height':1250},reduced_motion='reduce')
    page.set_default_timeout(5000)
    errors=[];page.on('pageerror',lambda e: errors.append(str(e)))
    if args.in_memory:
        html=(ROOT/'index.html').read_text()
        html=re.sub(r'<link[^>]+href="/styles.css"[^>]*>','',html)
        html=re.sub(r'<script[^>]+src="/app.mjs"[^>]*></script>','',html)
        page.set_content(html)
        page.add_style_tag(content=(ROOT/'styles.css').read_text())
        # The in-memory document lacks loopback origin and secure-context UUIDs.
        # This is test plumbing, not production metadata or a simulated solver.
        page.evaluate("""() => {window.fetch=async()=>Response.json({ready:false,material:'synthetic'});
          if(!crypto.randomUUID)crypto.randomUUID=()=>Math.random().toString(36).slice(2);} """)
        page.add_script_tag(url=module('app.mjs'),type='module')
    else:
        page.goto(args.url)
    expect(page.locator('#mesh-inspector')).to_have_count(1)
    expect(page.locator('#engine-label')).to_have_text(re.compile('Local viewer mode|Native engine ready|System engine ready|Browser solver ready'))
    def load(value,name='mesh.json'):
        text=value if isinstance(value,str) else json.dumps(value)
        page.locator('#file-input').set_input_files({'name':name,'mimeType':'text/plain','buffer':text.encode()})
    load(fixture)
    expect(page.locator('body')).to_have_class(re.compile('mesh-mode'))
    expect(page.locator('#mesh-clock')).to_have_text('0 s')
    expect(page.locator('#metric-temperature')).to_have_text('300K')
    expect(page.locator('#metric-tension')).to_have_text('365K')
    expect(page.locator('#mesh-max')).to_contain_text('401')
    expect(page.locator('#mesh-section option[value="0"]')).to_be_disabled()
    expect(page.locator('#mesh-section-hint')).to_contain_text('original tetrahedral or hexahedral volume cells')
    graphics=page.evaluate("document.getElementById('mesh-scene').getContext('webgl') ? 'WebGL' : 'software'")
    print('Renderer:',graphics)
    page.locator('#mesh-probe-max').click()
    expect(page.locator('#mesh-entity')).to_have_value('30')
    expect(page.locator('#metric-heat')).to_have_text('365K')
    page.locator('#mesh-all-frames').check()
    page.locator('#mesh-probe-max').click()
    expect(page.locator('#mesh-clock')).to_have_text('0.8 s')
    expect(page.locator('#metric-heat')).to_have_text('401K')
    page.locator('#mesh-probe-min').click()
    expect(page.locator('#mesh-clock')).to_have_text('0 s')
    expect(page.locator('#mesh-entity')).to_have_value('0')
    # Probe the original point on the final frame; colors keep the full-history range.
    page.locator('#mesh-entity').fill('0');page.locator('#mesh-entity').dispatch_event('change')
    page.locator('#mesh-frame').fill('3');page.locator('#mesh-frame').dispatch_event('input')
    expect(page.locator('#metric-heat')).to_have_text('336K')
    expect(page.locator('#mesh-max')).to_contain_text('401')
    page.locator('#mesh-field').select_option('1')
    expect(page.locator('#metric-heat')).to_contain_text('7.6158')
    page.locator('#mesh-component').select_option('1')
    expect(page.locator('#metric-heat')).to_have_text('7W/m²')
    page.locator('#mesh-field').select_option('2')
    page.locator('#mesh-probe-min').click()
    expect(page.locator('#selected-layer')).to_have_text('Cell 0')
    expect(page.locator('#mesh-clock')).to_have_text('0 s')
    page.locator('#mesh-probe-max').click()
    expect(page.locator('#selected-layer')).to_have_text('Cell 1')
    expect(page.locator('#mesh-clock')).to_have_text('0.8 s')
    page.locator('#mesh-entity').fill('1');page.locator('#mesh-entity').dispatch_event('change')
    expect(page.locator('#selected-layer')).to_have_text('Cell 1')
    expect(page.locator('#metric-heat')).to_have_text('335Pa')
    with page.expect_download() as event:page.locator('#export-csv').click()
    rows=Path(event.value.path()).read_text().splitlines()
    assert rows[1:]==['0,35','0.15,135','0.4,235','0.8,335'],rows
    # Display scaling changes GPU positions, not the source data or probe values.
    page.locator('#mesh-deformation').fill('5');page.locator('#mesh-deformation').dispatch_event('change')
    expect(page.locator('#scene-subtitle')).to_contain_text('displacement ×5')
    with page.expect_download() as event:page.locator('#export-json').click()
    saved=json.loads(Path(event.value.path()).read_text())
    assert saved['mesh']==fixture['mesh']
    page.locator('#mesh-deformation').fill('0');page.locator('#mesh-deformation').dispatch_event('change')
    page.locator('#mesh-field').select_option('0')
    page.locator('#mesh-frame').fill('0');page.locator('#mesh-frame').dispatch_event('input')
    # A surface hit changes the exact original probe index.
    page.locator('#mesh-scene').click(position={'x':page.locator('#mesh-scene').bounding_box()['width']/2,'y':210})
    assert page.locator('#mesh-entity').input_value()!='0'
    page.locator('#mesh-scene').focus();page.keyboard.press('ArrowLeft')
    page.locator('#reset-view').click()
    page.locator('#mesh-play').click()
    expect(page.locator('#mesh-clock')).to_have_text('0.8 s')
    expect(page.locator('#mesh-play')).to_have_text('▶ Play')
    page.locator('#trace').focus();page.keyboard.press('ArrowLeft')
    expect(page.locator('#mesh-clock')).to_have_text('0.4 s')
    page.locator('#pin-baseline').click()
    changed=copy.deepcopy(fixture);changed['title']='Second explicit UI fixture'
    for values in changed['mesh']['fields'][0]['values']:
        for i in range(len(values)): values[i]+=10
    changed['mesh']['fields'][0]['values'][2][11]-=35
    changed['mesh']['fields'][1]['values'][3][9]=-3
    changed['mesh']['fields'][2]['values'][1][7]+=30
    load(changed)
    expect(page.locator('#channels')).to_contain_text('same source geometry')
    change=page.locator('#mesh-change-value')
    expect(change).to_have_text('10 K · point 0')
    page.locator('#mesh-show-change').check()
    expect(page.locator('#mesh-field-caption')).to_have_text('Δ Temperature · current − pinned')
    expect(page.locator('#mesh-min')).to_have_text('-25 K')
    expect(page.locator('#mesh-max')).to_have_text('25 K')
    expect(page.locator('#metric-heat')).to_have_text('310K')
    page.locator('#mesh-probe-change').click()
    expect(change).to_have_text('-25 K · point 11')
    expect(page.locator('#mesh-clock')).to_have_text('0.4 s')
    page.locator('#mesh-field').select_option('1')
    expect(change).to_have_text('0 W/m² · point 0')
    page.locator('#mesh-component').select_option('0')
    page.locator('#mesh-probe-change').click()
    expect(change).to_have_text('-6 W/m² · point 3')
    expect(page.locator('#mesh-min')).to_have_text('-6 W/m²')
    expect(page.locator('#mesh-clock')).to_have_text('0.8 s')
    page.locator('#mesh-field').select_option('2')
    page.locator('#mesh-probe-change').click()
    expect(change).to_have_text('30 Pa · cell 7')
    expect(page.locator('#mesh-max')).to_have_text('30 Pa')
    expect(page.locator('#mesh-clock')).to_have_text('0.15 s')
    with page.expect_download() as event:page.locator('#mesh-export-change').click()
    _,*rows=Path(event.value.path()).read_text().splitlines()
    assert rows==['0,35,35,0','0.15,165,135,30','0.4,235,235,0','0.8,335,335,0'],rows
    shifted=copy.deepcopy(changed)
    shifted['mesh']['time_s'][1]=.2
    load(shifted)
    expect(page.locator('#channels')).to_contain_text('Recorded times differ')
    expect(page.locator('#mesh-change')).to_be_hidden()
    page.locator('#pin-baseline').click()
    load(changed)
    expect(page.locator('#channels')).to_contain_text('Recorded times differ')
    bad=copy.deepcopy(fixture);bad['mesh']['triangles'][0][0]=999999
    count=page.locator('.run-card').count();load(bad)
    expect(page.locator('#notification')).to_contain_text('Import refused')
    assert page.locator('.run-card').count()==count
    page.locator('#clear-baseline').click()
    expect(page.locator('#mesh-change')).to_be_hidden()
    # Static VTU: coordinates must be declared explicitly, Unit attrs remain unchanged.
    vtu='''<VTKFile type="UnstructuredGrid"><UnstructuredGrid><Piece NumberOfPoints="3" NumberOfCells="1"><Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">0 0 0 1000 0 0 0 1000 0</DataArray></Points><Cells><DataArray type="Int64" Name="connectivity" format="ascii">0 1 2</DataArray><DataArray type="Int64" Name="offsets" format="ascii">3</DataArray><DataArray type="UInt8" Name="types" format="ascii">5</DataArray></Cells><PointData><DataArray type="Float64" Name="Temperature" Unit="K" format="ascii">310 320 330</DataArray></PointData></Piece></UnstructuredGrid></VTKFile>'''
    # Queue the previous dialog's close event in the same turn as the
    # input change. It must not cancel the new coordinate-unit picker.
    page.locator('#show-evidence').click()
    page.locator('#file-input').evaluate("input=>input.addEventListener('input',()=>document.querySelector('#dialog').close(),{once:true})")
    load(vtu,'native-writer-format.vtu')
    expect(page.locator('#confirm-mesh-import')).to_be_disabled()
    page.locator('#import-length-unit').select_option('mm');page.locator('#confirm-mesh-import').click()
    expect(page.locator('#mesh-clock')).to_have_text('Static snapshot')
    expect(page.locator('#mesh-all-frames')).to_be_hidden()
    expect(page.locator('#mesh-play')).to_be_disabled()
    expect(page.locator('#layer-details')).to_contain_text('1 × 1 × 0')
    if args.cooling_report:
        import xml.etree.ElementTree as ET
        report=json.loads(args.cooling_report.read_bytes())
        field=args.cooling_report.with_name(report['run_id']+'.field.vtu')
        assert field.name==args.cooling_report.name.removesuffix('.report.json')+'.field.vtu'
        data=ET.parse(field).find('.//PointData/DataArray[@Name="temperature"]')
        samples=list(map(float,data.text.split()))
        peak=max(samples)
        qoi,=[q for q in report['qois'] if q['name']=='temperature-max']
        assert data.attrib['Unit']=='K' and qoi['unit']=='kelvin'
        assert abs(peak-qoi['value'])<=0.5e-6  # report prints six decimals
        page.locator('#file-input').set_input_files([field,args.cooling_report])
        page.locator('#import-length-unit').select_option('m')
        page.locator('#confirm-mesh-import').click()
        expect(page.locator('#mesh-field-caption')).to_have_text('temperature')
        req,=report['requirements']
        card=page.locator('#mesh-cooling')
        expect(card).to_contain_text('UNVERIFIED')
        expect(card).to_contain_text('Reported '+req['outcome'])
        expect(card).to_contain_text(f"Nominal margin {req['nominal_margin']} K")
        for term in req['unmeasured_terms']: expect(card).to_contain_text(term)
        page.locator('#show-evidence').click()
        rows=page.locator('#cooling-budget tr')
        expect(rows).to_have_count(8)
        for i,term in enumerate(report['budget_terms']):
            expect(rows.nth(i).locator('th')).to_have_text(term['kind'])
            if term['value'] is None:
                expect(rows.nth(i).locator('summary')).to_have_text('Unmeasured')
                rows.nth(i).locator('summary').click()
                expect(rows.nth(i).locator('p')).to_have_text(term['reason'])
        page.locator('#close-dialog').click()
        expect(page.locator('#mesh-entity')).to_have_value(str(samples.index(peak)))
        page.locator('#mesh-field').select_option(label='region_label · unspecified · cell')
        page.locator('#cooling-peak').click()
        expect(page.locator('#mesh-field-caption')).to_have_text('temperature')
        expect(page.locator('#layer-details')).to_contain_text(f'{peak} K')
        with page.expect_download() as event:page.locator('#export-json').click()
        stored=json.loads(Path(event.value.path()).read_bytes())
        assert stored['cooling_report']==args.cooling_report.read_bytes().decode() and 'cooling' not in stored
        conduction,=[s['summary'] for s in report['stages'] if s['stage']=='conduction']
        end=conduction.get('transient_final_time_s')
        assert stored['mesh']['time_s']==[float(end or 0)]
        if not args.in_memory:
            page.reload()
            expect(card).to_contain_text('Reported '+req['outcome'])
        expect(page.locator('#mesh-play')).to_be_disabled()
        expect(page.locator('#mesh-clock')).to_have_text(f'Final · {float(end):g} s' if end else 'Static snapshot')
        # A narrow recorded range must not appear isothermal after formatting.
        if min(samples)<peak:
            for low,high in [('mesh-min','mesh-max'),('metric-temperature','metric-tension')]:
                shown=[float(page.locator('#'+name).inner_text().removesuffix('K')) for name in (low,high)]
                assert shown[0]<shown[1], (low,high,shown,min(samples),peak)
        if end:
            expect(card).to_contain_text('Temporal error estimate')
            with page.expect_download() as event:page.locator('#export-csv').click()
            _,row=Path(event.value.path()).read_text().splitlines()
            assert list(map(float,row.split(',')))==[float(end),peak], row
            with page.expect_download() as event:page.locator('#snapshot-image').click()
            assert Path(event.value.path()).read_bytes().startswith(b'\x89PNG')
            if args.screenshots:
                args.screenshots.mkdir(parents=True,exist_ok=True)
                event.value.save_as(args.screenshots/(report['run_id']+'.png'))
            print(f'Final field probe {row}. One endpoint, no playback.')
        page.set_viewport_size({'width':390,'height':844})
        expect(card).to_be_visible()
        assert page.evaluate('document.documentElement.scrollWidth')<=390
        page.set_viewport_size({'width':1600,'height':1250})
        with page.expect_download() as event:page.locator('#export-native-report').click()
        assert event.value.suggested_filename==args.cooling_report.name
        assert Path(event.value.path()).read_bytes()==args.cooling_report.read_bytes()
        altered=copy.deepcopy(report)
        next(q for q in altered['qois'] if q['name']=='temperature-max')['value']+=1
        page.locator('#file-input').set_input_files([
            {'name':field.name,'mimeType':'text/xml','buffer':field.read_bytes()},
            {'name':args.cooling_report.name,'mimeType':'application/json','buffer':json.dumps(altered).encode()}])
        page.locator('#import-length-unit').select_option('m')
        page.locator('#confirm-mesh-import').click()
        expect(page.locator('#notification')).to_contain_text('temperature-max differs')
        expect(page.locator('#notification')).to_contain_text('Previous result retained')
        expect(card).to_contain_text(f"Peak {qoi['value']} K")
        for button,value in [('min',min(samples)),('max',peak)]:
            page.locator('#mesh-probe-'+button).click()
            expect(page.locator('#mesh-entity')).to_have_value(str(samples.index(value)))
            expect(page.locator('#layer-details')).to_contain_text(f'{value} K')
        print(f'Cooling reference: point {samples.index(peak)}, {peak} K, report {qoi["value"]} K')
        if args.compare_cooling:
            other=json.loads(args.compare_cooling.read_bytes())
            other_field=args.compare_cooling.with_name(other['run_id']+'.field.vtu')
            other_data=ET.parse(other_field).find('.//PointData/DataArray[@Name="temperature"]')
            current=list(map(float,other_data.text.split()))
            changes=[a-b for a,b in zip(current,samples,strict=True)]
            target=max(range(len(changes)),key=lambda i:abs(changes[i]))
            print(f'Largest point change {target}: {current[target]} - {samples[target]} = {changes[target]} K')
            page.locator('#pin-baseline').click()
            page.locator('#file-input').set_input_files([other_field,args.compare_cooling])
            page.locator('#import-length-unit').select_option('m')
            page.locator('#confirm-mesh-import').click()
            expect(card).to_contain_text(f"Peak {other['qois'][0]['value']} K")
            page.locator('#mesh-probe-min').click()
            page.locator('#mesh-probe-change').click()
            expect(page.locator('#mesh-entity')).to_have_value(str(target))
            expect(page.locator('#mesh-change')).to_contain_text(f'{changes[target]} K')
            page.locator('#mesh-show-change').check()
            page.locator('#mesh-section').select_option('0')
            expect(page.locator('#mesh-field-caption')).to_have_text('Δ temperature · current − pinned')
            expect(page.locator('#layer-details')).to_contain_text(f'{current[target]} K')
            if args.screenshots:
                with page.expect_download() as event:page.locator('#snapshot-image').click()
                event.value.save_as(args.screenshots/'cooling-change.png')
            page.locator('#mesh-section').select_option('')
            with page.expect_download() as event:page.locator('#mesh-export-change').click()
            header,row=Path(event.value.path()).read_text().splitlines()
            assert 'current' in header and 'pinned' in header and 'difference' in header
            assert list(map(float,row.split(',')))==[float(end or 0),current[target],samples[target],changes[target]]
            with page.expect_download() as event:page.locator('#export-csv').click()
            _,row=Path(event.value.path()).read_text().splitlines()
            assert list(map(float,row.split(',')))==[float(end or 0),current[target]]
            page.set_viewport_size({'width':390,'height':844})
            assert page.evaluate('document.documentElement.scrollWidth')<=390
            page.set_viewport_size({'width':1600,'height':1250})
            page.locator('#clear-baseline').click()
            expect(page.locator('#mesh-change')).to_be_hidden()
            expect(page.locator('#mesh-field-caption')).to_have_text('temperature')
    # Reference-volume sections change only display geometry and keep exact source probes.
    load(volume)
    expect(page.locator('#mesh-cooling')).to_be_hidden()
    expect(page.locator('#export-native-report')).to_be_disabled()
    expect(page.locator('#mesh-section')).to_have_value('')
    expect(page.locator('#mesh-section-position-box')).not_to_be_visible()
    page.locator('#mesh-section').select_option('0')
    expect(page.locator('#mesh-section-position')).to_have_value('0.5')
    expect(page.locator('#scene-caption')).to_contain_text('REFERENCE X SECTION')
    page.locator('#mesh-section-position').fill('0.25')
    page.locator('#mesh-section-position').dispatch_event('change')
    expect(page.locator('#mesh-section-slider')).to_have_value('0.25')
    page.locator('#mesh-section-position').fill('2')
    page.locator('#mesh-section-position').dispatch_event('change')
    expect(page.locator('#mesh-section-position')).to_have_value('0.25')
    expect(page.locator('#notification')).to_contain_text('reference mesh bounds')
    page.locator('#mesh-section-position').fill('')
    page.locator('#mesh-section-position').dispatch_event('change')
    expect(page.locator('#mesh-section-position')).to_have_value('0.25')
    page.locator('#mesh-section').select_option('1')
    page.locator('#mesh-section-slider').fill('0.75')
    page.locator('#mesh-section-slider').dispatch_event('input')
    expect(page.locator('#mesh-section-position')).to_have_value('0.75')
    page.locator('#mesh-entity').fill('3');page.locator('#mesh-entity').dispatch_event('change')
    expect(page.locator('#metric-heat')).to_have_text('600K')
    page.locator('#mesh-probe-min').click()
    expect(page.locator('#mesh-entity')).to_have_value('0')
    page.locator('#mesh-probe-max').click()
    expect(page.locator('#mesh-entity')).to_have_value('3')
    expect(page.locator('#mesh-section-position')).to_have_value('0.75')
    expect(page.locator('#metric-heat')).to_have_text('600K')
    page.locator('#mesh-frame').fill('1');page.locator('#mesh-frame').dispatch_event('input')
    page.locator('#mesh-deformation').fill('2');page.locator('#mesh-deformation').dispatch_event('change')
    expect(page.locator('#mesh-section-position')).to_have_value('0.75')
    expect(page.locator('#scene-subtitle')).to_contain_text('displacement ×2')
    with page.expect_download() as event:page.locator('#export-json').click()
    assert json.loads(Path(event.value.path()).read_text())['mesh']==volume['mesh']
    page.locator('#mesh-field').select_option('1')
    expect(page.locator('#metric-heat')).to_have_text('43Pa')
    page.locator('#mesh-section').select_option('2')
    expect(page.locator('#scene-caption')).to_contain_text('REFERENCE Z SECTION')
    with page.expect_download() as event:page.locator('#snapshot-image').click()
    assert Path(event.value.path()).read_bytes().startswith(b'\x89PNG')
    page.locator('#mesh-section').select_option('0')
    page.locator('#mesh-section-position').fill('1');page.locator('#mesh-section-position').dispatch_event('change')
    expect(page.locator('#mesh-section-hint')).to_contain_text('intersects no cell area')
    expect(page.locator('#scene-caption')).to_contain_text('EMPTY REFERENCE SECTION')
    page.locator('#mesh-section').select_option('')
    expect(page.locator('#mesh-section-position-box')).not_to_be_visible()
    expect(page.locator('#scene-subtitle')).to_contain_text('Exterior faces')
    # Signal/native and spatial data remain one library, not separate apps.
    load('time_s,pressure_pa\n0,1\n1,2','signal.csv')
    expect(page.locator('body')).not_to_have_class(re.compile('mesh-mode'))
    expect(page.locator('#signal-heading')).to_have_text('The physical signal')
    expect(page.locator('#metric-temperature')).to_have_text('—')
    load(fixture)
    page.locator('#mesh-frame').fill('2');page.locator('#mesh-frame').dispatch_event('input')
    page.locator('#mesh-entity').fill('220');page.locator('#mesh-entity').dispatch_event('change')
    with page.expect_download() as event:page.locator('#snapshot-image').click()
    assert Path(event.value.path()).read_bytes().startswith(b'\x89PNG')
    for width in [390,768,1024,1440,1600]:
        page.set_viewport_size({'width':width,'height':1250})
        assert page.evaluate('document.documentElement.scrollWidth')<=width,(width,page.evaluate('document.documentElement.scrollWidth'))
    page.locator('#theme').click();expect(page.locator('html')).to_have_attribute('data-theme','light')
    page.locator('#theme').click()
    if args.screenshots:
        args.screenshots.mkdir(parents=True,exist_ok=True)
        page.locator('#mesh-scene').focus()
        page.wait_for_timeout(5100)
        page.locator('#workspace').screenshot(path=str(args.screenshots/'mesh-workspace-ui-fixture.png'))
    page.locator('#mesh-new-experiment').click()
    expect(page.locator('body')).not_to_have_class(re.compile('mesh-mode'))
    expect(page.locator('#run')).to_be_visible()
    if args.native_sensitivity or args.native_cooling:
        page.set_viewport_size({'width':390,'height':844})
        page.locator('#cooling-case').select_option('cooling-sensitivity')
        def plate_solve(button):
            with page.expect_response('**/api/cooling/run',timeout=65000) as event:button.click()
            data=event.value.json()
            assert event.value.ok,data.get('error')
            return data
        def plate_download(button,name,original):
            with page.expect_download() as event:page.locator(button).click()
            assert Path(event.value.path()).read_bytes()==original.encode()
            if args.screenshots:event.value.save_as(args.screenshots/name)
        progress=page.locator('#sensitivity-progress')
        effects=page.locator('#sensitivity-effects')
        part=plate_solve(page.locator('#run-cooling'))
        expect(progress).to_have_text('Paused · 8 of 16 solves')
        expect(effects).to_have_count(0)
        plate_download('#sensitivity-report','paused.json',part['report'])
        page.locator('#close-dialog').click()
        page.locator('#cooling-last-sensitivity').click()
        full=plate_solve(page.locator('#sensitivity-continue'))
        expect(progress).to_have_text('Complete · 16 of 16 solves')
        report=json.loads(full['report'])
        assert report['observations'][:8]==json.loads(part['report'])['observations']
        for item in report['sensitivity']['estimate']['effects']:
            expect(effects).to_contain_text(f"{item['first_order']:.6g}")
        page.locator('#sensitivity-row').select_option('2')
        expect(page.locator('#sensitivity-solves')).to_contain_text('#11')
        a,_,power,air=report['observations'][8:12]
        for swap in [power,air]:
            expect(page.locator('#sensitivity-delta')).to_contain_text(f"{swap['value_k']-a['value_k']:.5g} K")
        expect(page.locator('#sensitivity-changes')).to_contain_text('Changing only power')
        assert page.locator('#dialog').evaluate('d => d.scrollWidth <= d.clientWidth')
        if args.screenshots:
            page.locator('#dialog').evaluate('d => d.scrollTop=0')
            page.locator('#dialog').screenshot(path=args.screenshots/'phone.png')
        page.set_viewport_size({'width':1360,'height':930})
        if args.screenshots:page.locator('#dialog').screenshot(path=args.screenshots/'desktop.png')
        plate_download('#sensitivity-report','plate.json',full['report'])
        plate_download('#sensitivity-source','plate.fsim',full['source'])
        sample=report['observations'][10]
        trial=plate_solve(page.get_by_role('button',name='Inspect steady field for sample 11',exact=True))
        assert trial['snapshot']['cooling']['run']==sample['run']
        expect(page.locator('#mesh-cooling')).to_be_visible()
        with page.expect_download() as event:page.locator('#export-json').click()
        if args.screenshots:event.value.save_as(args.screenshots/'hybrid.observatory.json')
        page.locator('#cooling-last-sensitivity').click()
        expect(page.locator('#sensitivity-row')).to_have_value('2')
        page.locator('#close-dialog').click()
        page.locator('#file-input').set_input_files({'name':'study.json','mimeType':'application/json','buffer':part['report'].encode()})
        expect(page.locator('#dialog-content')).to_contain_text('Unverified import')
        expect(page.locator('#sensitivity-continue')).to_have_count(0)
        expect(page.locator('#sensitivity-solves button')).to_have_count(0)
        page.locator('#close-dialog').click()
        page.locator('#cooling-last-sensitivity').click()
        expect(progress).to_have_text('Complete · 16 of 16 solves')
        page.locator('#close-dialog').click()
        page.locator('#mesh-new-experiment').click()
        print('Plate study resume, exact downloads, hybrid field and offline checkpoint boundaries passed.')
    if args.native_board or args.native_cooling:
        page.set_viewport_size({'width':390,'height':844})
        example=page.locator('#cooling-case')
        example.select_option('compact-board')
        run=page.locator('#run-cooling')
        expect(run).to_have_text('Solve chip temperatures')
        def solve_board():
            with page.expect_response('**/api/cooling/run',timeout=65000) as event:run.click()
            data=event.value.json()
            assert event.value.ok,data.get('error')
            expect(page.locator('#duct-origin')).to_contain_text('LOCAL CLI')
            return data
        pulse=solve_board()
        parts=pulse['snapshot']['cht']['junctions']
        junction=page.locator('#board-junction')
        paths=page.locator('#board-paths')
        expect(paths).to_contain_text('Cooling')
        junction.select_option('1')
        expect(paths).to_contain_text('At 25 s · 0 mW applied')
        expect(paths).to_contain_text('Board → U2')
        expect(paths).to_contain_text('U2 → Case')
        expect(paths).to_contain_text(f"Warming · {1000*parts[1]['storage']:.6g} mW")
        expect(page.locator('#mesh-entity')).to_have_value(str(parts[1]['point']))
        expect(page.locator('#mesh-section')).to_have_value('2')
        assert page.evaluate('document.documentElement.scrollWidth')<=390
        if args.screenshots:
            expect(page.locator('#notification')).to_be_hidden(timeout=8000)
            page.locator('#mesh-duct').screenshot(path=args.screenshots/'board-pulse.png')
            with page.expect_download() as event:page.locator('#snapshot-image').click()
            event.value.save_as(args.screenshots/'board-section.png')
        with page.expect_download() as event:page.locator('#export-json').click()
        saved=Path(event.value.path()).read_bytes()
        if args.screenshots:event.value.save_as(args.screenshots/'board-pulse.observatory.json')
        page.locator('#show-evidence').click()
        expect(page.locator('#dialog-content')).to_contain_text('Board and package junctions')
        for button,key,extension in [('duct-grid','field','vtr'),('duct-scene','scene','json')]:
            with page.expect_download() as event:page.locator('#'+button).click()
            assert event.value.suggested_filename=='board-upstream-pulse.'+extension
            assert Path(event.value.path()).read_bytes()==pulse['files'][key].encode()
        page.locator('#close-dialog').click()
        page.set_viewport_size({'width':1360,'height':900})
        page.locator('#board-load').select_option('downstream')
        page.locator('#board-drive').select_option('steady')
        solve_board()
        expect(junction).to_have_value('1')
        expect(paths).to_contain_text('Steady · 20 mW applied')
        expect(page.locator('#cht-history')).to_be_hidden()
        page.locator('#file-input').set_input_files({'name':'board.json','mimeType':'application/json','buffer':saved})
        expect(page.locator('#duct-origin')).to_contain_text('UNVERIFIED')
        junction.select_option('1')
        expect(paths).to_contain_text('Warming')
        with page.expect_download() as event:page.locator('#export-native-report').click()
        assert Path(event.value.path()).read_bytes()==pulse['snapshot']['cht_report'].encode()
        page.locator('#mesh-new-experiment').click()
        print('Compact board pulse, idle heat paths, reversed steady load and saved report passed.')
    if args.native_cooling or args.native_duct:
        run=page.locator('#run-cooling')
        example=page.locator('#cooling-case')
        page.set_viewport_size({'width':390,'height':844})
        example.select_option('heatsink-duct')
        expect(page.locator('#cooling-fan-input')).to_be_hidden()
        expect(run).to_have_text('Solve airflow and heat')
        def duct(speed):
            page.locator('#duct-speed').select_option(speed)
            with page.expect_response('**/api/cooling/run',timeout=65000) as event:run.click()
            data=event.value.json()
            assert event.value.ok,data.get('error')
            view=data['snapshot']['duct']
            expect(page.locator('#duct-peak')).to_contain_text(f"{view['peak']:.3f} K")
            expect(page.locator('#mesh-section')).to_have_value('1')
            expect(page.locator('#mesh-entity')).to_have_value(str(view['point']))
            expect(page.locator('#mesh-cooling')).to_be_hidden()
            assert page.evaluate('document.documentElement.scrollWidth')<=390
            return data
        low=duct('0.25')
        expect(page.locator('#board-junctions')).to_be_hidden()
        page.locator('#duct-fastest').click()
        expect(page.locator('#mesh-section')).to_have_value('2')
        expect(page.locator('#mesh-entity')).to_have_value(str(low['snapshot']['duct']['speedPoint']))
        expect(page.locator('#mesh-field option:checked')).to_contain_text('velocity_m_s · m/s')
        with page.expect_download() as event:page.locator('#snapshot-image').click()
        png=Path(event.value.path()).read_bytes()
        # The velocity scale must wrap beyond the four desktop caption
        # lines on this narrow canvas. Read the PNG's original IHDR height.
        assert png.startswith(b'\x89PNG')
        assert int.from_bytes(png[20:24],'big') > page.locator('#mesh-scene').evaluate('c => c.height')+124
        if args.screenshots:event.value.save_as(args.screenshots/'duct-air.png')
        page.locator('#duct-hotspot').click()
        expect(page.locator('#mesh-field option:checked')).to_contain_text('temperature_k · K')
        page.locator('#pin-baseline').click()
        high=duct('0.5')
        delta=high['snapshot']['duct']['peak']-low['snapshot']['duct']['peak']
        assert delta<0
        expect(page.locator('#duct-change')).to_contain_text(f'{delta:.3f} K')
        expect(page.locator('#mesh-change')).to_be_visible()
        if args.screenshots:
            expect(page.locator('#notification')).to_be_hidden(timeout=8000)
            page.locator('#mesh-duct').screenshot(path=args.screenshots/'duct-comparison.png')
            with page.expect_download() as event:page.locator('#snapshot-image').click()
            event.value.save_as(args.screenshots/'duct-heat.png')
        page.locator('#show-evidence').click()
        for button,key in [('duct-grid','field'),('duct-scene','scene')]:
            with page.expect_download() as event:page.locator('#'+button).click()
            assert Path(event.value.path()).read_bytes()==high['files'][key].encode()
        page.locator('#close-dialog').click()
        with page.expect_download() as event:page.locator('#export-native-report').click()
        assert Path(event.value.path()).read_bytes()==high['snapshot']['duct_report'].encode()
        with page.expect_download() as event:page.locator('#export-json').click()
        saved_duct=Path(event.value.path()).read_bytes()
        page.reload()
        page.locator('#file-input').set_input_files({'name':'saved.json','mimeType':'application/json','buffer':saved_duct})
        expect(page.locator('#duct-origin')).to_contain_text('UNVERIFIED')
        expect(page.locator('#duct-peak')).to_contain_text(f"{high['snapshot']['duct']['peak']:.3f} K")
        expect(page.locator('#mesh-entity')).to_have_value(str(high['snapshot']['duct']['point']))
        page.locator('#duct-fastest').click()
        expect(page.locator('#mesh-entity')).to_have_value(str(high['snapshot']['duct']['speedPoint']))
        expect(page.locator('#duct-change')).to_be_hidden()
        # The two original solver exports also open without a saved snapshot.
        page.locator('#file-input').set_input_files([
            {'name':'duct.vtr','mimeType':'application/octet-stream','buffer':high['files']['field'].encode()},
            {'name':'result.json','mimeType':'application/json','buffer':high['snapshot']['duct_report'].encode()}])
        expect(page.locator('#confirm-mesh-import')).to_be_disabled()
        page.locator('#import-length-unit').select_option('m')
        page.locator('#confirm-mesh-import').click()
        expect(page.locator('#duct-fastest')).to_have_text('Fastest fluid')
        expect(page.locator('#duct-origin')).to_contain_text('UNVERIFIED')
        expect(page.locator('#layer-details')).to_contain_text('1 · aluminium')
        expect(page.locator('#mesh-entity')).to_have_value(str(high['snapshot']['duct']['point']))
        with page.expect_download() as event:page.locator('#export-native-report').click()
        assert Path(event.value.path()).read_bytes()==high['snapshot']['duct_report'].encode()
        print('3D duct airflow, hot cell, original downloads and unverified replay passed. Solid peak change',delta,'K')
        expect(page.locator('#cht-history')).to_be_hidden()
        example.select_option('heated-wake')
        expect(page.locator('#duct-input')).to_be_hidden()
        expect(run).to_have_text('Solve heated wake')
        for model in ['wale','vreman']:
            page.locator('#wake-model').select_option(model)
            with page.expect_response('**/api/cooling/run') as event:run.click()
            data=event.value.json()
            assert event.value.ok,data.get('error')
            wake=data['snapshot']
            records=json.loads(wake['cht_report'])['transient']['records']
            expect(page.locator('#duct-origin')).to_contain_text(model.upper()+' · EXPLORATION ONLY')
            expect(page.locator('#mesh-play')).to_be_disabled()
            expect(page.locator('#channels')).to_contain_text('Record 40')
            page.locator('#cht-channel').select_option(label='Fluid kinetic energy (J)')
            page.locator('#trace').press('ArrowLeft')
            expect(page.locator('#channels')).to_contain_text('Record 39')
            energy,unit=page.locator('#channels').inner_text().split()[-2:]
            assert unit=='J' and float(energy)==records[-2]['kinetic_energy_j']
            expect(page.locator('#mesh-clock')).to_have_text('Final · 0.02 s')
            expect(page.locator('#mesh-entity')).to_have_value(str(wake['cht']['point']))
            page.locator('#cht-peak').click()
            expect(page.locator('#channels')).to_contain_text(str(records[-1]['max_solid_temperature_k'])+' K')
            assert page.evaluate('document.documentElement.scrollWidth')<=390
            with page.expect_download() as event:page.locator('#cht-save').click()
            rows=list(csv.reader(Path(event.value.path()).read_text().splitlines()))
            assert len(rows)==41 and len(rows[0])==8
            assert [float(r[-1]) for r in rows[1:]]==[r['kinetic_energy_j'] for r in records]
            if args.screenshots:
                event.value.save_as(args.screenshots/(model+'.csv'))
                page.locator('.signal-panel').screenshot(path=args.screenshots/(model+'-history.png'))
            with page.expect_download() as event:page.locator('#export-json').click()
            saved=Path(event.value.path()).read_bytes()
            if args.screenshots:event.value.save_as(args.screenshots/(model+'.observatory.json'))
        page.locator('#show-evidence').click()
        with page.expect_download() as event:page.locator('#duct-grid').click()
        assert event.value.suggested_filename==wake['title']
        assert Path(event.value.path()).read_bytes()==data['files']['field'].encode()
        page.locator('#close-dialog').click()
        page.set_viewport_size({'width':1600,'height':1250})
        page.locator('#file-input').set_input_files({'name':'wake.json','mimeType':'application/json','buffer':saved})
        expect(page.locator('#duct-origin')).to_contain_text('UNVERIFIED')
        expect(page.locator('#channels')).to_contain_text('Record 40')
        page.locator('#trace').click(position={'x':5,'y':55})
        expect(page.locator('#channels')).to_contain_text('Record 1 ·')
        expect(page.locator('#mesh-clock')).to_have_text('Final · 0.02 s')
        if args.screenshots:page.locator('.signal-panel').screenshot(path=args.screenshots/'desktop-history.png')
        load('time_s,pressure_pa\n0,1\n1,2','signal.csv')
        expect(page.locator('#cht-history')).to_be_hidden()
        print('WALE and Vreman history, final grid, record navigation, CSV and snapshot replay passed.')
        # Link the chart to real grids only when all 40 endpoints are present.
        page.set_viewport_size({'width':390,'height':844})
        example.select_option('heated-wake')
        page.locator('#wake-model').select_option('wale')
        page.locator('#wake-output').select_option('playback')
        expect(run).to_have_text('Solve 40 wake grids')
        def playback(power):
            page.locator('#wake-heat').select_option(power)
            with page.expect_response('**/api/cooling/run',timeout=65000) as event:run.click()
            data=event.value.json()
            assert event.value.ok,data.get('error')
            expect(page.locator('#mesh-clock')).to_have_text('0.5 ms')
            expect(page.locator('#mesh-speed')).to_have_value('0.005')
            expect(page.locator('#cht-channel')).to_have_value('probe')
            return data['snapshot']
        first=playback('0.25')
        page.locator('#pin-baseline').click()
        sequence=playback('0.5')
        frames=sequence['cht']['frames']
        entity=int(page.locator('#mesh-entity').input_value())
        mesh=sequence['mesh']
        hot=mesh['source_cells'][frames[-1]['point']]
        probe=mesh['source_cells'][entity]
        assert mesh['fields'][-1]['values'][0][entity]==0
        assert mesh['positions_m'][hot[1]]==mesh['positions_m'][probe[0]]
        expect(page.locator('#mesh-component')).to_have_value('0')
        assert page.evaluate('document.documentElement.scrollWidth')<=390
        def frame_image(name):
            with page.expect_download() as event:page.locator('#snapshot-image').click()
            if args.screenshots:event.value.save_as(args.screenshots/(name+'.png'))
            return Path(event.value.path()).read_bytes()
        initial=frame_image('wake-first')
        page.locator('#mesh-play').click()
        expect(page.locator('#mesh-clock')).to_have_text('20 ms',timeout=10000)
        expect(page.locator('#mesh-play')).to_have_text('▶ Play')
        expect(page.locator('#mesh-entity')).to_have_value(str(entity))
        assert initial!=frame_image('wake-last')
        with page.expect_download() as event:page.locator('#export-csv').click()
        rows=list(csv.reader(Path(event.value.path()).read_text().splitlines()))[1:]
        assert [float(row[0]) for row in rows]==sequence['mesh']['time_s']
        vx=[float(row[1]) for row in rows]
        assert vx==[v[3*entity] for v in mesh['fields'][1]['values']]
        assert vx[0]>0 and vx[-1]<0
        if args.screenshots:event.value.save_as(args.screenshots/'wake-velocity-x.csv')
        page.locator('#duct-fastest').click()
        expect(page.locator('#mesh-entity')).to_have_value(str(frames[-1]['speedPoint']))
        expect(page.locator('#mesh-component')).to_have_value('magnitude')
        page.locator('#wake-probe').click()
        expect(page.locator('#mesh-entity')).to_have_value(str(entity))
        expect(page.locator('#mesh-component')).to_have_value('0')
        page.locator('#cht-channel').select_option(label='Solid maximum (K)')
        page.locator('#trace').press('ArrowLeft')
        expect(page.locator('#mesh-clock')).to_have_text('19.5 ms')
        expect(page.locator('#channels')).to_contain_text('Record 39')
        delta=frames[-2]['peak']-first['cht']['frames'][-2]['peak']
        expect(page.locator('#duct-change')).to_contain_text(f'{delta:.6f} K')
        page.locator('#cht-peak').click()
        expect(page.locator('#mesh-clock')).to_have_text('20 ms')
        with page.expect_download() as event:page.locator('#export-json').click()
        replay=Path(event.value.path()).read_bytes()
        if args.screenshots:event.value.save_as(args.screenshots/'wake-40.observatory.json')
        page.set_viewport_size({'width':1600,'height':1250})
        page.locator('#file-input').set_input_files({'name':'replay.json','mimeType':'application/json','buffer':replay})
        expect(page.locator('#duct-origin')).to_contain_text('UNVERIFIED')
        expect(page.locator('#mesh-clock')).to_have_text('0.5 ms')
        if args.screenshots:
            expect(page.locator('#notification')).to_be_hidden(timeout=8000)
            page.locator('.signal-panel').screenshot(path=args.screenshots/'wake-reversal.png')
        page.locator('#mesh-next').click()
        expect(page.locator('#mesh-clock')).to_have_text('1 ms')
        page.locator('#duct-hotspot').click()
        expect(page.locator('#mesh-entity')).to_have_value(str(frames[1]['point']))
        expect(page.locator('#duct-peak')).to_contain_text(f"{frames[1]['peak']:.6f} K")
        if args.screenshots:page.locator('.signal-panel').screenshot(path=args.screenshots/'wake-probe.png')
        print('40 native grids, playback, linked clock, pinned deltas, probe CSV and saved sequence passed.')
        page.set_viewport_size({'width':390,'height':844})
        example.select_option('fin-airflow')
        expect(run).to_have_text('Compare 12 fin designs')
        def fin_study(limit):
            page.locator('#fin-airflow-limit').fill(limit)
            with page.expect_response('**/api/cooling/run',timeout=65000) as event:run.click()
            assert event.value.ok,event.value.json().get('error')
            expect(page.locator('.fin-map button')).to_have_count(9)
            return event.value.json()
        cases=fin_study('330')
        expect(page.locator('#activity')).to_contain_text('Fin comparison ready')
        expect(page.locator('#fin-recheck-index')).to_have_value('4')
        expect(page.locator('#fin-airflow-result')).to_contain_text('3 fins · 0.5 m/s')
        expect(page.locator('#fin-design-4')).to_contain_text('Selected')
        expect(page.locator('#dialog-content')).to_contain_text('fins merge')
        assert page.locator('#dialog').evaluate('d=>d.scrollWidth<=d.clientWidth')
        if args.screenshots:page.locator('#dialog').screenshot(path=args.screenshots/'fin-table.png')
        with page.expect_download() as event:page.get_by_text('Save study with fields',exact=True).click()
        bundle=Path(event.value.path()).read_bytes()
        assert json.loads(bundle)==cases
        if args.screenshots:event.value.save_as(args.screenshots/'fin-fields.json')
        with page.expect_download() as event:page.get_by_text('Comparison CSV',exact=True).click()
        designs=list(csv.DictReader(Path(event.value.path()).read_text().splitlines()))
        assert len(designs)==12 and designs[4]['outcome']=='Selected'
        assert designs[-1]['outcome']=='Refused' and designs[-1]['peak_k']==''
        if args.screenshots:event.value.save_as(args.screenshots/'fin-comparison.csv')
        page.locator('#fin-design-4').click()
        expect(page.locator('#fin-case')).to_contain_text('Selected at 330 K')
        expect(page.locator('#mesh-section')).to_have_value('0')
        expect(page.locator('#duct-origin')).to_contain_text('LOCAL CLI')
        expect(page.locator('#duct-peak')).to_contain_text(f"{float(designs[4]['peak_k']):.3f} K")
        frame_image('fin-section')
        page.locator('#pin-baseline').click()
        page.locator('#fin-table').click()
        page.locator('#fin-design-1').click()
        expect(page.locator('#fin-case')).to_contain_text('Over limit')
        delta=float(designs[1]['peak_k'])-float(designs[4]['peak_k'])
        expect(page.locator('#duct-change')).to_contain_text(f'+{delta:.3f} K')
        fin_study('300')
        expect(page.locator('#fin-airflow-result')).to_contain_text('No feasible design')
        expect(page.locator('.fin-map .chosen')).to_have_count(0)
        page.locator('#close-dialog').click()
        expect(page.locator('#fin-case')).to_contain_text('Over limit at 330 K')
        check=fin_study('325')
        coarse=json.loads(check['report'])['evaluations'][4]
        expect(page.locator('#fin-design-4')).to_contain_text('Over limit')
        page.locator('#fin-recheck-index').select_option('4')
        with page.expect_response('**/api/cooling/run',timeout=65000) as event:page.locator('#fin-recheck').click()
        finer=event.value.json()
        assert event.value.ok,finer.get('error')
        peak=json.loads(finer['report'])['sources'][0]['max_temperature_k']
        assert peak<325<coarse['constraints'][0]
        expect(page.locator('#fin-case')).to_contain_text('Meets limit at 325 K')
        expect(page.locator('#fin-case')).to_contain_text(f"change {peak-coarse['constraints'][0]:.3f} K")
        expect(page.locator('#mesh-section')).to_have_value('0')
        frame_image('fin-half')
        with page.expect_download() as event:page.locator('#export-json').click()
        if args.screenshots:event.value.save_as(args.screenshots/'fin-half.observatory.json')
        page.locator('#fin-table').click()
        expect(page.locator('#fin-design-4')).to_contain_text('Over limit')
        page.locator('#fin-recheck-index').select_option('10')
        expect(page.locator('#fin-three')).to_be_disabled()
        expect(page.locator('#fin-recheck')).to_be_enabled()
        page.locator('#fin-recheck-index').select_option('4')
        with page.expect_response('**/api/cooling/run',timeout=65000) as event:page.locator('#fin-three').click()
        triple=event.value.json()
        assert event.value.ok,triple.get('error')
        study=json.loads(triple['report'])
        assert study['fine_result']['sources'][0]['max_temperature_k']==peak
        assert triple['field']==finer['field']
        expect(page.locator('#dialog-content')).to_contain_text('over → meets → meets')
        expect(page.locator('#dialog-content')).to_contain_text('No GCI')
        assert page.locator('#dialog').evaluate('d=>d.scrollWidth<=d.clientWidth')
        if args.screenshots:page.locator('#dialog').screenshot(path=args.screenshots/'three-grids.png')
        with page.expect_download() as event:page.get_by_text('Selected values CSV',exact=True).click()
        rows=list(csv.DictReader(Path(event.value.path()).read_text().splitlines()))
        assert [int(r['cells']) for r in rows]==[768,2592,6144]
        assert [float(r['min_width_m']) for r in rows]==[.001,.002/3,.0005]
        assert [float(r['temperature_k']) for r in rows]==next(q['values'] for q in study['quantities'] if q['name']=='source:chip')
        if args.screenshots:event.value.save_as(args.screenshots/'three-grids.csv')
        page.locator('#close-dialog').click()
        with page.expect_download() as event:page.locator('#export-json').click()
        snapshot=Path(event.value.path()).read_bytes()
        if args.screenshots:event.value.save_as(args.screenshots/'three-grids.observatory.json')
        page.set_viewport_size({'width':1600,'height':1250})
        page.locator('#file-input').set_input_files({'name':'study.json','mimeType':'application/json','buffer':snapshot})
        expect(page.locator('#duct-origin')).to_contain_text('UNVERIFIED')
        page.locator('#grid-review').click()
        expect(page.locator('#dialog-content')).to_contain_text('Unverified import')
        with page.expect_download() as event:page.get_by_text('Original report',exact=True).click()
        assert Path(event.value.path()).read_bytes()==triple['report'].encode()
        if args.screenshots:event.value.save_as(args.screenshots/'three-grids.report.json')
        page.locator('#close-dialog').click()
        print('Three grid levels, same fine field, CSV and unverified report replay passed.')
        page.reload()
        page.locator('#file-input').set_input_files({'name':'designs.json','mimeType':'application/json','buffer':bundle})
        expect(page.locator('#dialog-content')).to_contain_text('Unverified import')
        expect(page.locator('#activity')).to_contain_text('Imported fin comparison')
        expect(page.locator('#fin-recheck')).to_have_count(0)
        page.locator('#fin-design-7').click()
        expect(page.locator('#fin-case')).to_contain_text('4 fins')
        expect(page.locator('#duct-origin')).to_contain_text('UNVERIFIED')
        with page.expect_download() as event:page.locator('#export-native-report').click()
        assert Path(event.value.path()).read_bytes()==cases['grids'][7]['report'].encode()
        page.locator('#file-input').set_input_files([
            {'name':key+'.json','mimeType':'application/json','buffer':cases[key].encode()} for key in ('report','source')])
        expect(page.locator('#dialog-content')).to_contain_text('no 3D fields')
        expect(page.locator('#activity')).to_contain_text('remain unverified')
        expect(page.locator('.fin-map button')).to_have_count(0)
        expect(page.locator('#fin-design-4')).to_contain_text('Selected')
        page.locator('#close-dialog').click()
        print('12 fin outcomes, over-limit field, pinned comparison, no-feasible study and imported replay passed.')
    if args.native_cooling:
        local_files={}
        def solve(name,speed=None,adaptive=False,placement=None,reservoir=None):
            example.select_option(name)
            if reservoir is not None:page.locator('#cooling-reservoir').fill(str(reservoir))
            if placement:page.locator('#cooling-placement').select_option(placement)
            if speed is not None:
                page.locator('#cooling-speed').fill(str(speed))
            if name in ('heatsink-fan','heatsink-natural'):
                page.locator('#cooling-fidelity').select_option('adaptive' if adaptive else 'auto')
            with page.expect_response('**/api/cooling/run',timeout=65000) as event:
                run.click()
            result=event.value.json()
            assert event.value.ok,result.get('error')
            snap=result['snapshot']
            local_files[snap['cooling']['run']]=result['files']
            title=name+(f'-{placement}' if placement else '')+(f'-{reservoir}K' if reservoir and reservoir!=293.15 else '')+(f'-{speed}pct' if speed is not None else '')+('-adaptive' if adaptive else '')+'.fsim'
            expect(page.locator('#run-list strong').first).to_contain_text(title)
            when='At 2 s' if name in ('cooling-transient','cooling-pulsed','pulse-design','heatsink-fan-pulse',
              'heatsink-fan-enthalpy','cooling-radiative-pulse','cooling-passive-pulse') else 'Steady'
            expect(page.locator('#run-list .run-kind').first).to_have_text(f"{when} · peak {snap['cooling']['peak']} K")
            expect(page.locator('#mesh-cooling')).to_contain_text(f"Peak {snap['cooling']['peak']} K")
            expect(run).to_be_enabled()
            return snap
        constant=solve('cooling-transient')
        page.locator('#pin-baseline').click()
        pulse=solve('cooling-pulsed')
        expect(page.locator('#baseline-label')).to_contain_text('cooling-transient.fsim')
        def temperatures(snap):
            return snap['mesh']['fields'][snap['cooling']['field']]['values'][0]
        delta=[a-b for a,b in zip(temperatures(pulse),temperatures(constant),strict=True)]
        page.locator('#mesh-probe-change').click()
        expect(page.locator('#mesh-change')).to_contain_text(f'{max(delta,key=abs)} K')
        with page.expect_download() as event:page.locator('#export-native-report').click()
        assert Path(event.value.path()).read_bytes()==pulse['cooling_report'].encode()
        page.set_viewport_size({'width':390,'height':844})
        assert page.evaluate('document.documentElement.scrollWidth')<=390
        page.reload()
        expect(page.locator('#run-list strong').first).to_contain_text('cooling-pulsed.fsim')
        expect(page.locator('#mesh-cooling')).to_contain_text(f"Peak {pulse['cooling']['peak']} K")
        print('Native plate comparison and restore passed. Largest difference',max(delta,key=abs),'K')
        page.locator('#pin-baseline').click()
        slow=solve('heatsink-fan',70)
        trade=page.locator('#cooling-trade')
        expect(trade).to_be_hidden()
        page.locator('#pin-baseline').click()
        fast=solve('heatsink-fan',90)
        def readings(snapshot):
            return {q['name']:q['value'] for q in json.loads(snapshot['cooling_report'])['qois']}
        a,b=readings(slow),readings(fast)
        for key,unit in [('temperature-max','K'),('pressure-drop','Pa'),('fan-power','W')]:
            expect(page.locator('#mesh-cooling')).to_contain_text(f'{b[key]} {unit}')
            expected=f'{b[key]-a[key]:+.6f}'.rstrip('0').rstrip('.')
            expect(trade).to_contain_text(expected+' '+unit)
        print('Heatsink 70% to 90%',a,b,trade.inner_text())
        assert page.evaluate('document.documentElement.scrollWidth')<=390
        page.locator('#show-evidence').click()
        with page.expect_download() as event:page.locator('#cooling-download').click()
        original=(ROOT.parent.parent/'examples/heatsink-fan/heatsink-fan.fsim').read_bytes()
        assert Path(event.value.path()).read_bytes()==original.replace(b':speed-ratio 0.7',b':speed-ratio 0.9')
        run_id=fast['cooling']['run']
        for key,suffix in [('field','field.vtu'),('html','report.html'),('evidence','fspkg')]:
            with page.expect_download() as event:page.locator('#cooling-'+key).click()
            assert event.value.suggested_filename==run_id+'.'+suffix
            assert Path(event.value.path()).read_bytes()==local_files[run_id][key].encode()
        page.locator('#close-dialog').click()
        page.locator('#cooling-speed').fill('200')
        run.click()
        expect(page.locator('#notification')).to_contain_text('cli-solve-conduction-airflow-card-domain',timeout=65000)
        expect(page.locator('#run-list strong').first).to_contain_text('90pct.fsim')
        expect(trade).to_be_visible()
        passive=solve('heatsink-natural')
        expect(page.locator('#cooling-fan-input')).to_be_hidden()
        expect(page.locator('#cooling-fan')).to_be_hidden()
        warmer=readings(passive)['temperature-max']-a['temperature-max']
        assert warmer>0
        expected=f'{warmer:+.6f}'.rstrip('0').rstrip('.')
        expect(trade).to_have_text('From pinned · peak '+expected+' K')
        print('Passive vs 70% fan',trade.inner_text())
        page.locator('#run-list button').nth(1).click()
        expect(trade).to_contain_text('fan input')
        page.locator('#clear-baseline').click()
        expect(trade).to_be_hidden()
        page.reload()
        expect(page.locator('#cooling-fan')).to_be_hidden()
        page.locator('#run-list button').nth(1).click()
        expect(page.locator('#cooling-fan')).to_contain_text(f"{b['fan-power']} W")
        expect(trade).to_be_hidden()
        page.locator('#show-evidence').click()
        expect(page.locator('#cooling-evidence,#cooling-field,#cooling-html,#cooling-download')).to_have_count(0)
        page.locator('#close-dialog').click()
        # A probability decision must never overwrite a nominal cooling field.
        example.select_option('heatsink-compliance')
        expect(page.locator('#cooling-target')).to_have_value('80')
        with page.expect_response('**/api/cooling/run',timeout=65000) as event:
            run.click()
        study=event.value.json()
        assert event.value.ok,study.get('error')
        dialog=page.locator('#dialog-content')
        expect(dialog).to_contain_text('Indeterminate · 80% target')
        expect(dialog).to_contain_text('8 of 8')
        expect(page.locator('#probability-samples tr')).to_have_count(9)
        expect(dialog).to_contain_text('Heat (W)')
        if args.screenshots:
            args.screenshots.mkdir(parents=True,exist_ok=True)
            page.locator('#dialog').screenshot(path=args.screenshots/'probability.png')
        with page.expect_download() as event:page.locator('#probability-report').click()
        original=Path(event.value.path()).read_bytes()
        assert original==study['report'].encode()
        with page.expect_download() as event:dialog.get_by_text('Download .fsim',exact=True).click()
        assert Path(event.value.path()).read_bytes()==study['source'].encode()
        page.locator('#close-dialog').click()
        page.locator('#cooling-target').select_option('50')
        with page.expect_request('**/api/cooling/run'):
            run.click()
        page.locator('#cancel-cooling').click()
        expect(page.locator('#notification')).to_contain_text('cancelled')
        page.locator('#cooling-last-study').click()
        expect(dialog).to_contain_text('Indeterminate · 80% target')
        def inspect_sample(kind,observation):
            number=observation['ordinal']+1
            with page.expect_response('**/api/cooling/run',timeout=65000) as event:
                dialog.get_by_role('button',name=f'Inspect {kind} field for sample {number}',exact=True).click()
            data=event.value.json()
            assert event.value.ok,data.get('error')
            field=data['snapshot']
            assert field['cooling']['run']==observation['run']
            assert max(temperatures(field))==observation['value_k']
            expect(page.locator('#layer-details')).to_contain_text(f'Sample {number} ·')
            expect(page.locator('#run-list strong').first).to_contain_text(observation['run'][:8])
            expect(run).to_be_enabled()
            return data['files']
        inspect_sample('steady',json.loads(study['report'])['observations'][0])
        page.locator('#run-list button').filter(has_text=fast['cooling']['run'][:8]).first.click()
        page.locator('#file-input').set_input_files({'name':'study.json','mimeType':'application/json','buffer':original})
        expect(dialog).to_contain_text('Unverified import')
        expect(dialog.locator('#probability-samples button')).to_have_count(0)
        expect(dialog).to_contain_text('Inputs in source order')
        expect(dialog).not_to_contain_text('70% fan')
        page.set_viewport_size({'width':390,'height':844})
        assert page.locator('#dialog').evaluate('el => el.scrollWidth <= el.clientWidth')
        page.locator('#close-dialog').click()
        expect(page.locator('#cooling-fan')).to_contain_text(f"{b['fan-power']} W")
        print('Heatsink probability study, cancellation, exact downloads and mobile reimport passed')
        posts=[]
        def observe_request(request):
            if request.method=='POST':posts.append(request.url)
        policy=page.locator('#cooling-target')
        policy.select_option('full')
        expect(run).to_have_text('Start with 8 samples')
        more=page.locator('#probability-continue')
        with page.expect_response('**/api/cooling/run',timeout=65000) as event:run.click()
        first=event.value.json()
        assert event.value.ok,first.get('error')
        expect(dialog).to_contain_text('Paused · 8 of 32')
        expect(dialog).to_contain_text('No decision yet')
        assert json.loads(first['report'])['observations']==json.loads(original)['observations']
        with page.expect_download() as event:page.locator('#probability-report').click()
        partial=Path(event.value.path()).read_bytes()
        assert partial==first['report'].encode()
        with page.expect_download() as event:dialog.get_by_text('Download .fsim',exact=True).click()
        full=Path(event.value.path()).read_bytes()
        assert full==(ROOT.parents[1]/'examples/heatsink-fan/heatsink-compliance.fsim').read_bytes()
        with page.expect_request('**/api/cooling/run'):more.click()
        page.locator('#cancel-cooling').click()
        expect(page.locator('#notification')).to_contain_text('cancelled')
        page.locator('#file-input').set_input_files({'name':'paused.json','mimeType':'application/json','buffer':partial})
        expect(dialog).to_contain_text('Unverified import')
        expect(dialog).to_contain_text('Paused · 8 of 32')
        expect(more).to_have_count(0)
        expect(dialog.locator('#probability-samples button')).to_have_count(0)
        page.locator('#close-dialog').click()
        policy.select_option('50')
        page.on('request',observe_request)
        page.locator('#file-input').set_input_files({'name':'renamed.fsim','mimeType':'text/plain','buffer':full})
        expect(policy).to_have_value('full')
        page.remove_listener('request',observe_request)
        assert not posts,posts
        page.locator('#cooling-last-study').click()
        with page.expect_response('**/api/cooling/run',timeout=65000) as event:more.click()
        twelve=event.value.json()
        assert event.value.ok,twelve.get('error')
        expect(dialog).to_contain_text('Paused · 12 of 32')
        interim=json.loads(twelve['report'])['observations']
        assert len(interim)==12 and interim[:8]==json.loads(partial)['observations']
        with page.expect_response('**/api/cooling/run',timeout=65000) as event:more.click()
        sixteen=event.value.json()
        assert event.value.ok,sixteen.get('error')
        expect(dialog).to_contain_text('Paused · 16 of 32')
        expect(more).to_be_visible()
        assert page.locator('#dialog').evaluate('el => el.scrollWidth <= el.clientWidth')
        if args.screenshots:page.locator('#dialog').screenshot(path=args.screenshots/'continued-study.png')
        rows=json.loads(sixteen['report'])['observations']
        assert len(rows)==16 and rows[:12]==interim
        sample9=rows[8]
        ninth=inspect_sample('steady',sample9)
        heat=page.locator('#cooling-heat')
        inlet=page.locator('#cooling-inlet')
        page.locator('#show-evidence').click()
        with page.expect_download() as event:page.locator('#cooling-download').click()
        draw=Path(event.value.path()).read_bytes()
        assert draw==ninth['project'].encode()
        page.on('request',observe_request)
        page.locator('#cooling-edit').click()
        expect(example).to_have_value('heatsink-fan')
        expect(heat).to_have_value(str(sample9['parameters'][0]))
        expect(inlet).to_have_value(str(sample9['parameters'][1]))
        expect(page.locator('#cooling-speed')).to_have_value('70')
        expect(page.locator('#run-list strong').first).to_contain_text(sample9['run'][:8])
        page.remove_listener('request',observe_request)
        assert not posts,posts
        if args.screenshots:
            expect(page.locator('#notification')).to_be_hidden(timeout=8000)
            example.locator('..').screenshot(path=args.screenshots/'operating-point.png')
        # Restore the base operating conditions before testing unrelated studies.
        load(local_files[fast['cooling']['run']]['project'],'original.fsim')
        expect(heat).to_have_value('3')
        expect(inlet).to_have_value('293.15')
        page.locator('#run-list button').filter(has_text=fast['cooling']['run'][:8]).first.click()
        print('Native checkpoint survived cancellation, read-only import and policy restoration. Sample 9 replayed.')
        page.on('request',observe_request)
        link=page.locator('#cooling-study-source')
        for preset in ('fan-case-design','power-design','pulse-design','pulse-peak','pulse-amplitude'):
            example.select_option(preset)
            with page.expect_download() as event:link.click()
            source=Path(event.value.path()).read_bytes()
            assert event.value.suggested_filename==preset+'.fsim'
            assert source==(ROOT.parents[1]/'examples/native-uncertainty'/(preset+'.fsim')).read_bytes()
            example.select_option('cooling-reference')
            expect(link).to_be_hidden()
            page.locator('#file-input').set_input_files({'name':'renamed.fsim','mimeType':'text/plain','buffer':source})
            expect(example).to_have_value(preset)
        page.remove_listener('request',observe_request)
        assert not posts,posts
        expect(page.locator('#cooling-fan')).to_contain_text(f"{b['fan-power']} W")
        print('All five cooling inputs downloaded and reopened by content without a solve')
        expect(run).to_have_text('Compare 8 peaks')
        with page.expect_response('**/api/cooling/run',timeout=65000) as event:
            run.click()
        pair=event.value.json()
        assert event.value.ok,pair.get('error')
        expect(dialog).to_contain_text('Synthetic heat capacity')
        expect(dialog).to_contain_text('Pulse (W)')
        expect(page.locator('#startup-samples tr')).to_have_count(9)
        assert page.locator('#startup-samples td').evaluate_all(
            """cells => cells.every(cell => {const range=document.createRange()
                range.selectNodeContents(cell)
                return range.getClientRects().length===1})""")
        peaks,finals=[json.loads(pair[key])['observations'] for key in ('peak','final')]
        gaps=[p['value_k']-f['value_k'] for p,f in zip(peaks,finals,strict=True)]
        expect(dialog).to_contain_text(f'Largest gap · {max(gaps):.6g} K at sample {gaps.index(max(gaps))+1}')
        assert page.locator('#dialog').evaluate('el => el.scrollWidth <= el.clientWidth')
        if args.screenshots:page.locator('#dialog').screenshot(path=args.screenshots/'startup.png')
        files=[]
        for key in ('final','peak'):
            with page.expect_download() as event:dialog.get_by_text(f'Download {key} JSON',exact=True).click()
            payload=Path(event.value.path()).read_bytes()
            assert payload==pair[key].encode()
            files.append({'name':event.value.suggested_filename,'mimeType':'application/json','buffer':payload})
        page.locator('#close-dialog').click()
        page.locator('#file-input').set_input_files(files)
        expect(dialog).to_contain_text('Unverified import')
        expect(dialog).to_contain_text('Input 1')
        expect(dialog).not_to_contain_text('Pulse (W)')
        page.locator('#close-dialog').click()
        page.locator('#cooling-last-startup').click()
        expect(dialog).to_contain_text('Largest gap')
        page.locator('#close-dialog').click()
        expect(page.locator('#cooling-fan')).to_contain_text(f"{b['fan-power']} W")
        print('Matched startup peaks, exact downloads, reversed mobile reimport and retained field passed')
        mode=page.locator('#cooling-adjoint')
        expect(mode).to_have_value('samples')
        mode.select_option('adjoint')
        with page.expect_download() as event:link.click()
        source=Path(event.value.path()).read_bytes()
        assert source==(ROOT.parents[1]/'examples/native-uncertainty/pulse-amplitude-adjoint.fsim').read_bytes()
        mode.select_option('samples')
        example.select_option('cooling-reference')
        expect(mode).to_be_hidden()
        posts.clear()
        page.on('request',observe_request)
        page.locator('#file-input').set_input_files({'name':'renamed.fsim','mimeType':'text/plain','buffer':source})
        expect(example).to_have_value('pulse-amplitude')
        expect(mode).to_have_value('adjoint')
        page.remove_listener('request',observe_request)
        assert not posts,posts
        with page.expect_response('**/api/cooling/run',timeout=65000) as event:run.click()
        adjusted=event.value.json()
        assert event.value.ok,adjusted.get('error')
        assert json.loads(adjusted['peak'])['observations']==peaks
        assert json.loads(adjusted['final'])['observations']==finals
        panel=page.locator('#startup-control')
        expect(panel).to_contain_text('+0.041751 K per watt')
        expect(panel).to_contain_text('+0.12174 K per kelvin')
        expect(panel).to_contain_text('Adjusted 294.607465 K')
        expect(panel).to_contain_text('standard error 0.013726 K')
        assert dialog.evaluate('el => el.scrollWidth <= el.clientWidth')
        if args.screenshots:dialog.screenshot(path=args.screenshots/'startup-adjoint.png')
        with page.expect_download() as event:dialog.get_by_text('Download peak JSON',exact=True).click()
        actual=Path(event.value.path()).read_bytes()
        assert actual==adjusted['peak'].encode()
        i=gaps.index(max(gaps))
        assert gaps[i]>0
        inspect_sample('final',finals[i])
        expect(page.locator('#layer-details')).to_contain_text(f"Sampled peak {peaks[i]['value_k']:.6f} K")
        expect(page.locator('#layer-details')).to_contain_text(f"Field at 2 s, maximum {finals[i]['value_k']:.6f} K")
        assert page.evaluate('document.documentElement.scrollWidth')<=390
        page.locator('#cooling-last-startup').click()
        samples=dialog.locator('#startup-samples')
        expect(samples.locator('button')).to_have_count(8)
        assert samples.evaluate('el => el.parentNode.scrollWidth <= el.parentNode.clientWidth')
        if args.screenshots:
            samples.evaluate("el => el.scrollIntoView({block:'center'})")
            page.locator('#dialog').screenshot(path=args.screenshots/'sample-fields.png')
        page.locator('#close-dialog').click()
        page.locator('#run-list button').filter(has_text=fast['cooling']['run'][:8]).first.click()
        page.locator('#file-input').set_input_files([files[0],{'name':'calibrated.json','mimeType':'application/json','buffer':actual}])
        expect(dialog).to_contain_text('Unverified import')
        expect(dialog.locator('#startup-samples button')).to_have_count(0)
        expect(panel).to_contain_text('per unit of pulse scale')
        expect(panel).not_to_contain_text('per watt')
        page.locator('#close-dialog').click()
        expect(page.locator('#cooling-fan')).to_contain_text(f"{b['fan-power']} W")
        print('Startup adjoint, original observations, renamed input and reversed reports passed')
        expect(page.locator('#cooling-mesh-input')).to_be_hidden()
        expect(page.locator('#cooling-gaps')).to_contain_text('discretization')
        page.locator('#pin-baseline').click()
        refined=solve('heatsink-fan',90,adaptive=True)
        result=refined['cooling']
        assert result['outcome']=='satisfied' and not result['missing']
        assert result['run']!=fast['cooling']['run']
        report=json.loads(refined['cooling_report'])
        q=next(q for q in report['qois'] if q['name']=='temperature-max')
        req=report['requirements'][0]
        remaining=round(req['nominal_margin']-req['required_margin']-q['total_budget'],6)
        expect(page.locator('#cooling-refinement')).to_contain_text(f"±{q['discretization_error']} K")
        expect(page.locator('#cooling-gaps')).to_contain_text(f"±{q['total_budget']} K")
        expect(page.locator('#cooling-gaps')).to_contain_text(f"{remaining} K")
        largest=max(report['budget_terms'],key=lambda t:t['value'])
        expect(page.locator('#cooling-gaps')).to_contain_text(f"{largest['kind'].replace('-',' ')} ±{largest['value']} K")
        expect(page.locator('#cooling-outcome')).to_contain_text('satisfied · Estimated')
        expect(page.locator('#baseline-label')).to_contain_text('90pct.fsim')
        expect(trade).to_contain_text('reported decision indeterminate → satisfied')
        assert page.evaluate('document.documentElement.scrollWidth')<=390
        if args.screenshots:
            page.locator('#mesh-cooling').screenshot(path=args.screenshots/'adaptive.png')
        page.locator('#show-evidence').click()
        with page.expect_download() as event:page.locator('#cooling-download').click()
        assert event.value.suggested_filename=='heatsink-fan-90pct-adaptive.fsim'
        adaptive_source=Path(event.value.path()).read_bytes()
        assert adaptive_source==local_files[fast['cooling']['run']]['project'].replace(
            ':fidelity "auto"',':fidelity "adaptive"').encode()
        page.locator('#close-dialog').click()
        with page.expect_download() as event:page.locator('#export-native-report').click()
        assert Path(event.value.path()).read_bytes()==refined['cooling_report'].encode()
        page.reload()
        expect(page.locator('#cooling-refinement')).to_contain_text(f"±{q['discretization_error']} K")
        print('Adaptive fan, full uncertainty budget and estimated margin',q['total_budget'],remaining)
        # After reload there is no live study. Review follows the latest import.
        for count,report in [(8,partial.decode()),(12,twelve['report']),(16,sixteen['report'])]:
            load(report,f'paused-{count}.json')
            expect(dialog).to_contain_text(f'Paused · {count} of 32')
            page.locator('#close-dialog').click()
        page.locator('#cooling-last-study').click()
        expect(dialog).to_contain_text('Paused · 16 of 32')
        expect(dialog).to_contain_text('Unverified import')
        expect(more).to_have_count(0)
        page.locator('#close-dialog').click()
        solve('heatsink-natural',adaptive=True)
        expect(page.locator('#cooling-refinement')).to_contain_text('Mesh error allowance')
        expect(page.locator('#cooling-outcome')).to_contain_text('indeterminate')
        expect(page.locator('#cooling-gaps')).to_contain_text('roundoff')
        expect(page.locator('#cooling-gaps')).not_to_contain_text('All eight')
        page.locator('#run-list button').nth(2).click()
        expect(page.locator('#cooling-refinement')).to_be_hidden()
        sizing=page.locator('#cooling-sizing')
        expect(sizing).to_be_hidden()
        for name in ('fan-case-design','pulse-design','power-design'):
            snap=solve(name)
            expect(page.locator('#cooling-mesh-input')).to_be_hidden()
            expect(page.locator('#cooling-fan-input')).to_be_hidden()
            expect(page.locator('#cooling-outcome')).to_contain_text('indeterminate')
            details=json.loads(snap['cooling_design'])
            selected=details['selected']
            assert selected['run']==snap['cooling']['run']
            if name=='fan-case-design':
                expect(sizing).to_contain_text('60% fan speed')
                expect(sizing).to_contain_text(details['selected_operating_case'])
            elif name=='pulse-design':
                expect(sizing).to_contain_text('60 W for 0.25 s')
                expect(sizing).to_contain_text('warm-intake')
                expect(page.locator('#cooling-endpoint')).to_contain_text('Final field at 2 s')
            else:
                expect(sizing).to_contain_text(f"{selected['power_w']} W")
                expect(sizing).to_contain_text(f"{selected['power_w']+details['bracket_width_w']} W")
            assert page.evaluate('document.documentElement.scrollWidth')<=390
            page.locator('#show-evidence').click()
            rows=page.locator('#cooling-candidates tr')
            expect(rows).to_have_count(1+details['evaluations_completed'])
            expect(rows.locator('button')).to_have_count(details['evaluations_completed']-1)
            expect(rows.filter(has_text='Selected')).to_have_count(1)
            expect(rows.filter(has_text='Selected')).to_contain_text(f"{selected['temperature_k']:.6f}")
            if name=='power-design':
                expect(page.locator('#cooling-candidates')).to_contain_text('Above limit')
            if name=='pulse-design':
                expect(dialog).to_contain_text('At 1× the heater delivers 20 W')
                expect(rows.nth(3).locator('td')).to_have_text(['293.15','295.959563 at 0.25 s','295.663595 at 2 s'])
                expect(rows.nth(4).locator('td')).to_have_text(['303.15','296.872507 at 2 s','296.872507 at 2 s'])
            assert page.locator('#cooling-candidates').evaluate('table => table.offsetWidth <= table.parentElement.clientWidth')
            assert page.locator('#dialog').evaluate('el => el.scrollWidth <= el.clientWidth')
            if args.screenshots:
                page.locator('#dialog').screenshot(path=args.screenshots/(name+'.png'))
            with page.expect_download() as event:page.locator('#cooling-download').click()
            assert Path(event.value.path()).read_bytes()==local_files[selected['run']]['project'].encode()
            with page.expect_download() as event:page.locator('#cooling-design-input').click()
            assert Path(event.value.path()).read_bytes()==(ROOT.parents[1]/'examples/native-uncertainty'/(name+'.fsim')).read_bytes()
            page.locator('#close-dialog').click()
            with page.expect_download() as event:page.locator('#export-json').click()
            assert json.loads(Path(event.value.path()).read_bytes())['cooling_design']==snap['cooling_design']
            page.reload()
            expect(sizing).to_contain_text('Nominal choice')
            if name=='pulse-design':
                expect(sizing).to_contain_text('3× the original pulse')
                expect(sizing).not_to_contain_text('60 W')
            page.locator('#show-evidence').click()
            expect(dialog).to_contain_text('Unverified saved data')
            expect(page.locator('#cooling-design-input')).to_have_count(0)
            expect(rows.locator('button')).to_have_count(0)
            expect(rows).to_have_count(1+details['evaluations_completed'])
            with page.expect_download() as event:page.locator('#cooling-design-report').click()
            assert Path(event.value.path()).read_bytes()==snap['cooling_design'].encode()
            page.locator('#close-dialog').click()
            print('Sizing, selected project and restored history passed',name,details['evaluations_completed'])
        page.locator('#run-list button').nth(3).click()
        expect(sizing).to_be_hidden()
        run_id=selected['run']
        page.locator('#file-input').set_input_files([
            {'name':run_id+'.report.json','mimeType':'application/json','buffer':snap['cooling_report'].encode()},
            {'name':details['study_id']+'.json','mimeType':'application/json','buffer':snap['cooling_design'].encode()},
            {'name':run_id+'.field.vtu','mimeType':'application/xml','buffer':local_files[run_id]['field'].encode()}])
        page.locator('#import-length-unit').select_option('m')
        page.locator('#confirm-mesh-import').click()
        expect(sizing).to_contain_text(f"{selected['power_w']} W")
        expect(page.locator('#mesh-cooling')).to_contain_text('UNVERIFIED')
        page.locator('#show-evidence').click()
        expect(rows).to_have_count(1+details['evaluations_completed'])
        expect(page.locator('#cooling-download')).to_have_count(0)
        print('Reopened sizing, report and raw field without the solver')
        page.locator('#close-dialog').click()
        page.set_viewport_size({'width':390,'height':844})
        center=solve('heatsink-fan-chip',70,placement='center')
        expect(page.locator('#cooling-mesh-input')).to_be_hidden()
        expect(page.locator('#cooling-fan')).to_be_hidden()
        page.locator('#pin-baseline').click()
        edge=solve('heatsink-fan-chip',70,placement='edge')
        expect(page.locator('#cooling-hotspot')).to_contain_text('38, 30, 0 → 44, 0, 0')
        rise=edge['cooling']['peak']-center['cooling']['peak']
        expect(trade).to_have_text(f'From pinned · peak {rise:+.6f} K')
        change=max((a-b for a,b in zip(temperatures(edge),temperatures(center),strict=True)),key=abs)
        assert change>rise>0
        page.locator('#mesh-probe-change').click()
        expect(page.locator('#mesh-change-value')).to_contain_text(f'{change} K')
        page.locator('#cooling-peak').click()
        expect(page.locator('#mesh-entity')).to_have_value(str(edge['cooling']['point']))
        assert page.evaluate('document.documentElement.scrollWidth')<=390
        if args.screenshots:page.locator('#mesh-cooling').screenshot(path=args.screenshots/'chip-placement.png')
        page.locator('#clear-baseline').click()
        expect(page.locator('#cooling-hotspot')).not_to_contain_text('→')
        print('Chip placement, matched-point change and peak movement passed',rise,change)
        page.locator('#show-evidence').click()
        with page.expect_download() as event:page.locator('#cooling-download').click()
        edge_source=Path(event.value.path()).read_bytes()
        page.locator('#close-dialog').click()
        capacity=solve('heatsink-fan-pulse',70)
        expect(page.locator('#cooling-chip-input')).to_be_hidden()
        expect(page.locator('#cooling-endpoint')).to_contain_text('Temporal error estimate ±')
        page.locator('#pin-baseline').click()
        latent=solve('heatsink-fan-enthalpy',70)
        delta=latent['cooling']['peak']-capacity['cooling']['peak']
        expect(trade).to_contain_text(f'peak {delta:+.6f} K')
        expect(page.locator('#cooling-endpoint')).to_contain_text('unavailable')
        expect(page.locator('#cooling-peak')).to_contain_text('Probe one maximum')
        uniform=f"All {len(temperatures(latent))} vertices share the same temperature."
        expect(page.locator('#cooling-hotspot')).to_have_text(uniform)
        assert page.evaluate('document.documentElement.scrollWidth')<=390
        if args.screenshots:page.locator('#mesh-cooling').screenshot(path=args.screenshots/'latent-heat.png')
        page.locator('#show-evidence').click()
        expect(dialog).to_contain_text('Temperature alone cannot determine liquid fraction')
        with page.expect_download() as event:page.locator('#cooling-download').click()
        assert Path(event.value.path()).read_bytes()==(ROOT.parents[1]/'examples/heatsink-fan/heatsink-fan-enthalpy.fsim').read_bytes()
        page.locator('#close-dialog').click()
        page.reload()
        expect(page.locator('#cooling-hotspot')).to_have_text(uniform)
        expect(page.locator('#cooling-endpoint')).to_contain_text('unavailable')
        print('Latent plateau, retained comparison, source download and restored field passed',delta)
        def reopen_project(payload):
            page.locator('#file-input').set_input_files({'name':'renamed.fsim','mimeType':'text/plain','buffer':payload})
        posts.clear()
        page.on('request',observe_request)
        reopen_project(adaptive_source)
        expect(example).to_have_value('heatsink-fan')
        expect(page.locator('#cooling-speed')).to_have_value('90')
        expect(page.locator('#cooling-fidelity')).to_have_value('adaptive')
        reopen_project(edge_source.replace(b':watts 3.0',b':watts 6.0'))
        expect(page.locator('#notification')).to_contain_text('Import refused')
        expect(example).to_have_value('heatsink-fan')
        expect(page.locator('#cooling-speed')).to_have_value('90')
        reopen_project(edge_source)
        expect(example).to_have_value('heatsink-fan-chip')
        expect(page.locator('#cooling-placement')).to_have_value('edge')
        expect(page.locator('#cooling-speed')).to_have_value('70')
        expect(page.locator('#cooling-hotspot')).to_have_text(uniform)
        page.remove_listener('request',observe_request)
        assert not posts,posts
        with page.expect_response('**/api/cooling/run',timeout=65000) as event:
            run.click()
        replay=event.value.json()
        assert event.value.ok,replay.get('error')
        assert replay['files']['project'].encode()==edge_source
        assert replay['snapshot']['cooling']['run']==edge['cooling']['run']
        assert replay['files']['field']==local_files[edge['cooling']['run']]['field']
        expect(page.locator('#cooling-hotspot')).to_contain_text('44, 0, 0')
        print('Renamed adaptive and chip projects restored. Explicit replay reproduced the run and field.')
        selected=solve('pulse-design')
        other=json.loads(selected['cooling_design'])['case_evaluations'][2]['observation']
        page.locator('#pin-baseline').click()
        page.locator('#show-evidence').click()
        with page.expect_response('**/api/cooling/run',timeout=65000) as event:
            page.get_by_role('button',name='Inspect field for 3× cool-intake').click()
        result=event.value.json()
        assert event.value.ok,result.get('error')
        trial=result['snapshot']
        assert trial['cooling']['run']==other['run']
        assert max(temperatures(trial))==other['final_temperature_k']<other['temperature_k']
        expect(page.locator('#run-list strong').first).to_contain_text(other['run'][:8])
        expect(page.locator('#baseline-label')).to_contain_text(selected['cooling']['run'][:8])
        expect(sizing).to_be_hidden()
        delta=trial['cooling']['peak']-selected['cooling']['peak']
        expect(trade).to_contain_text(f'peak {delta:+.6f} K')
        page.locator('#show-evidence').click()
        expect(dialog).to_contain_text('Sampled peak 295.959563 K at 0.25 s. Field at 2 s.')
        expect(page.locator('#cooling-design-report')).to_have_count(0)
        page.locator('#close-dialog').click()
        page.locator('#run-list button').nth(1).click()
        expect(sizing).to_contain_text('warm-intake')
        print('Trial replay retained the selected pulse. Final field peak difference',delta,'K')
        rates=page.locator('#cooling-radiation')
        expect(rates).to_be_hidden()
        solve('cooling-radiation-only')
        expect(rates).to_contain_text('Steady · outward radiation 5 W · convection 0 W')
        page.locator('#pin-baseline').click()
        fixed=solve('cooling-radiation')
        expect(rates).to_contain_text('32.71%')
        expect(trade).to_contain_text('radiation -3.364636 W · convection +3.364636 W')
        assert fixed['cooling']['radiation']['storage'] is None
        solve('cooling-natural-radiation')
        expect(page.locator('#cooling-refinement')).to_contain_text('Adaptive')
        solve('cooling-radiative-pulse')
        expect(trade).to_be_hidden()
        page.locator('#pin-baseline').click()
        passive=solve('cooling-passive-pulse')
        expect(rates).to_contain_text('At 2 s · outward radiation')
        expect(rates).to_contain_text('Storage rate -0.880685 W')
        expect(trade).to_contain_text('radiation +0.578804 W')
        expect(page.locator('#cooling-outcome')).to_contain_text('indeterminate')
        assert page.evaluate('document.documentElement.scrollWidth')<=390
        if args.screenshots:page.locator('#mesh-cooling').screenshot(path=args.screenshots/'passive-pulse.png')
        saved=rates.inner_text()
        page.locator('#show-evidence').click()
        with page.expect_download() as event:page.locator('#cooling-download').click()
        source=Path(event.value.path()).read_bytes()
        assert source==(ROOT.parents[1]/'data/reference-project/cooling-passive-pulse.fsim').read_bytes()
        page.locator('#close-dialog').click()
        page.reload()
        expect(rates).to_have_text(saved)
        reopen_project(source)
        expect(example).to_have_value('cooling-passive-pulse')
        solve('cooling-radiation',reservoir=270)
        expect(rates).to_contain_text('inward convection 157.303 W')
        page.locator('#pin-baseline').click()
        solve('cooling-radiation',reservoir=350)
        expect(rates).to_contain_text('inward radiation 559.561 W')
        expect(trade).to_contain_text('radiation -721.864117 W')
        if args.screenshots:page.locator('#mesh-cooling').screenshot(path=args.screenshots/'warm-surroundings.png')
        page.locator('#show-evidence').click()
        with page.expect_download() as event:page.locator('#cooling-download').click()
        warm=Path(event.value.path()).read_bytes()
        page.locator('#close-dialog').click()
        reopen_project(source)
        expect(page.locator('#cooling-reservoir')).to_have_value('293.15')
        reopen_project(warm)
        expect(page.locator('#cooling-reservoir')).to_have_value('350')
        solve('cooling-pulsed')
        expect(page.locator('#cooling-reservoir-input')).to_be_hidden()
        expect(rates).to_be_hidden()
        print('All five gray surface cases passed. Restored pulse rates',passive['cooling']['radiation'])
        # No live study or in-memory files remain after reload.
        page.reload()
        posts.clear()
        page.on('request',observe_request)
        reopen_project(draw)
        expect(example).to_have_value('heatsink-fan')
        expect(heat).to_have_value(str(sample9['parameters'][0]))
        expect(inlet).to_have_value(str(sample9['parameters'][1]))
        heat.fill('3.51')
        run.click()
        assert heat.evaluate('el => el.validity.rangeOverflow')
        page.remove_listener('request',observe_request)
        assert not posts,posts
        heat.fill(str(sample9['parameters'][0]))
        with page.expect_response('**/api/cooling/run',timeout=65000) as event:run.click()
        repeated=event.value.json()
        assert event.value.ok,repeated.get('error')
        assert repeated['files']['project'].encode()==draw
        assert repeated['files']['field']==ninth['field']
        assert repeated['snapshot']['cooling']['run']==sample9['run']
        expect(page.locator('#run-list strong').first).to_contain_text(sample9['run'][:8])
        page.locator('#pin-baseline').click()
        expect(page.locator('#baseline-label')).to_contain_text(sample9['run'][:8])
        page.locator('#cooling-speed').fill('90')
        with page.expect_response('**/api/cooling/run',timeout=65000) as event:run.click()
        changed=event.value.json()
        assert event.value.ok,changed.get('error')
        assert changed['files']['project'].encode()==draw.replace(b':speed-ratio 0.7',b':speed-ratio 0.9')
        assert max(temperatures(changed['snapshot']))<sample9['value_k']
        expect(trade).to_contain_text('pressure drop +')
        assert page.evaluate('document.documentElement.scrollWidth')<=390
        print('Sample 9 reopened exactly. At 90% fan the peak fell from',sample9['value_k'],'to',max(temperatures(changed['snapshot'])))
    assert not errors,errors
    browser.close()
print('Mesh browser checks passed. In-memory assets: '+str(args.in_memory)+'. Cooling export checked: '+str(bool(args.cooling_report)))
