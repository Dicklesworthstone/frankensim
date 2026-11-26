// Canonical 3D Commercial Kitchen Exemplars gallery (KM10.10):
// displays all 5 canonical archetypes with committed floorplan renders, raw-receipt
// conservation/zero-collision scorecards, and direct Kitchen Studio deep links.
import { DATA, h, getJSON, badge, chip, fmt, disclaimerCallout } from './store.js';

export function title() {
  return 'Canonical 3D Exemplars';
}

function exemplarMetricsRow(ex) {
  const g = ex.geometry;
  const c = ex.conservation;
  const col = ex.collision;
  const chips = [];
  if (g) {
    chips.push(chip(`${g.fixture_count} fixtures`, g.passed ? 'in' : 'out'));
    chips.push(chip(`${fmt.num(g.triangle_count, 0)} tris`, g.passed ? 'in' : 'out'));
    if (g.room_shell_m && g.room_shell_m.width_m) {
      chips.push(chip(`${g.room_shell_m.width_m}×${g.room_shell_m.depth_m} m`, 'wave'));
    }
  } else {
    chips.push(chip('geometry: ungraded', 'na'));
  }
  if (c) {
    chips.push(chip(`G0 ${fmt.sci(c.max_defect_rel)}`, c.passed ? 'in' : 'out'));
  } else {
    chips.push(chip('G0 conservation: ungraded', 'na'));
  }
  if (col) {
    chips.push(
      chip(
        `pen ${fmt.num(col.max_penetration_mm, 2)} mm · ROM ${col.joint_rom_violations} · skate ${fmt.num(col.max_stance_foot_skate_mm, 2)} mm`,
        col.passed ? 'in' : 'out'
      )
    );
  } else {
    chips.push(chip('zero-collision: ungraded', 'na'));
  }
  return h('div.null-strip', null, chips);
}

function exemplarCard(ex) {
  const thumb = ex.thumbnail
    ? h('img.exemplar-thumb', {
        src: DATA + ex.thumbnail,
        alt: `${ex.title} top-down orthographic floorplan render`,
        loading: 'lazy',
      })
    : h(
        'div.exemplar-thumb-empty',
        null,
        'No committed floorplan render at this revision — marked honestly as ungraded.'
      );

  const refusals =
    ex.has_red_refusal && Array.isArray(ex.refusals) && ex.refusals.length
      ? h(
          'div.note.refusal-box',
          { role: 'alert' },
          h('strong', null, 'RED AUDIT REFUSAL — VERDICT FORCED TO OFF'),
          h(
            'ul.small',
            null,
            ex.refusals.map((r) => h('li', null, chip(r.code, 'refusal'), ' ', r.detail || ''))
          )
        )
      : null;

  const blake3Short =
    ex.geometry && ex.geometry.glb_blake3_hex
      ? `GLB BLAKE3: ${ex.geometry.glb_blake3_hex.slice(0, 16)}…`
      : 'GLB digest pending committed receipt';

  return h(
    `article.panel.exemplar-card${ex.has_red_refusal ? '.has-refusal' : ''}`,
    { id: `exemplar-${ex.id}` },
    h(
      'div.titlerow',
      null,
      h('h2', null, ex.title),
      badge(ex.badge, ex.label),
      chip(ex.archetype_id, 'wave')
    ),
    h('p.small.muted', null, ex.subtitle),
    thumb,
    h('p', null, ex.summary || ''),
    ex.hand_authored_status_overridden
      ? h('p.small.warn-text', null, 'Note: hand-authored pass flag was overridden by raw numerical receipt recomputation.')
      : null,
    refusals,
    exemplarMetricsRow(ex),
    h(
      'div.exemplar-footer',
      null,
      h('code.small.muted', null, blake3Short),
      h(
        'a.btn.primary',
        { href: ex.studio_href, 'data-studio-exemplar': ex.studio_slug },
        'Open in 3D Kitchen Studio →'
      )
    )
  );
}

export async function render(root) {
  const doc = await getJSON('exemplars.json');
  const exemplars = doc.exemplars || [];

  const intro = h(
    'section.hero-intro',
    null,
    h('p.eyebrow', null, 'KM10.10 · Canonical 3D Commercial Kitchen Exemplars'),
    h('h1', null, 'Five dimension-accurate 3D commercial kitchens'),
    h(
      'p.lede',
      null,
      'Every exemplar pairs a headless Blender 5.3 glTF 2.0 scene, a canonical fs.kitchen.scene3d.v1 manifest, and a KM6.3 .fsim assembly with physics-coupled multi-epoch G0 conservation and zero-collision staff motion audits. ',
      'All scorecard badges are recomputed directly from raw geometry and diagnostic receipts — never hand-authored.'
    )
  );

  root.replaceChildren(
    intro,
    disclaimerCallout(),
    h('div.exemplar-grid', null, exemplars.map(exemplarCard))
  );
}
