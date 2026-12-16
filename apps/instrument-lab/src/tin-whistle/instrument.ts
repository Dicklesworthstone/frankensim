import * as T from "three";
import {
  BORE_NODES,
  BORE_START,
  HALF_WIDTH_IDX,
  HOLE_FLOW_START,
  HOLES,
  JET_POINTS,
  JET_START,
  LIFT_START,
  type WhistleGeometry,
} from "./engine";

// Coordinate scaling: meters -> millimeters in Three.js world space, centered on bore midpoint.
const MM = 1000;

interface Plume {
  mesh: T.Mesh;
  mat: T.MeshBasicMaterial;
  baseY: number;
  dirY: number;
  dirX: number;
}

interface ForceArrow3D {
  group: T.Group;
  shaft: T.Mesh;
  head: T.Mesh;
  mat: T.MeshBasicMaterial;
  axis: T.Vector3;
  anchor: T.Vector3;
}

export interface WhistleSceneModel {
  group: T.Group;
  originOffsetMm: number;
  setCutaway(cutaway: boolean): void;
  update(s: Float32Array, geom: WhistleGeometry): void;
  dispose(): void;
}

/**
 * Construct the 3D Clare D Tin Whistle directly from the Rust-exported Davies (2006)
 * geometry (12.2 mm ID / 12.8 mm OD brass tube, 6 measured drilled finger holes,
 * 59 mm molded fipple with 2.00->1.48 mm tapered windway, 5.3x8.0 mm window,
 * 25 deg beveled 11 mm labium wedge, and 8 mm upstream pocket), plus live
 * physics visualizations driven strictly by solver telemetry.
 */
export function buildWhistleModel(g: WhistleGeometry): WhistleSceneModel {
  const group = new T.Group();
  const originOffsetMm = -0.5 * (g.length - 0.0272) * MM;
  const xMm = (xMeters: number) => xMeters * MM + originOffsetMm;

  const brassMat = new T.MeshStandardMaterial({
    color: 0xd8a94a,
    metalness: 0.88,
    roughness: 0.24,
    side: T.DoubleSide,
  });
  const brassInnerMat = new T.MeshStandardMaterial({
    color: 0x8e6b2b,
    metalness: 0.72,
    roughness: 0.42,
    side: T.DoubleSide,
  });
  const fippleMat = new T.MeshStandardMaterial({
    color: 0x164a3e, // Classic Irish Clare emerald-slate molded plastic fipple
    metalness: 0.08,
    roughness: 0.34,
    side: T.DoubleSide,
  });
  const fippleCutMat = new T.MeshStandardMaterial({
    color: 0x0f322a,
    metalness: 0.05,
    roughness: 0.48,
    side: T.DoubleSide,
  });
  const fingerMat = new T.MeshStandardMaterial({
    color: 0xf0c9a2,
    roughness: 0.65,
    metalness: 0.02,
    transparent: true,
    opacity: 0.72,
  });

  // ------------------------------------------------------------------
  // 1. Hollow brass tube (xBrassStart .. length), split into back shell
  //    (always visible) and front shell (hidden in Cutaway / Labium view)
  //    with recessed tone-hole chimneys at all 6 measured Davies stations.
  // ------------------------------------------------------------------
  const brassLenMm = g.brassLength * MM;
  const brassMidX = xMm(g.xBrassStart + 0.5 * g.brassLength);
  const rOut = g.brassOuterRadius * MM;
  const rIn = g.boreRadius * MM;

  const makeHalfShell = (thetaStart: number, thetaLen: number, r: number, mat: T.Material) => {
    const geo = new T.CylinderGeometry(r, r, brassLenMm, 36, 1, true, thetaStart, thetaLen);
    geo.rotateZ(-Math.PI / 2);
    const m = new T.Mesh(geo, mat);
    m.position.x = brassMidX;
    return m;
  };

  // Back half (z <= 0) stays solid in cutaway; front half (z >= 0) opens up cleanly.
  const brassBackOuter = makeHalfShell(Math.PI, Math.PI, rOut, brassMat);
  const brassBackInner = makeHalfShell(Math.PI, Math.PI, rIn, brassInnerMat);
  const brassFrontOuter = makeHalfShell(0, Math.PI, rOut, brassMat);
  const brassFrontInner = makeHalfShell(0, Math.PI, rIn, brassInnerMat);

  // Open foot brass rim ring (0.30 mm exact wall thickness).
  const footRingGeo = new T.RingGeometry(rIn, rOut, 40);
  footRingGeo.rotateY(Math.PI / 2);
  const footRing = new T.Mesh(footRingGeo, brassMat);
  footRing.position.x = xMm(g.length);

  group.add(brassBackOuter, brassBackInner, brassFrontOuter, brassFrontInner, footRing);

  // Six measured drilled tone holes (dark bore opening + chamfered brass rim + articulated finger pads).
  const holeDarkMat = new T.MeshBasicMaterial({ color: 0x070a0d, side: T.DoubleSide });
  const holeRimMat = new T.MeshStandardMaterial({
    color: 0xe6bf65,
    metalness: 0.92,
    roughness: 0.18,
  });

  const fingers: T.Mesh[] = [];
  const holePlumes: Plume[] = [];

  for (let j = 0; j < HOLES; j++) {
    const h = g.holes[j]!;
    const hx = xMm(h.x);
    const hr = h.radius * MM;

    // Dark recessed circular opening conforming slightly to top of cylinder.
    const holeDisc = new T.Mesh(new T.CylinderGeometry(hr, hr, 0.7, 24), holeDarkMat);
    holeDisc.position.set(hx, rOut - 0.18, 0);
    group.add(holeDisc);

    // Subtle metallic drilled rim bevel around each brass hole.
    const rim = new T.Mesh(new T.TorusGeometry(hr + 0.08, 0.16, 10, 28), holeRimMat);
    rim.rotation.x = Math.PI / 2;
    rim.position.set(hx, rOut + 0.04, 0);
    group.add(rim);

    // Translucent fingertip pad that smoothly seals/lifts using the exact solver `lifts[j]`.
    const fingerGeo = new T.SphereGeometry(hr * 1.48, 20, 14);
    fingerGeo.scale(1.18, 0.48, 1.05);
    const finger = new T.Mesh(fingerGeo, fingerMat.clone());
    finger.position.set(hx, rOut + 1.4, 0);
    group.add(finger);
    fingers.push(finger);

    // Acoustic radiation plume above each open tone hole.
    const plumeMat = new T.MeshBasicMaterial({
      color: 0x7ef2d4,
      transparent: true,
      opacity: 0,
      depthWrite: false,
      blending: T.AdditiveBlending,
      side: T.DoubleSide,
    });
    const plumeGeo = new T.ConeGeometry(hr * 1.9, 14, 18, 1, true);
    plumeGeo.translate(0, 7, 0);
    const plume = new T.Mesh(plumeGeo, plumeMat);
    plume.position.set(hx, rOut + 0.3, 0);
    group.add(plume);
    holePlumes.push({ mesh: plume, mat: plumeMat, baseY: rOut + 0.3, dirY: 1, dirX: 0 });
  }

  // ------------------------------------------------------------------
  // 2. Molded plastic fipple mouthpiece built from exact Davies 2006 dimensions:
  //    collar (xBrassStart..xCollarEnd), sculpted beak (-27.2..-2.65 mm),
  //    rectangular 5.3x8.0 mm window, 25° beveled 11.0 mm labium wedge,
  //    tapered 2.00->1.48 mm windway, and 8.0 mm upstream pocket.
  // ------------------------------------------------------------------
  const rFipple = (g.boreRadius + g.windowWall) * MM; // 8.50 mm
  const xEntry = (-0.5 * g.windowLength - g.flueLength) * MM; // -27.20 mm
  const xExit = -0.5 * g.windowLength * MM; // -2.65 mm
  const xLab = 0.5 * g.windowLength * MM; // +2.65 mm
  const xCollarEnd = (g.xBrassStart + g.brassInserted) * MM; // +32.80 mm
  const yLab = g.yLabium * MM; // ~3.85 mm
  const yJet = (g.yLabium - g.labiumOffset) * MM;
  const hIn = g.flueDepthEntry * MM;
  const hOut = g.flueDepthExit * MM;
  const xWedgeEnd = xLab + g.wedgeUpperLength * Math.cos(g.wedgeAngleRad) * MM;
  const xPocketBack = xExit - g.pocketLength * MM;
  const halfWinZ = 0.5 * g.windowWidth * MM; // 4.0 mm

  const fippleFrontGroup = new T.Group();
  const fippleBackGroup = new T.Group();

  // Collar cylinder over brass insertion zone (xWedgeEnd .. xCollarEnd)
  const collarLen = xCollarEnd - xWedgeEnd;
  const collarMid = xMm(0.5 * (xWedgeEnd + xCollarEnd) / MM);
  const collarBack = new T.Mesh(
    new T.CylinderGeometry(rFipple, rFipple, collarLen, 32, 1, false, Math.PI, Math.PI).rotateZ(-Math.PI / 2),
    fippleMat,
  );
  collarBack.position.x = collarMid;
  const collarFront = new T.Mesh(
    new T.CylinderGeometry(rFipple, rFipple, collarLen, 32, 1, false, 0, Math.PI).rotateZ(-Math.PI / 2),
    fippleMat,
  );
  collarFront.position.x = collarMid;
  fippleBackGroup.add(collarBack);
  fippleFrontGroup.add(collarFront);

  // Extruded sagittal fipple upper roof (above tapered windway: xEntry .. xExit)
  const upperBeakShape = new T.Shape();
  upperBeakShape.moveTo(xEntry, yJet + 0.5 * hIn);
  upperBeakShape.lineTo(xExit, yJet + 0.5 * hOut);
  upperBeakShape.lineTo(xExit, rFipple);
  upperBeakShape.lineTo(xEntry + 1.5, yJet + 0.5 * hIn + 2.2);
  upperBeakShape.lineTo(xEntry, yJet + 0.5 * hIn + 1.4);
  upperBeakShape.closePath();

  const extrudePart = (shape: T.Shape, z0: number, z1: number, mat: T.Material) => {
    const geo = new T.ExtrudeGeometry(shape, { depth: z1 - z0, bevelEnabled: false });
    geo.translate(originOffsetMm, 0, z0);
    return new T.Mesh(geo, mat);
  };

  // Lower fipple block (below windway floor & behind 8 mm tapered pocket: xEntry .. xExit)
  const lowerBeakShape = new T.Shape();
  lowerBeakShape.moveTo(xEntry, yJet - 0.5 * hIn);
  lowerBeakShape.lineTo(xExit, yJet - 0.5 * hOut);
  lowerBeakShape.lineTo(xPocketBack, yJet - 0.5 * hOut);
  lowerBeakShape.lineTo(xExit, -rIn);
  lowerBeakShape.lineTo(xExit, -rFipple);
  lowerBeakShape.lineTo(xEntry, yJet - 0.5 * hIn - 2.6);
  lowerBeakShape.closePath();

  // 25° beveled labium wedge solid (xLab .. xWedgeEnd, flat chord yLab underside -> 25° top ramp)
  const wedgeShape = new T.Shape();
  wedgeShape.moveTo(xLab, yLab);
  wedgeShape.lineTo(xWedgeEnd, rFipple);
  wedgeShape.lineTo(xWedgeEnd, rIn);
  wedgeShape.lineTo(g.xBrassStart * MM, rIn);
  wedgeShape.lineTo(g.xBrassStart * MM, yLab);
  wedgeShape.closePath();

  // Lower mouthpiece housing beneath the window & labium (xExit .. xWedgeEnd, y in [-rFipple, -rIn])
  const lowerWindowWall = new T.Shape();
  lowerWindowWall.moveTo(xExit, -rIn);
  lowerWindowWall.lineTo(xWedgeEnd, -rIn);
  lowerWindowWall.lineTo(xWedgeEnd, -rFipple);
  lowerWindowWall.lineTo(xExit, -rFipple);
  lowerWindowWall.closePath();

  // Back half of fipple (z in [-rFipple, 0]) — visible in BOTH solid & cutaway modes!
  fippleBackGroup.add(
    extrudePart(upperBeakShape, -halfWinZ, 0, fippleCutMat),
    extrudePart(lowerBeakShape, -halfWinZ, 0, fippleCutMat),
    extrudePart(wedgeShape, -halfWinZ, 0, fippleCutMat),
    extrudePart(lowerWindowWall, -halfWinZ, 0, fippleCutMat),
  );
  // Side cheek wall on the far side (-rFipple .. -halfWinZ) enclosing the window & windway.
  const cheekShape = new T.Shape();
  cheekShape.moveTo(xEntry, yJet - 0.5 * hIn - 2.6);
  cheekShape.lineTo(xExit, -rFipple);
  cheekShape.lineTo(xWedgeEnd, -rFipple);
  cheekShape.lineTo(xWedgeEnd, rFipple);
  cheekShape.lineTo(xExit, rFipple);
  cheekShape.lineTo(xEntry, yJet + 0.5 * hIn + 1.4);
  cheekShape.closePath();
  fippleBackGroup.add(extrudePart(cheekShape, -rFipple * 0.92, -halfWinZ, fippleMat));

  // Front half of fipple (z in [0, +rFipple]) — hidden in Cutaway / Labium view so the
  // tapered windway, 25° labium edge, 8 mm pocket, and oscillating jet are completely exposed!
  fippleFrontGroup.add(
    extrudePart(upperBeakShape, 0, halfWinZ, fippleMat),
    extrudePart(lowerBeakShape, 0, halfWinZ, fippleMat),
    extrudePart(wedgeShape, 0, halfWinZ, fippleMat),
    extrudePart(lowerWindowWall, 0, halfWinZ, fippleMat),
    extrudePart(cheekShape, halfWinZ, rFipple * 0.92, fippleMat),
  );

  // Subtle brass ferrule ring at the fipple collar end.
  const ferrule = new T.Mesh(new T.TorusGeometry(rOut + 0.35, 0.32, 10, 32), holeRimMat);
  ferrule.rotation.y = Math.PI / 2;
  ferrule.position.x = xMm(xCollarEnd / MM);
  group.add(fippleBackGroup, fippleFrontGroup, ferrule);

  // ------------------------------------------------------------------
  // 3. Live 3D Standing-Wave Air Column inside the bore (colored by p(x)!)
  // ------------------------------------------------------------------
  const airSegments = BORE_NODES - 1;
  const airGeo = new T.CylinderGeometry(rIn * 0.86, rIn * 0.86, g.length * MM, 18, airSegments, true);
  airGeo.rotateZ(-Math.PI / 2);
  // Shift so x runs from 0 (window) to length (open foot).
  airGeo.translate(xMm(0.5 * g.length), 0, 0);
  const airPos = airGeo.attributes.position as T.BufferAttribute;
  const airColors = new Float32Array(airPos.count * 3);
  airGeo.setAttribute("color", new T.BufferAttribute(airColors, 3));
  const airMat = new T.MeshBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.52,
    depthWrite: false,
    blending: T.AdditiveBlending,
    side: T.DoubleSide,
  });
  const airMesh = new T.Mesh(airGeo, airMat);
  group.add(airMesh);

  // ------------------------------------------------------------------
  // 4. Live 3D Oscillating Bickley Jet Ribbon (25 axial stations across
  //    the 5.30 mm window!) + luminous windway core + Howe vortex puffs!
  // ------------------------------------------------------------------
  const jetGeo = new T.BufferGeometry();
  const jetVerts = new Float32Array(JET_POINTS * 2 * 3);
  const jetCols = new Float32Array(JET_POINTS * 2 * 3);
  const jetIndices: number[] = [];
  for (let i = 0; i < JET_POINTS - 1; i++) {
    const a = 2 * i;
    const b = a + 1;
    const c = a + 2;
    const d = a + 3;
    jetIndices.push(a, b, c, b, d, c);
  }
  jetGeo.setAttribute("position", new T.BufferAttribute(jetVerts, 3));
  jetGeo.setAttribute("color", new T.BufferAttribute(jetCols, 3));
  jetGeo.setIndex(jetIndices);
  const jetMat = new T.MeshBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.88,
    side: T.DoubleSide,
    depthWrite: false,
    blending: T.AdditiveBlending,
  });
  const jetRibbon = new T.Mesh(jetGeo, jetMat);
  group.add(jetRibbon);

  // Luminous windway airflow core (visible inside the tapered windway in cutaway).
  const windwayGlowGeo = new T.BoxGeometry(g.flueLength * MM, 1.35, g.flueWidth * MM * 0.85);
  const windwayGlowMat = new T.MeshBasicMaterial({
    color: 0x7ef2d4,
    transparent: true,
    opacity: 0.0,
    depthWrite: false,
    blending: T.AdditiveBlending,
  });
  const windwayGlow = new T.Mesh(windwayGlowGeo, windwayGlowMat);
  windwayGlow.position.set(xMm(0.5 * (xEntry + xExit) / MM), yJet, 0);
  group.add(windwayGlow);

  // Glowing Howe vortex ring puffs shed at the sharp 25° labium edge!
  const vortexMat = new T.MeshBasicMaterial({
    color: 0xffb35c,
    transparent: true,
    opacity: 0.0,
    depthWrite: false,
    blending: T.AdditiveBlending,
  });
  const vortexPuff = new T.Mesh(new T.TorusGeometry(1.4, 0.42, 10, 22), vortexMat);
  vortexPuff.position.set(xMm(xLab / MM) + 1.2, yLab + 0.9, 0);
  group.add(vortexPuff);

  // Window & open-foot acoustic radiation plumes.
  const winPlumeMat = new T.MeshBasicMaterial({
    color: 0xffc670,
    transparent: true,
    opacity: 0,
    depthWrite: false,
    blending: T.AdditiveBlending,
    side: T.DoubleSide,
  });
  const winPlumeGeo = new T.ConeGeometry(7.5, 22, 20, 1, true);
  winPlumeGeo.translate(0, 11, 0);
  const winPlume = new T.Mesh(winPlumeGeo, winPlumeMat);
  winPlume.position.set(xMm(0), rFipple + 0.5, 0);
  group.add(winPlume);

  const footPlumeMat = new T.MeshBasicMaterial({
    color: 0x7ef2d4,
    transparent: true,
    opacity: 0,
    depthWrite: false,
    blending: T.AdditiveBlending,
    side: T.DoubleSide,
  });
  const footPlumeGeo = new T.ConeGeometry(8.5, 26, 20, 1, true);
  footPlumeGeo.rotateZ(-Math.PI / 2);
  footPlumeGeo.translate(13, 0, 0);
  const footPlume = new T.Mesh(footPlumeGeo, footPlumeMat);
  footPlume.position.set(xMm(g.length) + 0.4, 0, 0);
  group.add(footPlume);

  // ------------------------------------------------------------------
  // 5. Live 3D Physical Force Arrows floating at the fipple & labium
  //    (shown clearly in Cutaway & Labium views: Breath Drive, Jet Dipole,
  //     Bore Back-Pressure, Howe Vortex Force).
  // ------------------------------------------------------------------
  const makeForceArrow = (color: number, anchor: T.Vector3, axis: T.Vector3): ForceArrow3D => {
    const gArrow = new T.Group();
    const mat = new T.MeshBasicMaterial({ color, transparent: true, opacity: 0.9 });
    const shaft = new T.Mesh(new T.CylinderGeometry(0.28, 0.28, 1, 10).translate(0, 0.5, 0), mat);
    const head = new T.Mesh(new T.ConeGeometry(0.85, 2.2, 12).translate(0, 1.1, 0), mat);
    gArrow.add(shaft, head);
    gArrow.position.copy(anchor);
    group.add(gArrow);
    return { group: gArrow, shaft, head, mat, axis: axis.clone().normalize(), anchor };
  };

  const forceArrowsGroup = new T.Group();
  const arrowBreath = makeForceArrow(
    0x6be8ff,
    new T.Vector3(xMm(xEntry / MM) - 10, yJet, 0),
    new T.Vector3(1, 0, 0),
  );
  const arrowJetDipole = makeForceArrow(
    0x7ef2d4,
    new T.Vector3(xMm(xLab / MM), yLab + 3.5, 2.5),
    new T.Vector3(0, 1, 0),
  );
  const arrowVortex = makeForceArrow(
    0xff9f43,
    new T.Vector3(xMm(xLab / MM) + 3.8, yLab + 2.2, -2.5),
    new T.Vector3(0, 1, 0),
  );
  const arrowBore = makeForceArrow(
    0xffd166,
    new T.Vector3(xMm(0), 0, 0),
    new T.Vector3(0, 1, 0),
  );
  forceArrowsGroup.add(arrowBreath.group, arrowJetDipole.group, arrowVortex.group, arrowBore.group);
  group.add(forceArrowsGroup);

  const upVec = new T.Vector3(0, 1, 0);
  const tmpDir = new T.Vector3();
  const updateArrow = (a: ForceArrow3D, signedVal: number, scaleMm: number, visible: boolean) => {
    const mag = Math.min(18, Math.abs(signedVal) * scaleMm);
    a.group.visible = visible && mag > 0.6;
    if (!a.group.visible) return;
    tmpDir.copy(a.axis).multiplyScalar(signedVal >= 0 ? 1 : -1);
    a.group.quaternion.setFromUnitVectors(upVec, tmpDir);
    a.shaft.scale.set(1, Math.max(0.5, mag), 1);
    a.head.position.y = Math.max(0.5, mag);
  };

  let isCutaway = false;
  let vortexPhase = 0;

  return {
    group,
    originOffsetMm,
    setCutaway(cutaway: boolean) {
      isCutaway = cutaway;
      brassFrontOuter.visible = !cutaway;
      brassFrontInner.visible = !cutaway;
      fippleFrontGroup.visible = !cutaway;
      airMat.opacity = cutaway ? 0.72 : 0.24;
      forceArrowsGroup.visible = cutaway;
    },
    update(s: Float32Array, geom: WhistleGeometry) {
      // 1. Update animated finger pads & open tone-hole radiation plumes.
      for (let j = 0; j < HOLES; j++) {
        const lift = s[LIFT_START + j] ?? 0;
        const flow = s[HOLE_FLOW_START + j] ?? 0;
        const f = fingers[j]!;
        f.position.y = rOut + 0.6 + lift * 9.5;
        (f.material as T.MeshStandardMaterial).opacity = 0.85 - lift * 0.42;

        const pl = holePlumes[j]!;
        const intensity = Math.min(1, Math.abs(flow) * 9000);
        pl.mat.opacity = lift * intensity * 0.55;
        pl.mat.color.setHex(flow >= 0 ? 0xffc670 : 0x7ef2d4);
        pl.mesh.scale.set(0.7 + intensity * 0.9, 0.35 + intensity * 1.4, 0.7 + intensity * 0.9);
      }

      // 2. Update standing-wave pressure colors along the 267.3 mm bore!
      const posAttr = airGeo.attributes.position as T.BufferAttribute;
      const colAttr = airGeo.attributes.color as T.BufferAttribute;
      let peakP = 220;
      for (let i = 0; i < BORE_NODES; i++) {
        peakP = Math.max(peakP, Math.abs(s[BORE_START + i] ?? 0));
      }
      const xStart = xMm(0);
      const lenMm = geom.length * MM;
      for (let i = 0; i < posAttr.count; i++) {
        const u = Math.max(0, Math.min(1, (posAttr.getX(i) - xStart) / lenMm));
        const idx = Math.min(BORE_NODES - 1, Math.round(u * (BORE_NODES - 1)));
        const pNorm = Math.max(-1, Math.min(1, (s[BORE_START + idx] ?? 0) / peakP));
        const a = Math.abs(pNorm);
        if (pNorm >= 0) {
          // Warm amber compression
          colAttr.setXYZ(i, 0.96 * a, 0.64 * a, 0.24 * a);
        } else {
          // Luminous cyan-mint rarefaction
          colAttr.setXYZ(i, 0.30 * a, 0.88 * a, 0.80 * a);
        }
      }
      colAttr.needsUpdate = true;

      // 3. Update live 25-node 3D Bickley jet ribbon deflecting across the 5.30 mm window!
      const uCore = s[3] ?? 0;
      const jetPower = Math.min(1, uCore / 18);
      windwayGlowMat.opacity = isCutaway ? 0.12 + 0.45 * jetPower : 0.0;
      jetMat.opacity = 0.15 + 0.82 * jetPower;

      const jPos = jetGeo.attributes.position as T.BufferAttribute;
      const jCol = jetGeo.attributes.color as T.BufferAttribute;
      const jetW = geom.flueWidth * MM * 0.44;
      const bLab = (s[HALF_WIDTH_IDX] ?? 0.00113) * MM;
      const yJ = (geom.yLabium - geom.labiumOffset) * MM;

      for (let k = 0; k < JET_POINTS; k++) {
        const frac = k / (JET_POINTS - 1);
        const xk = xMm((-0.5 * geom.windowLength + frac * geom.windowLength) * 1.0);
        // Slightly exaggerate vertical jet displacement (1.7x) so the wave over the 25° bevel
        // is unmistakably readable in 3D while preserving exact sign and node count.
        const etaMm = (s[JET_START + k] ?? 0) * MM * 1.7;
        const yk = yJ + etaMm;
        jPos.setXYZ(2 * k, xk, yk, -jetW);
        jPos.setXYZ(2 * k + 1, xk, yk, isCutaway ? 0.35 : jetW);

        // Color shifts from electric cyan (inward entering bore) to warm gold (deflected outward).
        const split = Math.tanh(etaMm / Math.max(0.5, bLab));
        const rC = 0.38 + 0.58 * Math.max(0, split);
        const gC = 0.86 - 0.14 * Math.abs(split);
        const bC = 0.94 - 0.56 * Math.max(0, split);
        jCol.setXYZ(2 * k, rC, gC, bC);
        jCol.setXYZ(2 * k + 1, rC, gC, bC);
      }
      jPos.needsUpdate = true;
      jCol.needsUpdate = true;

      // 4. Howe vortex-shedding puff pulsing at the 25° labium tip!
      const fVortex = s[11] ?? 0; // N
      const vMag = Math.min(1, Math.abs(fVortex) * 2800);
      vortexPhase += 0.12 + 0.35 * jetPower;
      vortexMat.opacity = vMag * 0.72;
      vortexMat.color.setHex(fVortex >= 0 ? 0xffa94d : 0x56e3ff);
      const vScale = 0.55 + vMag * 1.3 + 0.15 * Math.sin(vortexPhase);
      vortexPuff.scale.set(vScale, vScale, vScale);
      vortexPuff.position.set(
        xMm(xLab / MM) + 0.8 + 1.4 * Math.sin(vortexPhase * 0.5),
        yLab + (fVortex >= 0 ? 1.1 : -0.7),
        0,
      );

      // 5. Window & foot acoustic radiation plumes.
      const qWin = s[6] ?? 0;
      const wInt = Math.min(1, Math.abs(qWin) * 3200);
      winPlumeMat.opacity = wInt * 0.45;
      winPlumeMat.color.setHex(qWin >= 0 ? 0xffc670 : 0x7ef2d4);
      winPlume.scale.set(0.75 + wInt * 0.7, 0.35 + wInt * 1.1, 0.75 + wInt * 0.7);

      const qFoot = s[15] ?? 0;
      const fInt = Math.min(1, Math.abs(qFoot) * 3600);
      footPlumeMat.opacity = fInt * 0.45;
      footPlumeMat.color.setHex(qFoot >= 0 ? 0xffc670 : 0x7ef2d4);
      footPlume.scale.set(0.35 + fInt * 1.1, 0.75 + fInt * 0.7, 0.75 + fInt * 0.7);

      // 6. Live 3D Physical Force Vectors (shown in Cutaway & Labium close-up!).
      updateArrow(arrowBreath, (s[8] ?? 0) * 1000, 3.0, isCutaway);      // mN -> mm
      updateArrow(arrowJetDipole, (s[10] ?? 0) * 1000, 12.0, isCutaway);
      updateArrow(arrowVortex, (s[11] ?? 0) * 1000, 26.0, isCutaway);
      updateArrow(arrowBore, (s[9] ?? 0) * 1000, 0.45, isCutaway);
    },
    dispose() {
      group.traverse((obj) => {
        if (obj instanceof T.Mesh) {
          obj.geometry.dispose();
          if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
          else obj.material.dispose();
        }
      });
    },
  };
}
