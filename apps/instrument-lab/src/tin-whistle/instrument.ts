import * as T from "three";
import { type DeviceGeometry } from "./engine";

// Coordinate scaling: meters -> millimeters in Three.js world space, centered on device midpoint.
const MM = 1000;

interface Plume {
  mesh: T.Mesh;
  mat: T.MeshBasicMaterial;
}

interface ForceArrow3D {
  group: T.Group;
  shaft: T.Mesh;
  head: T.Mesh;
  mat: T.MeshBasicMaterial;
  axis: T.Vector3;
}

export interface DeviceSceneModel {
  group: T.Group;
  originOffsetMm: number;
  setCutaway(cutaway: boolean): void;
  update(s: Float32Array, geom: DeviceGeometry): void;
  dispose(): void;
}

/**
 * Construct a 3D interactive model of ANY `.fsim` flue aeroacoustic device directly
 * from the Rust-exported generic geometry header (tube, side-branch ports, head/channel,
 * aperture cut-up, beveled edge, optional upstream stub cavity), plus live physics
 * visualizations driven strictly by generic solver telemetry.
 */
export function buildDeviceModel(g: DeviceGeometry): DeviceSceneModel {
  const group = new T.Group();
  const xEntry = (-0.5 * g.cutupLength - g.channelLength) * MM;
  const originOffsetMm = -0.5 * (g.length * MM + xEntry);
  const xMm = (xMeters: number) => xMeters * MM + originOffsetMm;

  const isMetalPipe = g.ports.length === 0;
  const tubeMat = new T.MeshStandardMaterial({
    color: isMetalPipe ? 0xbecad2 : 0xd8a94a,
    metalness: 0.88,
    roughness: isMetalPipe ? 0.22 : 0.24,
    side: T.DoubleSide,
  });
  const tubeInnerMat = new T.MeshStandardMaterial({
    color: isMetalPipe ? 0x6f7c85 : 0x8e6b2b,
    metalness: 0.72,
    roughness: 0.42,
    side: T.DoubleSide,
  });
  const headMat = new T.MeshStandardMaterial({
    color: isMetalPipe ? 0x263f4c : 0x164a3e,
    metalness: isMetalPipe ? 0.45 : 0.08,
    roughness: 0.34,
    side: T.DoubleSide,
  });
  const headCutMat = new T.MeshStandardMaterial({
    color: isMetalPipe ? 0x192b35 : 0x0f322a,
    metalness: isMetalPipe ? 0.35 : 0.05,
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
  // 1. Hollow cylindrical tube (tubeStart .. length), split into back shell
  //    (always visible) and front shell (hidden in Cutaway / Labium view).
  // ------------------------------------------------------------------
  const tubeLenMm = Math.max(1, g.tubeLength * MM);
  const tubeMidX = xMm(g.tubeStart + 0.5 * g.tubeLength);
  const rOut = g.outerRadius * MM;
  const rIn = g.boreRadius * MM;

  const makeHalfShell = (thetaStart: number, thetaLen: number, r: number, mat: T.Material) => {
    const geo = new T.CylinderGeometry(r, r, tubeLenMm, 36, 1, true, thetaStart, thetaLen);
    geo.rotateZ(-Math.PI / 2);
    const m = new T.Mesh(geo, mat);
    m.position.x = tubeMidX;
    return m;
  };

  const tubeBackOuter = makeHalfShell(Math.PI, Math.PI, rOut, tubeMat);
  const tubeBackInner = makeHalfShell(Math.PI, Math.PI, rIn, tubeInnerMat);
  const tubeFrontOuter = makeHalfShell(0, Math.PI, rOut, tubeMat);
  const tubeFrontInner = makeHalfShell(0, Math.PI, rIn, tubeInnerMat);

  const footRingGeo = new T.RingGeometry(rIn, rOut, 40);
  footRingGeo.rotateY(Math.PI / 2);
  const footRing = new T.Mesh(footRingGeo, tubeMat);
  footRing.position.x = xMm(g.length);

  group.add(tubeBackOuter, tubeBackInner, tubeFrontOuter, tubeFrontInner, footRing);

  // Dynamic side-branch ports (0 for open organ pipe, 6 for whistle, up to 16 generic ports).
  const portDarkMat = new T.MeshBasicMaterial({ color: 0x070a0d, side: T.DoubleSide });
  const portRimMat = new T.MeshStandardMaterial({
    color: isMetalPipe ? 0xd8e2e8 : 0xe6bf65,
    metalness: 0.92,
    roughness: 0.18,
  });

  const covers: T.Mesh[] = [];
  const portPlumes: Plume[] = [];

  for (let j = 0; j < g.ports.length; j++) {
    const p = g.ports[j]!;
    const px = xMm(p.x);
    const pr = p.radius * MM;

    const portDisc = new T.Mesh(new T.CylinderGeometry(pr, pr, Math.max(0.7, g.wallThickness * MM + 0.4), 24), portDarkMat);
    portDisc.position.set(px, rOut - 0.18, 0);
    group.add(portDisc);

    const rim = new T.Mesh(new T.TorusGeometry(pr + 0.08, 0.16, 10, 28), portRimMat);
    rim.rotation.x = Math.PI / 2;
    rim.position.set(px, rOut + 0.04, 0);
    group.add(rim);

    // Translucent sealing pad driven by exact solver `openings[j]`.
    const coverGeo = new T.SphereGeometry(pr * 1.48, 20, 14);
    coverGeo.scale(1.18, 0.48, 1.05);
    const cover = new T.Mesh(coverGeo, fingerMat.clone());
    cover.position.set(px, rOut + 1.4, 0);
    group.add(cover);
    covers.push(cover);

    // Acoustic radiation plume above each open side port.
    const plumeMat = new T.MeshBasicMaterial({
      color: 0x7ef2d4,
      transparent: true,
      opacity: 0,
      depthWrite: false,
      blending: T.AdditiveBlending,
      side: T.DoubleSide,
    });
    const plumeGeo = new T.ConeGeometry(pr * 1.9, Math.max(12, pr * 4.2), 18, 1, true);
    plumeGeo.translate(0, Math.max(6, pr * 2.1), 0);
    const plume = new T.Mesh(plumeGeo, plumeMat);
    plume.position.set(px, rOut + 0.3, 0);
    group.add(plume);
    portPlumes.push({ mesh: plume, mat: plumeMat });
  }

  // ------------------------------------------------------------------
  // 2. Generic flue head / mouth assembly from exported `.fsim` dimensions.
  // ------------------------------------------------------------------
  const rHead = (g.boreRadius + g.apertureWall) * MM;
  const xExit = -0.5 * g.cutupLength * MM;
  const xLab = 0.5 * g.cutupLength * MM;
  const xWedgeEnd = xLab + g.wedgeLength * Math.cos(g.wedgeAngleRad) * MM;
  const xCollarEnd = Math.max(xWedgeEnd, (g.tubeStart + g.collarOverlap) * MM);
  const yLab = g.edgeY * MM;
  const yJet = (g.edgeY - g.edgeOffset) * MM;
  const hIn = g.channelDepthEntry * MM;
  const hOut = g.channelDepthExit * MM;
  const xStubBack = xExit - g.stubLength * MM;
  const halfApZ = Math.min(rHead * 0.88, 0.5 * g.apertureWidth * MM);

  const headFrontGroup = new T.Group();
  const headBackGroup = new T.Group();

  const collarLen = xCollarEnd - xWedgeEnd;
  if (collarLen > 0.2) {
    const collarMid = xMm((0.5 * (xWedgeEnd + xCollarEnd)) / MM);
    const collarBack = new T.Mesh(
      new T.CylinderGeometry(rHead, rHead, collarLen, 32, 1, false, Math.PI, Math.PI).rotateZ(-Math.PI / 2),
      headMat,
    );
    collarBack.position.x = collarMid;
    const collarFront = new T.Mesh(
      new T.CylinderGeometry(rHead, rHead, collarLen, 32, 1, false, 0, Math.PI).rotateZ(-Math.PI / 2),
      headMat,
    );
    collarFront.position.x = collarMid;
    headBackGroup.add(collarBack);
    headFrontGroup.add(collarFront);
  }

  const extrudePart = (shape: T.Shape, z0: number, z1: number, mat: T.Material) => {
    const geo = new T.ExtrudeGeometry(shape, { depth: z1 - z0, bevelEnabled: false });
    geo.translate(originOffsetMm, 0, z0);
    return new T.Mesh(geo, mat);
  };

  // Upper channel roof (above tapered flue channel: xEntry .. xExit)
  const upperBeakShape = new T.Shape();
  upperBeakShape.moveTo(xEntry, yJet + 0.5 * hIn);
  upperBeakShape.lineTo(xExit, yJet + 0.5 * hOut);
  upperBeakShape.lineTo(xExit, rHead);
  upperBeakShape.lineTo(xEntry + 1.5, Math.min(rHead, yJet + 0.5 * hIn + 2.2));
  upperBeakShape.lineTo(xEntry, Math.min(rHead, yJet + 0.5 * hIn + 1.4));
  upperBeakShape.closePath();

  // Lower block (below channel floor & optional upstream stub pocket)
  const lowerBeakShape = new T.Shape();
  lowerBeakShape.moveTo(xEntry, yJet - 0.5 * hIn);
  lowerBeakShape.lineTo(xExit, yJet - 0.5 * hOut);
  if (g.stubLength > 1e-4) {
    lowerBeakShape.lineTo(xStubBack, yJet - 0.5 * hOut);
  }
  lowerBeakShape.lineTo(xExit, -rIn);
  lowerBeakShape.lineTo(xExit, -rHead);
  lowerBeakShape.lineTo(xEntry, Math.max(-rHead, yJet - 0.5 * hIn - 2.6));
  lowerBeakShape.closePath();

  // Beveled edge wedge solid (xLab .. xWedgeEnd)
  const xWedgeFloor = Math.min(xWedgeEnd, Math.max(xLab + 0.3, g.tubeStart * MM));
  const wedgeShape = new T.Shape();
  wedgeShape.moveTo(xLab, yLab);
  wedgeShape.lineTo(xWedgeEnd, rHead);
  wedgeShape.lineTo(xWedgeEnd, rIn);
  if (xWedgeFloor < xWedgeEnd - 0.05) {
    wedgeShape.lineTo(xWedgeFloor, rIn);
    wedgeShape.lineTo(xWedgeFloor, yLab);
  }
  wedgeShape.closePath();

  // Lower mouth housing beneath the aperture & wedge
  const lowerApertureWall = new T.Shape();
  lowerApertureWall.moveTo(xExit, -rIn);
  lowerApertureWall.lineTo(xWedgeEnd, -rIn);
  lowerApertureWall.lineTo(xWedgeEnd, -rHead);
  lowerApertureWall.lineTo(xExit, -rHead);
  lowerApertureWall.closePath();

  headBackGroup.add(
    extrudePart(upperBeakShape, -halfApZ, 0, headCutMat),
    extrudePart(lowerBeakShape, -halfApZ, 0, headCutMat),
    extrudePart(wedgeShape, -halfApZ, 0, headCutMat),
    extrudePart(lowerApertureWall, -halfApZ, 0, headCutMat),
  );

  const cheekShape = new T.Shape();
  cheekShape.moveTo(xEntry, Math.max(-rHead, yJet - 0.5 * hIn - 2.6));
  cheekShape.lineTo(xExit, -rHead);
  cheekShape.lineTo(xWedgeEnd, -rHead);
  cheekShape.lineTo(xWedgeEnd, rHead);
  cheekShape.lineTo(xExit, rHead);
  cheekShape.lineTo(xEntry, Math.min(rHead, yJet + 0.5 * hIn + 1.4));
  cheekShape.closePath();

  const cheekDepth = Math.max(0.5, rHead * 0.94 - halfApZ);
  headBackGroup.add(extrudePart(cheekShape, -(halfApZ + cheekDepth), -halfApZ, headMat));

  headFrontGroup.add(
    extrudePart(upperBeakShape, 0, halfApZ, headMat),
    extrudePart(lowerBeakShape, 0, halfApZ, headMat),
    extrudePart(wedgeShape, 0, halfApZ, headMat),
    extrudePart(lowerApertureWall, 0, halfApZ, headMat),
    extrudePart(cheekShape, halfApZ, halfApZ + cheekDepth, headMat),
  );

  const ferrule = new T.Mesh(new T.TorusGeometry(rOut + 0.35, 0.32, 10, 32), portRimMat);
  ferrule.rotation.y = Math.PI / 2;
  ferrule.position.x = xMm(xCollarEnd / MM);
  group.add(headBackGroup, headFrontGroup, ferrule);

  // ------------------------------------------------------------------
  // 3. Live 3D Standing-Wave Air Column inside the bore (dynamic boreNodes!)
  // ------------------------------------------------------------------
  const boreNodes = g.layout.boreNodes;
  const airSegments = Math.max(1, boreNodes - 1);
  const airGeo = new T.CylinderGeometry(rIn * 0.86, rIn * 0.86, g.length * MM, 18, airSegments, true);
  airGeo.rotateZ(-Math.PI / 2);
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
  // 4. Live 3D Oscillating Bickley Jet Ribbon (dynamic jetPoints across cut-up!)
  // ------------------------------------------------------------------
  const jetPoints = g.layout.jetPoints;
  const jetGeo = new T.BufferGeometry();
  const jetVerts = new Float32Array(jetPoints * 2 * 3);
  const jetCols = new Float32Array(jetPoints * 2 * 3);
  const jetIndices: number[] = [];
  for (let i = 0; i < jetPoints - 1; i++) {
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

  // Luminous channel airflow core
  const channelGlowGeo = new T.BoxGeometry(
    g.channelLength * MM,
    Math.max(0.5, g.channelDepthExit * MM * 0.85),
    g.channelWidth * MM * 0.85,
  );
  const channelGlowMat = new T.MeshBasicMaterial({
    color: 0x7ef2d4,
    transparent: true,
    opacity: 0.0,
    depthWrite: false,
    blending: T.AdditiveBlending,
  });
  const channelGlow = new T.Mesh(channelGlowGeo, channelGlowMat);
  channelGlow.position.set(xMm((0.5 * (xEntry + xExit)) / MM), yJet, 0);
  group.add(channelGlow);

  // Glowing Howe vortex ring puff shed at the sharp edge
  const vortexMat = new T.MeshBasicMaterial({
    color: 0xffb35c,
    transparent: true,
    opacity: 0.0,
    depthWrite: false,
    blending: T.AdditiveBlending,
  });
  const vortexScaleBase = Math.max(0.9, rIn / 6.1);
  const vortexPuff = new T.Mesh(
    new T.TorusGeometry(1.4 * vortexScaleBase, 0.42 * vortexScaleBase, 10, 22),
    vortexMat,
  );
  vortexPuff.position.set(xMm(xLab / MM) + 1.2, yLab + 0.9, 0);
  group.add(vortexPuff);

  // Mouth aperture & open-end acoustic radiation plumes
  const winPlumeMat = new T.MeshBasicMaterial({
    color: 0xffc670,
    transparent: true,
    opacity: 0,
    depthWrite: false,
    blending: T.AdditiveBlending,
    side: T.DoubleSide,
  });
  const apScale = Math.max(0.8, (g.apertureWidth * MM) / 8.0);
  const winPlumeGeo = new T.ConeGeometry(7.5 * apScale, 22 * apScale, 20, 1, true);
  winPlumeGeo.translate(0, 11 * apScale, 0);
  const winPlume = new T.Mesh(winPlumeGeo, winPlumeMat);
  winPlume.position.set(xMm(0), rHead + 0.5, 0);
  group.add(winPlume);

  const footPlumeMat = new T.MeshBasicMaterial({
    color: 0x7ef2d4,
    transparent: true,
    opacity: 0,
    depthWrite: false,
    blending: T.AdditiveBlending,
    side: T.DoubleSide,
  });
  const boreScale = Math.max(0.8, rIn / 6.1);
  const footPlumeGeo = new T.ConeGeometry(8.5 * boreScale, 26 * boreScale, 20, 1, true);
  footPlumeGeo.rotateZ(-Math.PI / 2);
  footPlumeGeo.translate(13 * boreScale, 0, 0);
  const footPlume = new T.Mesh(footPlumeGeo, footPlumeMat);
  footPlume.position.set(xMm(g.length) + 0.4, 0, 0);
  group.add(footPlume);

  // ------------------------------------------------------------------
  // 5. Live 3D Physical Force Arrows floating at the mouth & edge
  // ------------------------------------------------------------------
  const makeForceArrow = (color: number, anchor: T.Vector3, axis: T.Vector3): ForceArrow3D => {
    const gArrow = new T.Group();
    const mat = new T.MeshBasicMaterial({ color, transparent: true, opacity: 0.9 });
    const shaft = new T.Mesh(new T.CylinderGeometry(0.28, 0.28, 1, 10).translate(0, 0.5, 0), mat);
    const head = new T.Mesh(new T.ConeGeometry(0.85, 2.2, 12).translate(0, 1.1, 0), mat);
    gArrow.add(shaft, head);
    gArrow.position.copy(anchor);
    group.add(gArrow);
    return { group: gArrow, shaft, head, mat, axis: axis.clone().normalize() };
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
      tubeFrontOuter.visible = !cutaway;
      tubeFrontInner.visible = !cutaway;
      headFrontGroup.visible = !cutaway;
      airMat.opacity = cutaway ? 0.72 : 0.24;
      forceArrowsGroup.visible = cutaway;
    },
    update(s: Float32Array, geom: DeviceGeometry) {
      const L = geom.layout;
      if (s.length < L.width) return;

      // 1. Update animated side-port covers & radiation plumes.
      for (let j = 0; j < covers.length; j++) {
        const lift = s[L.liftStart + j] ?? 0;
        const flow = s[L.portFlowStart + j] ?? 0;
        const f = covers[j]!;
        f.position.y = rOut + 0.6 + lift * 9.5;
        (f.material as T.MeshStandardMaterial).opacity = 0.85 - lift * 0.42;

        const pl = portPlumes[j]!;
        const intensity = Math.min(1, Math.abs(flow) * 9000);
        pl.mat.opacity = lift * intensity * 0.55;
        pl.mat.color.setHex(flow >= 0 ? 0xffc670 : 0x7ef2d4);
        pl.mesh.scale.set(0.7 + intensity * 0.9, 0.35 + intensity * 1.4, 0.7 + intensity * 0.9);
      }

      // 2. Update standing-wave pressure colors along the full duct length.
      const posAttr = airGeo.attributes.position as T.BufferAttribute;
      const colAttr = airGeo.attributes.color as T.BufferAttribute;
      let peakP = 220;
      for (let i = 0; i < L.boreNodes; i++) {
        peakP = Math.max(peakP, Math.abs(s[L.boreStart + i] ?? 0));
      }
      const xStart = xMm(0);
      const lenMm = geom.length * MM;
      for (let i = 0; i < posAttr.count; i++) {
        const u = Math.max(0, Math.min(1, (posAttr.getX(i) - xStart) / lenMm));
        const idx = Math.min(L.boreNodes - 1, Math.round(u * (L.boreNodes - 1)));
        const pNorm = Math.max(-1, Math.min(1, (s[L.boreStart + idx] ?? 0) / peakP));
        const a = Math.abs(pNorm);
        if (pNorm >= 0) {
          colAttr.setXYZ(i, 0.96 * a, 0.64 * a, 0.24 * a);
        } else {
          colAttr.setXYZ(i, 0.30 * a, 0.88 * a, 0.80 * a);
        }
      }
      colAttr.needsUpdate = true;

      // 3. Update live 3D Bickley jet ribbon across the aperture cut-up.
      const uCore = s[3] ?? 0;
      const jetPower = Math.min(1, uCore / 18);
      channelGlowMat.opacity = isCutaway ? 0.12 + 0.45 * jetPower : 0.0;
      jetMat.opacity = 0.15 + 0.82 * jetPower;

      const jPos = jetGeo.attributes.position as T.BufferAttribute;
      const jCol = jetGeo.attributes.color as T.BufferAttribute;
      const jetW = geom.channelWidth * MM * 0.44;
      const bLab = (s[L.halfWidthIdx] ?? 0.00113) * MM;
      const yJ = (geom.edgeY - geom.edgeOffset) * MM;

      for (let k = 0; k < L.jetPoints; k++) {
        const frac = k / (L.jetPoints - 1);
        const xk = xMm(-0.5 * geom.cutupLength + frac * geom.cutupLength);
        const etaMm = (s[L.jetStart + k] ?? 0) * MM * 1.7;
        const yk = yJ + etaMm;
        jPos.setXYZ(2 * k, xk, yk, -jetW);
        jPos.setXYZ(2 * k + 1, xk, yk, isCutaway ? 0.35 : jetW);

        const split = Math.tanh(etaMm / Math.max(0.5, bLab));
        const rC = 0.38 + 0.58 * Math.max(0, split);
        const gC = 0.86 - 0.14 * Math.abs(split);
        const bC = 0.94 - 0.56 * Math.max(0, split);
        jCol.setXYZ(2 * k, rC, gC, bC);
        jCol.setXYZ(2 * k + 1, rC, gC, bC);
      }
      jPos.needsUpdate = true;
      jCol.needsUpdate = true;

      // 4. Howe vortex-shedding puff pulsing at the beveled edge tip.
      const fVortex = s[11] ?? 0;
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

      // 5. Aperture & open-end acoustic radiation plumes.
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

      // 6. Live 3D Physical Force Vectors (shown in Cutaway & Labium close-up).
      updateArrow(arrowBreath, (s[8] ?? 0) * 1000, 3.0, isCutaway);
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
