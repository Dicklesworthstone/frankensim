import * as T from "three";

function plate(width: number, height = width) {
  const c = document.createElement("canvas");
  c.width = width; c.height = height;
  const pen = c.getContext("2d")!;
  pen.textAlign = "center";
  pen.textBaseline = "middle";
  pen.lineJoin = pen.lineCap = "round";
  function finish(flip = true) {
    // A canvas is mutable and would keep invalidating Cinematic's still.
    const data = pen.getImageData(0, 0, width, height).data;
    const row = width * 4;
    if (flip) for (let i = 0; i < height / 2; i++) {
      const a = i * row, b = (height - i - 1) * row;
      const hold = data.slice(a, a + row);
      data.copyWithin(a, b, b + row); data.set(hold, b);
    }
    const texture = new T.DataTexture(new Uint8Array(data.buffer), width, height);
    texture.anisotropy = 8;
    texture.colorSpace = T.SRGBColorSpace;
    texture.magFilter = T.LinearFilter;
    texture.minFilter = T.LinearMipmapLinearFilter;
    texture.generateMipmaps = texture.needsUpdate = true;
    return texture;
  }
  return { finish, pen };
}

function fillet(g: CanvasRenderingContext2D, r: number, w: number) {
  g.lineWidth = w;
  g.beginPath(); g.arc(0, 0, r, 0, Math.PI * 2); g.stroke();
}

function leaf(g: CanvasRenderingContext2D) {
  g.beginPath();
  g.moveTo(0, 0);
  g.bezierCurveTo(32, -26, 36, -8, 75, 0);
  g.bezierCurveTo(52, -1, 28, 28, 0, 0);
  g.fill();
}

// Counterweight insert, printed on each side. The mark is a section
// through two standing waves in the tube.
export function medal() {
  const { pen: g, finish } = plate(1024);
  g.translate(512, 512);
  g.fillStyle = "#1b191a"; g.fillRect(-512, -512, 1024, 1024);
  g.strokeStyle = g.fillStyle = "#ffedbc";
  fillet(g, 498, 15); fillet(g, 455, 4); fillet(g, 444, 2);
  for (let j = 0; j < 120; j++) {
    g.rotate(Math.PI / 60);
    g.fillRect(-3, 467, 6, j % 5 === 0 ? 20 : 11);
  }
  for (let j = 0; j < 2; j++) {
    g.save();
    for (let k = 0; k < 10; k++) {
      g.rotate(-Math.PI / 24);
      g.save(); g.translate(0, 390); g.rotate(-.65); leaf(g); g.restore();
      g.save(); g.translate(0, 391); g.rotate(.57); leaf(g); g.restore();
    }
    g.restore(); g.rotate(Math.PI);
  }
  g.lineWidth = 12;
  for (let j = 1; j <= 2; j++) {
    g.beginPath();
    for (let x = -138; x <= 138; x++) g.lineTo(x, -157 + Math.sin(Math.PI * j * x / 138) * 62);
    g.stroke();
  }
  g.font = "bold 130px Georgia, serif"; g.fillText("FrankenSim", 0, 12, 724);
  g.font = "bold 46px Georgia, serif"; g.fillText("T E N O R    •    B ♭", 0, 139);
  g.font = "italic 54px Georgia, serif"; g.fillText("Op. 1   № 3", 0, 238);
  return finish();
}

// One ink layer on the actual bell surface. No offset decal to flicker
// through the metal as the model recedes. U runs along the spindle.
export function engraving(stem: number) {
  const { pen: g, finish } = plate(3072, 1536);
  g.scale(.75, .75);
  g.fillStyle = "#fff"; g.fillRect(0, 0, 4096, 2048);
  g.fillStyle = g.strokeStyle = "#654344";
  for (const side of [1, -1]) {
    g.save();
    g.translate((1 - 74 / stem) * 4096, side === 1 ? 512 : 1536);
    g.scale(.85 * side, 1.14 * side);   // unwrap the flare near the signature
    for (const mirror of [1, -1]) {
      g.save(); g.scale(mirror, 1);
      for (const up of [1, -1]) {
        g.save(); g.scale(1, up);
        g.lineWidth = 5;
        g.beginPath(); g.moveTo(0, -106);
        g.bezierCurveTo(80, -170, 202, -62, 295, -127);
        g.bezierCurveTo(410, -212, 499, -12, 380, -27);
        g.bezierCurveTo(317, -40, 408, -105, 400, -52); g.stroke();
        g.translate(321, -126);
        for (let i = 0; i < 4; i++) { g.rotate(-.47); g.scale(.82, .82); leaf(g); }
        g.restore();
      }
      g.restore();
    }
    g.font = "italic bold 118px Georgia, serif"; g.fillText("FrankenSim", 0, -15, 577);
    g.font = "bold 38px Georgia, serif"; g.fillText("M A R C E L L O", 0, 63);
    g.restore();
  }
  return finish(false);
}
