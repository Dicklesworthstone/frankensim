// What worker.js and the wasm glue expect of their global scope and an audio worklet does not have.
// Import it before them. The text coders are UTF-8 only, which is all the glue asks for. The clock
// counts whole milliseconds: sums of many readings are right on average, one short interval is not.
globalThis.self ??= globalThis;
globalThis.performance ??= { now: () => Date.now() };
globalThis.TextDecoder ??= class {
  decode(bytes = new Uint8Array()) {
    let text = '';
    for (let i = 0; i < bytes.length;) {
      const lead = bytes[i++];
      const more = lead < 0x80 ? 0 : lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
      let code = more ? lead & (0x3f >> more) : lead;
      for (let k = 0; k < more; k++) code = (code << 6) | (bytes[i++] & 0x3f);
      text += String.fromCodePoint(code);
    }
    return text;
  }
};
globalThis.TextEncoder ??= class {
  encode(text) {
    const bytes = [];
    for (const char of text) {
      const code = char.codePointAt(0);
      if (code < 0x80) bytes.push(code);
      else if (code < 0x800) bytes.push(0xc0 | (code >> 6), 0x80 | (code & 0x3f));
      else if (code < 0x10000) bytes.push(0xe0 | (code >> 12), 0x80 | ((code >> 6) & 0x3f), 0x80 | (code & 0x3f));
      else bytes.push(0xf0 | (code >> 18), 0x80 | ((code >> 12) & 0x3f), 0x80 | ((code >> 6) & 0x3f), 0x80 | (code & 0x3f));
    }
    return Uint8Array.from(bytes);
  }

  encodeInto(text, view) {
    const bytes = this.encode(text);
    view.set(bytes);
    return { read: text.length, written: bytes.length };
  }
};
