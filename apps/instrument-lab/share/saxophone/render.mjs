// Use the actual instrument, fingering and solved pressure trace. Call
// render on a muted 1200×630 Playwright page opened on the recital.
export async function render(page,file) {
  await page.setViewportSize({width:1200,height:630});
  await page.locator("#seek").fill("1060800");
  await page.locator("#renderer").filter({hasText:/Fast|FrankenThreeD/}).waitFor();
  await page.waitForFunction(()=>document.querySelector("#gap").value.length>0);
  await page.evaluate(async()=>{
    await document.fonts.ready;
    const piece=document.getElementById("piece");
    const link=document.createElement("div");
    link.id="link";
    link.textContent="frankensim.org/saxophone";
    piece.append(link);
    document.querySelector("#kicker").textContent="Instrument Lab";
  });
  await page.addStyleTag({content:`
    main{width:1200px;height:630px;min-height:0;--gutter:76px;
      background:radial-gradient(ellipse 450px 480px at 77% 49%,#345e60 0%,#173738 44%,transparent 95%),
        linear-gradient(138deg,#101d20,#071113 72%)}
    main::before{opacity:.17}
    #stage{position:absolute;inset:0;padding:0;display:block}
    header{height:130px;border:none}
    #logo{font-size:28px;letter-spacing:-1.3px;gap:14px}#logo svg{width:48px}
    #kicker{font-size:20px;color:#b5c7c6;margin-left:8px;padding-left:24px}
    #viewport{top:-3%;height:106%;left:53%;width:46%;transform:rotate(-17deg)}
    #viewport #scene,#viewport .recital-film{top:0;left:0;width:100%;height:100%}
    #reticle{width:88%;border-color:#fff1c745}
    #reticle:after{inset:-8%;border-color:#ffe3b11c}
    #reticle:before{inset:21px;border-color:#ffe3b142}
    #piece{position:absolute;left:76px;top:157px;width:650px}
    #instrument{font-size:18px;letter-spacing:3.5px;gap:15px}
    #instrument b{width:41px}
    #piece h1{font-size:145px;line-height:1.04;margin:12px 0 8px -6px;letter-spacing:-8px}
    #piece h2{font-size:31px}
    #credit{font-size:19px;padding-top:4px;color:#dce6e2}
    #link{color:#b2d3c5;letter-spacing:.5px;margin-top:112px;font:18px Jet,monospace}
    #status,#actions,#settings,#modes,#screen,#about,#probes,#bar,#cursor,#camera,#views,#overlay,footer{display:none}
    #transport{background:none;border:0;position:absolute;left:75px;top:466px;width:553px;height:65px;overflow:hidden;padding:0}
    #timeline{height:82px;margin-top:0}#ribbon{filter:brightness(1.48)}
    `});
  await page.evaluate(()=>window.dispatchEvent(new Event("resize")));
  await page.waitForTimeout(880);
  await page.screenshot({path:file,type:"jpeg",quality:96,scale:"css"});
}
