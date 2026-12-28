(() => {
  "use strict";
  const {Camera, sample, range, clamp, thumbnail, colors, line, dot} = window.PigScene;
  const fights = window.PIG_REPLAYS.fights;
  const $ = id => document.getElementById(id);
  const stage = $("scene"), slider = $("seek"), picker = $("choose");
  const camera = new Camera(), now = new Float64Array(15);
  const buttons = [], previews = [];
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const seconds = t => t.toFixed(1) + " s";
  const number = new Intl.NumberFormat("en-US", {maximumFractionDigits:0});
  const meters = n => number.format(n) + " m";
  const outcome = f => f.event === "zone" ? "Zone win" : "Cannon";
  const description = f => seconds(f.duration_s) + " | " + outcome(f);
  let fight, time, speed = 1, playing = false, previous = 0, pending = 0;
  let plot, view, overlay, bounds, lastLabel = "";

  function surface(canvas) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(w*dpr); canvas.height = Math.round(h*dpr);
    const c = canvas.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    return {c,w,h};
  }

  function library() {
    fights.forEach((f,i) => {
      const option = document.createElement("option");
      option.value = String(i); option.textContent = f.title;
      picker.append(option);
      const button = document.createElement("button");
      button.type = "button"; button.className = "fight";
      const preview = document.createElement("canvas");
      preview.setAttribute("aria-hidden", "true");
      const words = document.createElement("span");
      const title = document.createElement("strong"), info = document.createElement("small");
      title.textContent = f.title; info.textContent = description(f);
      words.append(title, info); button.append(preview, words);
      button.addEventListener("click", () => select(i));
      $("fights").append(button);
      buttons.push(button); previews.push(preview);
    });
  }

  function select(index) {
    stop();
    fight = fights[index];
    picker.value = String(index);
    buttons.forEach((b,i) => b.setAttribute("aria-pressed", String(i === index)));
    $("name").textContent = fight.title;
    $("details").textContent = description(fight) + " | Seed " + fight.id;
    $("announce").textContent = fight.title + ", " + description(fight);
    $("end").textContent = seconds(fight.duration_s);
    slider.max = fight.duration_s;
    lastLabel = "";
    time = camera.reset(fight);
    resize();
  }

  function resize() {
    view = surface(stage); plot = surface($("chart")); overlay = surface($("cursor"));
    previews.forEach((canvas,i) => {
      if (!canvas.clientWidth) return;
      const {c,w,h} = surface(canvas);
      thumbnail(c,w,h,fights[i].frames);
    });
    chart();
    draw();
  }

  const hx = t => bounds.left + bounds.width*t/fight.duration_s;
  const ry = r => bounds.top + bounds.band*(1 - r/bounds.highRange);
  const ay = a => bounds.lower + bounds.band*(bounds.highAlt-a)/(bounds.highAlt-bounds.lowAlt);

  function chart() {
    const {c,w,h} = plot;
    const frames = fight.frames;
    let highRange = 0, lowAlt = Infinity, highAlt = -Infinity;
    for (const f of frames) {
      highRange = Math.max(highRange,range(f));
      lowAlt = Math.min(lowAlt,f[3],f[6]); highAlt = Math.max(highAlt,f[3],f[6]);
    }
    const left = 5, width = w-left-(w < 320 ? 44 : 55), top = 6, lower = 73, band = h-101;
    bounds = {left, width, top, lower, band, highRange, lowAlt, highAlt};
    c.font = "11px Consolas, monospace"; c.fillStyle = "#8b949e";
    c.strokeStyle = "#26303b"; c.lineWidth = 1;
    c.textBaseline = "bottom";
    const count = width < 188 ? 2 : width < 360 ? 3 : width < 600 ? 5 : 6;
    for (let i = 0; i <= count; i++) {
      const t = fight.duration_s*i/count, x = hx(t);
      c.textAlign = !i ? "left" : i === count ? "right" : "center";
      c.fillText((i ? t.toFixed(1) : "0") + " s",x,h);
      line(c,x,top,x,lower+band);
    }
    for (const y of [top, top+band, lower, lower+band]) line(c,left,y,left+width,y);
    c.textAlign = "right"; c.textBaseline = "middle";
    c.fillText(number.format(highRange),w-1,top);
    c.fillText("0",w-1,top+band);
    c.fillText(number.format(highAlt),w-1,lower);
    c.fillText(number.format(lowAlt),w-1,lower+band);
    c.lineJoin = "round"; c.lineWidth = 1.65;
    for (let k = 0; k < 3; k++) {
      c.beginPath(); c.strokeStyle = k ? colors[k-1] : "#c9d1d9";
      if (k === 2) c.setLineDash([4,3]);
      for (const f of frames) c.lineTo(hx(f[0]),k ? ay(f[k*3]) : ry(range(f)));
      c.stroke();
    }
    c.setLineDash([]);
    $("chart").setAttribute("aria-label", "Range up to " + meters(highRange) +
      ". Altitudes " + meters(lowAlt) + " to " + meters(highAlt) +
      ". Time runs left to right. The slider moves the cursor.");
  }

  function mark(r) {
    const {c,w,h} = overlay;
    const x = hx(time);
    c.clearRect(0,0,w,h);
    c.lineWidth = 1; c.strokeStyle = "#b5bec9";
    line(c,x,1,x,bounds.lower+bounds.band+5);
    dot(c,x,ry(r),3.2,"#c9d1d9");
    dot(c,x,ay(now[3]),3.2,colors[0]); dot(c,x,ay(now[6]),3.2,colors[1]);
  }

  function draw() {
    const i = sample(fight.frames, time, now);
    camera.draw(view.c,view.w,view.h,fight.frames,now,i);
    const r = range(now);
    mark(r);
    slider.value = time;
    $("progress").style.width = 100*time/fight.duration_s + "%";
    const label = seconds(time);
    if (label !== lastLabel || !playing || time === fight.duration_s) {
      $("current").textContent = label;
      slider.setAttribute("aria-valuetext", label + " of " + seconds(fight.duration_s));
      lastLabel = label;
    }
    readout("range",r); readout("alt-own",now[3]); readout("alt-target",now[6]);
  }

  function readout(id,value) {
    const el = $(id), label = meters(value);
    if (el.textContent !== label) el.textContent = label;
  }

  function playbackIcon() {
    const action = playing ? "Pause" : "Play";
    $("play").setAttribute("aria-label",action); $("play").title = action + " (Space)";
    $("play-icon").setAttribute("d",playing ? "M6 4h4v16H6zM14 4h4v16h-4z" : "M7 4 20 12 7 20Z");
  }
  function stop() {
    playing = false;
    cancelAnimationFrame(pending); pending = 0;
    playbackIcon();
  }
  function frame(stamp) {
    if (!playing) return;
    time = Math.min(fight.duration_s, time + Math.max(0,stamp-previous)*speed/1000);
    previous = stamp;
    if (time >= fight.duration_s) stop();
    else pending = requestAnimationFrame(frame);
    draw();
  }
  function toggle() {
    if (playing) { stop(); draw(); return }
    if (time >= fight.duration_s) time = 0;
    playing = true; previous = performance.now(); playbackIcon();
    pending = requestAnimationFrame(frame);
  }
  function seek(t) {
    stop();
    time = clamp(t,0,fight.duration_s);
    draw();
  }
  function zoom(factor) { camera.magnify(factor); draw() }
  function reset() { camera.reset(fight); draw() }
  $("play").addEventListener("click", toggle);
  $("start").addEventListener("click", () => seek(0));
  $("speed").addEventListener("change", e => { speed = Number(e.target.value) });
  picker.addEventListener("change", () => select(Number(picker.value)));
  slider.addEventListener("input", () => seek(Number(slider.value)));
  slider.addEventListener("keydown", e => {
    if (!["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(e.key)) return;
    e.preventDefault();
    seek(time + (e.key === "ArrowLeft" || e.key === "ArrowDown" ? -.1 : .1));
  });
  $("plus").addEventListener("click", () => zoom(1.2));
  $("minus").addEventListener("click", () => zoom(1/1.2));
  $("reset").addEventListener("click", reset);
  stage.addEventListener("keydown", e => {
    switch (e.key) {
      case "ArrowLeft": camera.orbit(-.12,0); break;
      case "ArrowRight": camera.orbit(.12,0); break;
      case "ArrowUp": camera.orbit(0,.1); break;
      case "ArrowDown": camera.orbit(0,-.1); break;
      case "+": case "=": camera.magnify(1.2); break;
      case "-": camera.magnify(1/1.2); break;
      case "r": case "R": camera.reset(fight); break;
      case " ": e.preventDefault(); if (!e.repeat) toggle(); return;
      default: return;
    }
    e.preventDefault(); draw();
  });
  stage.addEventListener("wheel", e => {
    e.preventDefault();
    zoom(Math.exp(-clamp(e.deltaY*(e.deltaMode ? 16 : 1), -160, 160)*.0018));
  }, {passive:false});
  const pointers = new Map();
  stage.addEventListener("pointerdown", e => {
    if (e.button !== 0 || pointers.size >= 2) return;
    stage.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId,{x:e.clientX, y:e.clientY});
  });
  stage.addEventListener("pointermove", e => {
    const last = pointers.get(e.pointerId);
    if (!last) return;
    if (pointers.size === 1) {
      camera.orbit((e.clientX-last.x)*.008,(e.clientY-last.y)*.007);
    } else {
      for (const p of pointers.values()) if (p !== last) {
        const old = Math.hypot(p.x-last.x,p.y-last.y);
        const fresh = Math.hypot(p.x-e.clientX,p.y-e.clientY);
        if (old > 1 && fresh > 1) camera.magnify(fresh/old);
      }
    }
    last.x = e.clientX; last.y = e.clientY; draw();
  });
  for (const type of ["pointerup","pointercancel","lostpointercapture"]) {
    stage.addEventListener(type, e => pointers.delete(e.pointerId));
  }
  const cursor = $("cursor");
  function chartSeek(e) {
    const x = e.clientX - cursor.getBoundingClientRect().left;
    seek((x-bounds.left)/bounds.width*fight.duration_s);
  }
  cursor.addEventListener("pointerdown", e => {
    cursor.setPointerCapture(e.pointerId); chartSeek(e);
  });
  cursor.addEventListener("pointermove", e => {
    if (cursor.hasPointerCapture(e.pointerId)) chartSeek(e);
  });
  for (const [id,dialog] of [["help","guide"],["about","project"]]) {
    $(id).addEventListener("click", () => { stop(); $(dialog).showModal() });
  }
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop() });
  motion.addEventListener("change", e => { if (e.matches) stop() });
  window.addEventListener("resize", resize);
  library();
  select(0);
})();
