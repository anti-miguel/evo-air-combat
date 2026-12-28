/* Orthographic projection in east, north, up coordinates. */
(() => {
  "use strict";
  const blue = "#3b9eff", orange = "#ff6a3d", ink = "#c9d1d9", muted = "#8b949e";
  const colors = [blue, orange];
  const palettes = [
    ["#175d9e", "#2780cc", blue, "#82c5ff", "#cae7ff", "#102943"],
    ["#ae3717", "#d34b22", orange, "#ff9976", "#ffd0b6", "#48241b"]
  ];
  const tau = 2 * Math.PI;
  const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
  const range = a => Math.hypot(a[4]-a[1], a[5]-a[2], a[6]-a[3]);
  function before(frames, t) {
    let lo = 0, hi = frames.length - 1;
    while (lo + 1 < hi) {
      const m = (lo + hi) >> 1;
      if (frames[m][0] <= t) lo = m;
      else hi = m;
    }
    return lo;
  }

  function sample(frames, t, out) {
    const i = before(frames, t), a = frames[i], b = frames[i + 1];
    const w = clamp((t - a[0]) / (b[0] - a[0]), 0, 1);
    for (let k = 0; k < 7; k++) out[k] = a[k] + w * (b[k] - a[k]);
    // Quaternions q and -q denote the same orientation. Take the short arc.
    for (let k = 7; k < 15; k += 4) {
      let dot = 0, len = 0;
      for (let j = k; j < k + 4; j++) dot += a[j] * b[j];
      const v = dot < 0 ? -w : w;
      for (let j = k; j < k + 4; j++) {
        out[j] = (1 - w) * a[j] + v * b[j];
        len += out[j] * out[j];
      }
      len = Math.sqrt(len);
      for (let j = k; j < k + 4; j++) out[j] /= len;
    }
    return i;
  }

  function line(c, x1, y1, x2, y2) {
    c.beginPath(); c.moveTo(x1, y1); c.lineTo(x2, y2); c.stroke();
  }
  function dot(c, x, y, r, color) {
    c.fillStyle = color;
    c.beginPath(); c.arc(x, y, r, 0, tau); c.fill();
  }

  // A small fixed mesh in the aircraft's forward, left, up frame.
  const vertices = [
    [1.32,0,0],[.47,.125,0],[.47,-.125,0],[.45,0,.135],[.45,0,-.1],
    [-.72,.16,0],[-.72,-.16,0],[-.76,0,.13],[-.76,0,-.12],
    [-.48,.93,-.02],[-.62,.93,-.02],[-.35,.14,0],
    [-.48,-.93,-.02],[-.62,-.93,-.02],[-.35,-.14,0],
    [-.47,.1,.07],[-1.02,.19,.51],[-.92,.17,.04],
    [-.47,-.1,.07],[-1.02,-.19,.51],[-.92,-.17,.04],
    [-.96,.45,-.02],[-1.04,.42,-.02],[-.98,.12,0],
    [-.96,-.45,-.02],[-1.04,-.42,-.02],[-.98,-.12,0],
    [.68,0,.13],[.23,.085,.14],[.23,-.085,.14],[.06,0,.14],[.3,0,.211],
    [-.91,.123,-.01],[-.91,-.123,-.01],[-.91,0,.09],[-.91,0,-.09]
  ];
  const faces = [
    [2,1,9,10,5],[2,2,12,13,6],[3,1,9,11],[3,2,12,14],
    [2,11,21,22,23,5],[2,14,24,25,26,6],[3,15,16,17],[3,18,19,20],
    [1,5,7,34,32],[1,6,7,34,33],[0,5,8,35,32],[0,6,8,35,33],[5,32,34,33,35],
    [3,0,1,3],[4,0,2,3],[1,0,1,4],[2,0,2,4],
    [2,1,3,7,5],[3,2,3,7,6],[0,1,4,8,5],[1,2,4,8,6],
    [5,27,28,30,29],[5,27,31,29],[4,27,31,28]
  ].map(v => ({shade:v[0], indices:v.slice(1), depth:0}));
  const screen = vertices.map(() => new Float64Array(3));
  const sortByDepth = (a,b) => a.depth - b.depth;
  const dashed = [4, 5], solid = [], guide = [2, 5];
  const views = {
    "952000-m0": [53.7, 2.94, .99],
    "952003-m1": [30.3, .25, .6],
    "952002-m0": [39.1, .68, .68],
    "942015-m1": [51.6, -.65, .56],
    "942008-m1": [44.8, 1.28, .54],
    "942011-m0": [35.8, -.3, .55]
  };
  class Camera {
    constructor() {
      this.yaw = 0; this.pitch = 0; this.zoom = 1;
      this.earliest = new Float64Array(15);
      this.latest = new Float64Array(15);
    }
    reset(fight) {
      const view = views[fight.id] || [fight.duration_s / 2, -.8, .58];
      this.yaw = view[1]; this.pitch = view[2]; this.zoom = 1;
      return Math.min(fight.duration_s, view[0]);
    }
    orbit(dx, dy) {
      this.yaw = (this.yaw + dx) % tau;
      this.pitch = clamp(this.pitch + dy, -1.51, 1.51);
    }
    magnify(factor) { this.zoom = clamp(this.zoom * factor, .4, 5) }
    x(e, n) { return this.ca * e + this.sa * n }
    y(e, n, z) { return (this.sa * e - this.ca * n) * this.sp - z * this.cp }
    depth(e, n, z) { return (this.sa * e - this.ca * n) * this.cp + z * this.sp }
    px(f, k) { return this.ox + this.scale * this.x(f[k], f[k+1]) }
    py(f, k) { return this.oy + this.scale * this.y(f[k], f[k+1], f[k+2]) }
    fit(frames, t, w, h) {
      this.ca = Math.cos(this.yaw); this.sa = Math.sin(this.yaw);
      this.cp = Math.cos(this.pitch); this.sp = Math.sin(this.pitch);
      this.mobile = w < 550;
      this.tail = 22;
      // Include fractional endpoints so the tracking camera moves between log samples.
      this.first = sample(frames, Math.max(0, t - this.tail), this.earliest);
      const last = sample(frames, Math.max(7, t + 1.2), this.latest) + 1;
      let xl = Infinity, yl = Infinity, xh = -Infinity, yh = -Infinity;
      let z0 = Infinity, z1 = -Infinity;
      for (let i = this.first; i <= last; i++) {
        const f = i === this.first ? this.earliest : i === last ? this.latest : frames[i];
        for (let k = 1; k < 7; k += 3) {
          const x = this.x(f[k], f[k+1]), y = this.y(f[k], f[k+1], f[k+2]);
          xl = Math.min(xl, x); xh = Math.max(xh, x);
          yl = Math.min(yl, y); yh = Math.max(yh, y);
          z0 = Math.min(z0, f[k+2]); z1 = Math.max(z1, f[k+2]);
        }
      }
      const padX = this.mobile ? 90 : 162;
      const padY = this.mobile ? 99 : 111;
      this.scale = Math.max(.001, Math.min((w-padX) / Math.max(80,xh-xl),
                                            (h-padY) / Math.max(80,yh-yl))) * this.zoom;
      this.ox = (w - (this.mobile ? 15 : 0) - (xl+xh)*this.scale) / 2;
      this.oy = (h - 22 - (yl+yh)*this.scale) / 2;
      this.floor = z0 - Math.max(8, (z1 - z0) * .06);
    }
    grid(c, w, h) {
      // The reference plane follows local altitude. Grid spacing stays in world units.
      const step = 2 ** Math.round(Math.log2(84 / this.scale));
      const centerU = (w/2 - this.ox) / this.scale;
      const centerV = (h/2 - this.oy) / this.scale;
      if (Math.abs(this.sp) < .03) return;
      const v = (centerV + this.floor*this.cp) / this.sp;
      const east = Math.round((centerU*this.ca + v*this.sa) / step);
      const north = Math.round((centerU*this.sa - v*this.ca) / step);
      const count = Math.ceil(w / (this.scale*step) * .68) + 2;
      c.lineWidth = 1;
      c.strokeStyle = "#354456";
      for (let j = -count; j <= count; j++) {
        for (let i = -count; i <= count; i++) {
          const dist = (i*i+j*j) / (count*count);
          if (dist >= 1) continue;
          const e = (east+i)*step, n = (north+j)*step;
          const x = this.ox + this.scale*this.x(e,n);
          const y = this.oy + this.scale*this.y(e,n,this.floor);
          const fade = Math.min(1, (h-y)/65, y/75, Math.abs(this.sp)*4);
          if (fade <= 0) continue;
          c.globalAlpha = .39 * (1-dist) * fade;
          c.beginPath();
          c.moveTo(x + step*this.ca*this.scale, y + step*this.sa*this.sp*this.scale);
          c.lineTo(x,y);
          c.lineTo(x + step*this.sa*this.scale, y - step*this.ca*this.sp*this.scale);
          c.stroke();
        }
      }
      c.globalAlpha = 1;
    }
    jet(c, f, side) {
      const k = 1 + side*3, t = 7 + side*4;
      const x = this.px(f,k), y = this.py(f,k);
      const s = this.mobile ? 16 : 24;
      const a = f[t], b = f[t+1], d = f[t+2], e = f[t+3];
      const palette = palettes[side];
      for (let i = 0; i < vertices.length; i++) {
        const p = vertices[i], u = p[0], v = p[1], w = p[2];
        const east = (1-2*(d*d+e*e))*u + 2*(b*d-a*e)*v + 2*(b*e+a*d)*w;
        const north = 2*(b*d+a*e)*u + (1-2*(b*b+e*e))*v + 2*(d*e-a*b)*w;
        const z = 2*(b*e-a*d)*u + 2*(d*e+a*b)*v + (1-2*(b*b+d*d))*w;
        const pt = screen[i];
        pt[0] = x + s*this.x(east,north);
        pt[1] = y + s*this.y(east,north,z);
        pt[2] = this.depth(east,north,z);
      }
      for (const face of faces) {
        let depth = 0;
        for (const i of face.indices) depth += screen[i][2];
        face.depth = depth / face.indices.length;
      }
      faces.sort(sortByDepth);
      c.lineJoin = "round";
      c.lineWidth = .65;
      for (const face of faces) {
        const idx = face.indices;
        c.fillStyle = palette[face.shade];
        c.strokeStyle = palette[Math.min(face.shade + 1,4)];
        c.beginPath(); c.moveTo(screen[idx[0]][0],screen[idx[0]][1]);
        for (let i = 1; i < idx.length; i++) c.lineTo(screen[idx[i]][0],screen[idx[i]][1]);
        c.closePath(); c.fill(); c.stroke();
      }
    }
    compass(c, h) {
      const x = this.mobile ? 33 : 53, y = h - (this.mobile ? 36 : 49);
      const r = this.mobile ? 18 : 25;
      c.font = "11px Consolas, monospace"; c.textAlign = "center"; c.textBaseline = "middle";
      c.lineWidth = 1.25; c.strokeStyle = muted; c.fillStyle = ink;
      for (let k = 0; k < 3; k++) {
        const u = k===0 ? this.ca : k===1 ? this.sa : 0;
        const v = k===0 ? this.sa*this.sp : k===1 ? -this.ca*this.sp : -this.cp;
        line(c, x, y, x + u*r, y + v*r);
        if (u*u+v*v > .12) c.fillText(k===0 ? "E" : k===1 ? "N" : "U",x+u*(r+10),y+v*(r+10));
      }
      dot(c,x,y,2,ink);
    }
    draw(c, w, h, frames, current, index) {
      const t = current[0];
      this.fit(frames, t, w, h);
      c.clearRect(0,0,w,h);
      this.grid(c,w,h);
      for (let side = 0; side < 2; side++) {
        const k = side*3+1;
        const x = this.px(current,k), y = this.py(current,k);
        const baseY = this.oy + this.scale * this.y(current[k],current[k+1],this.floor);
        c.strokeStyle = colors[side]; c.lineWidth = 1;
        c.globalAlpha = .48;
        c.setLineDash(guide); line(c,x,y,x,Math.min(baseY,h-39)); c.setLineDash(solid);
        if (baseY <= h-39) dot(c,x,baseY,2.4,colors[side]);
        c.globalAlpha = 1;
      }
      c.lineJoin = "round"; c.lineCap = "round";
      for (let side = 0; side < 2; side++) {
        const k = side*3+1, first = this.first;
        c.strokeStyle = colors[side]; c.lineWidth = this.mobile ? 2.2 : 2.8;
        c.setLineDash(side ? dashed : solid);
        // Batching preserves the dash phase and bounds the number of path strokes.
        let length = 0;
        for (let i = first; i <= index; i += 5) {
          const a = i === first ? this.earliest : frames[i];
          c.globalAlpha = Math.pow(clamp(1 - (t-a[0]) / this.tail, .025, 1), .72);
          let x = this.px(a,k), y = this.py(a,k);
          c.lineDashOffset = length;
          c.beginPath(); c.moveTo(x,y);
          for (let j = i+1; j <= Math.min(i+5,index+1); j++) {
            const b = j > index ? current : frames[j];
            const nx = this.px(b,k), ny = this.py(b,k);
            c.lineTo(nx,ny);
            length += Math.hypot(nx-x,ny-y);
            x = nx; y = ny;
          }
          c.stroke();
        }
        c.lineDashOffset = 0; c.globalAlpha = 1; c.setLineDash(solid);
      }
      const ownNear = this.depth(current[1]-current[4],current[2]-current[5],current[3]-current[6]) > 0;
      this.jet(c,current,ownNear ? 1 : 0); this.jet(c,current,ownNear ? 0 : 1);
      this.compass(c,h);
    }
  }

  function thumbnail(c, w, h, frames) {
    let left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity;
    const x = (f,k) => .8*f[k] - .6*f[k+1];
    const y = (f,k) => -.34*f[k] - .45*f[k+1] - .82*f[k+2];
    for (const f of frames) {
      for (let k = 1; k <= 4; k += 3) {
        left = Math.min(left,x(f,k)); right = Math.max(right,x(f,k));
        top = Math.min(top,y(f,k)); bottom = Math.max(bottom,y(f,k));
      }
    }
    const s = Math.min((w-6)/(right-left), (h-6)/(bottom-top));
    c.clearRect(0,0,w,h); c.lineWidth = 1.25; c.lineJoin = "round";
    for (let side = 0; side < 2; side++) {
      const k = side*3+1;
      c.strokeStyle = colors[side]; c.beginPath();
      for (let i = 0; i < frames.length; i += 2) {
        const f = frames[i];
        c.lineTo(w/2+(x(f,k)-(right+left)/2)*s, h/2+(y(f,k)-(bottom+top)/2)*s);
      }
      c.stroke();
    }
  }
  window.PigScene = { Camera, sample, range, clamp, thumbnail, colors, line, dot };
})();
