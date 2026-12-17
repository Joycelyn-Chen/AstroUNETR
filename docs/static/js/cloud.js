/* Minimal WebGL point-cloud renderer for the SB 230 snapshot (no dependencies). */
(function () {
  const VS = `
    attribute vec4 p;
    uniform float yaw, pitch, zoom, aspect, size, offx;
    varying float v;
    void main() {
      vec3 q = p.xyz / 255.0 - 0.5;
      float cy = cos(yaw), sy = sin(yaw), cp = cos(pitch), sp = sin(pitch);
      vec3 r = vec3(cy * q.x - sy * q.y, sy * q.x + cy * q.y, q.z);
      vec3 s = vec3(r.x, cp * r.z - sp * r.y, cp * r.y + sp * r.z);
      float persp = 2.6 / (2.6 + s.z);
      vec2 xy = s.xy * persp * zoom;
      xy.x /= max(aspect, 1.0); xy.y *= min(aspect, 1.0);
      gl_Position = vec4(xy.x + offx, xy.y, s.z * 0.5, 1.0);
      gl_PointSize = size * persp;
      v = p.w / 255.0;
    }`;
  const FS = `
    precision mediump float;
    uniform vec3 flat_; uniform float useFlat, alpha, round_, own;
    varying float v;
    vec3 viridis(float t) {
      vec3 c0 = vec3(68., 1., 84.), c1 = vec3(71., 44., 122.), c2 = vec3(59., 81., 139.), c3 = vec3(44., 113., 142.),
           c4 = vec3(33., 144., 141.), c5 = vec3(39., 173., 129.), c6 = vec3(92., 200., 99.), c7 = vec3(170., 220., 50.),
           c8 = vec3(253., 231., 37.);
      float x = clamp(t, 0.0, 1.0) * 8.0;
      vec3 c = mix(c0, c1, clamp(x, 0., 1.));
      c = mix(c, c2, clamp(x - 1., 0., 1.)); c = mix(c, c3, clamp(x - 2., 0., 1.));
      c = mix(c, c4, clamp(x - 3., 0., 1.)); c = mix(c, c5, clamp(x - 4., 0., 1.));
      c = mix(c, c6, clamp(x - 5., 0., 1.)); c = mix(c, c7, clamp(x - 6., 0., 1.));
      c = mix(c, c8, clamp(x - 7., 0., 1.));
      return c / 255.0;
    }
    void main() {
      if (round_ > 0.5 && length(gl_PointCoord - 0.5) > 0.5) discard;
      // stored values span log n = -4.80..-1.48; the paper's colour bar spans -5.0..-1.5
      // the bubble is stored on its own range, as the K3D export colours it
      float t = own > 0.5 ? v : (-4.8008 + v * 3.3225 + 5.0) / 3.5;
      gl_FragColor = vec4(useFlat > 0.5 ? flat_ : viridis(t), alpha);
    }`;

  let dataPromise;
  function load() {
    dataPromise = dataPromise || Promise.all([
      fetch('static/data/sb230_213myr.json').then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }),
      fetch('static/data/sb230_213myr.bin').then(r => { if (!r.ok) throw new Error(r.status); return r.arrayBuffer(); })
    ]);
    return dataPromise;
  }

  window.createCloud = async function (canvas, opts) {
    const state = Object.assign({
      yaw: 0.75, pitch: 0.28, zoom: 1.35, offx: 0, gas: true, sb: true, sn: true,
      gasAlpha: 0.32, highlight: true, spin: true, interactive: false
    }, opts);
    const gl = canvas.getContext('webgl', { antialias: true, alpha: true, premultipliedAlpha: false });
    if (!gl) throw new Error('WebGL unavailable');
    const [meta, buf] = await load();

    const prog = gl.createProgram();
    [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]].forEach(([type, src]) => {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src); gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      gl.attachShader(prog, sh);
    });
    gl.linkProgram(prog); gl.useProgram(prog);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(buf), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, 'p');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 4, gl.UNSIGNED_BYTE, false, 4, 0);
    const U = {};
    ['yaw', 'pitch', 'zoom', 'aspect', 'size', 'offx', 'flat_', 'useFlat', 'alpha', 'round_', 'own']
      .forEach(n => U[n] = gl.getUniformLocation(prog, n));
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    function draw() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      gl.viewport(0, 0, w, h);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      const scale = Math.min(w, h) / 700 * state.zoom;
      gl.uniform1f(U.yaw, state.yaw); gl.uniform1f(U.pitch, state.pitch);
      gl.uniform1f(U.zoom, state.zoom); gl.uniform1f(U.aspect, w / h);
      gl.uniform1f(U.offx, state.offx);
      const layer = (start, count, size, alpha, flat, round) => {
        gl.uniform1f(U.size, Math.max(1, size * scale));
        gl.uniform1f(U.alpha, alpha);
        gl.uniform1f(U.useFlat, flat ? 1 : 0);
        if (flat) gl.uniform3fv(U.flat_, flat);
        gl.uniform1f(U.round_, round ? 1 : 0);
        gl.uniform1f(U.own, start === meta.gas ? 1 : 0);
        gl.drawArrays(gl.POINTS, start, count);
      };
      // translucent gas first, then the bubble (depth-tested), then supernovae on top
      if (state.gasAlpha >= 0.99) gl.enable(gl.DEPTH_TEST); else gl.disable(gl.DEPTH_TEST);
      if (state.gas) layer(0, meta.gas, 4.2, state.gasAlpha, null, false);
      gl.enable(gl.DEPTH_TEST);
      if (state.sb) layer(meta.gas, meta.sb, 3.0, 0.95, state.highlight ? [1.0, 0.56, 0.62] : null, false);
      gl.disable(gl.DEPTH_TEST);
      if (state.sn) layer(meta.gas + meta.sb, meta.sn, 10, 1, [1.0, 0.62, 0.2], true);
    }

    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (still) state.spin = false;
    let visible = false, dirty = true, last = 0;
    function frame(t) {
      if (!visible) return;
      const dt = last ? Math.min(t - last, 50) : 16;
      last = t;
      if (state.spin) { state.yaw += dt * 0.00012; dirty = true; }
      if (dirty) { draw(); dirty = false; }
      requestAnimationFrame(frame);
    }
    new IntersectionObserver(([e]) => {
      const was = visible; visible = e.isIntersecting;
      if (visible && !was) { last = 0; dirty = true; requestAnimationFrame(frame); }
    }).observe(canvas);
    new ResizeObserver(() => dirty = true).observe(canvas);

    if (state.interactive) {
      let drag = null;
      canvas.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY]; state.spin = false; canvas.setPointerCapture(e.pointerId); });
      canvas.addEventListener('pointermove', e => {
        if (!drag) return;
        state.yaw += (e.clientX - drag[0]) * 0.008;
        state.pitch = Math.max(-1.5, Math.min(1.5, state.pitch + (e.clientY - drag[1]) * 0.008));
        drag = [e.clientX, e.clientY]; dirty = true;
      });
      ['pointerup', 'pointercancel'].forEach(n => canvas.addEventListener(n, () => drag = null));
    }
    return { state, redraw: () => dirty = true };
  };
})();
