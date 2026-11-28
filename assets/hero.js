(function () {
  if (typeof THREE === 'undefined') {
    document.body.insertAdjacentHTML('beforeend',
      '<div style="position:absolute;top:48%;width:100%;text-align:center;color:#9fc3e6;font-size:15px">' +
      '3D engine could not be loaded - please check your internet connection (three.js is loaded from cdnjs).</div>');
    return;
  }
  var canvas = document.getElementById('c');
  var renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  var scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x060b18, 0.026);
  var camera = new THREE.PerspectiveCamera(42, 1, 0.1, 200);
  function resize() {
    var w = canvas.clientWidth || window.innerWidth, h = canvas.clientHeight || window.innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize);
  resize();

  scene.add(new THREE.AmbientLight(0x6688aa, 0.9));
  var key = new THREE.DirectionalLight(0xffffff, 1.1); key.position.set(5, 8, 6); scene.add(key);
  var rim = new THREE.PointLight(0x33ccff, 1.4, 40); rim.position.set(-6, 3, -4); scene.add(rim);

  // ---------- phased-array antenna panel (8 x 8 patches) ----------
  var ant = new THREE.Group(); ant.position.y = 0.8; scene.add(ant);
  var back = new THREE.Mesh(new THREE.BoxGeometry(4.7, 4.7, 0.12),
    new THREE.MeshStandardMaterial({ color: 0x8a97a8, metalness: 0.8, roughness: 0.35 }));
  back.position.z = -0.14; ant.add(back);
  var sub = new THREE.Mesh(new THREE.BoxGeometry(4.5, 4.5, 0.1),
    new THREE.MeshStandardMaterial({ color: 0x0b6b45, metalness: 0.1, roughness: 0.55 }));
  sub.position.z = -0.03; ant.add(sub);
  var gold = new THREE.MeshStandardMaterial({ color: 0xe0b43a, metalness: 0.95, roughness: 0.22 });
  var pg = new THREE.BoxGeometry(0.34, 0.34, 0.03), fg = new THREE.BoxGeometry(0.04, 0.22, 0.02);
  var NX = 8, SC = 0.56, i, j;
  for (i = 0; i < NX; i++) {
    for (j = 0; j < NX; j++) {
      var p = new THREE.Mesh(pg, gold); p.position.set((i - 3.5) * SC, (j - 3.5) * SC, 0.04); ant.add(p);
      if (j < NX - 1) { var f = new THREE.Mesh(fg, gold); f.position.set((i - 3.5) * SC, (j - 3.5) * SC + SC / 2, 0.03); ant.add(f); }
    }
  }
  var edges = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(4.7, 4.7, 0.3)),
    new THREE.LineBasicMaterial({ color: 0x4cc9ff }));
  edges.position.z = -0.1; ant.add(edges);

  // mast, bracket and base
  var mast = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.18, 4.7, 24),
    new THREE.MeshStandardMaterial({ color: 0x9aa7b8, metalness: 0.85, roughness: 0.3 }));
  mast.position.set(0, -3.9, 0); scene.add(mast);
  var base = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 1.1, 0.25, 32),
    new THREE.MeshStandardMaterial({ color: 0x3a4a63, metalness: 0.6, roughness: 0.5 }));
  base.position.set(0, -6.15, 0); scene.add(base);
  var grid = new THREE.GridHelper(44, 44, 0x1f7bd0, 0x0e2c52);
  grid.position.y = -6.28; grid.material.transparent = true; grid.material.opacity = 0.6; scene.add(grid);

  // ---------- live radiation lobe (array factor x cos element pattern) ----------
  var NT = 36, NP = 96, nv = (NT + 1) * (NP + 1);
  var pos = new Float32Array(nv * 3), col = new Float32Array(nv * 3), idx = [];
  for (i = 0; i < NT; i++) for (j = 0; j < NP; j++) {
    var a = i * (NP + 1) + j, b = a + NP + 1;
    idx.push(a, b, a + 1, b, b + 1, a + 1);
  }
  var geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  geo.setIndex(idx);
  var lobe = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
    vertexColors: true, transparent: true, opacity: 0.55, side: THREE.DoubleSide,
    depthWrite: false, blending: THREE.AdditiveBlending }));
  ant.add(lobe);
  var wire = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
    color: 0x66e0ff, wireframe: true, transparent: true, opacity: 0.12, depthWrite: false }));
  ant.add(wire);

  var sinT = [], cosT = [], sinP = [], cosP = [];
  for (i = 0; i <= NT; i++) { var th = (i / NT) * Math.PI / 2; sinT.push(Math.sin(th)); cosT.push(Math.cos(th)); }
  for (j = 0; j <= NP; j++) { var ph = (j / NP) * 2 * Math.PI; sinP.push(Math.sin(ph)); cosP.push(Math.cos(ph)); }
  function af(x) {                      // |sin(N pi x) / (N sin(pi x))|, spacing 0.5 lambda
    var s = Math.sin(Math.PI * x);
    if (Math.abs(s) < 1e-6) return 1;
    return Math.abs(Math.sin(NX * Math.PI * x) / (NX * s));
  }
  var tmpColor = new THREE.Color();
  function updateLobe(th0, ph0) {
    var u0x = Math.sin(th0) * Math.cos(ph0), u0y = Math.sin(th0) * Math.sin(ph0);
    for (var ii = 0; ii <= NT; ii++) {
      for (var jj = 0; jj <= NP; jj++) {
        var ux = sinT[ii] * cosP[jj], uy = sinT[ii] * sinP[jj];
        var v = af(0.5 * (ux - u0x)) * af(0.5 * (uy - u0y)) * cosT[ii];
        var db = 20 * Math.log10(Math.max(v, 1e-3));
        var s = Math.max(0, (db + 32) / 32), r = 0.2 + 4.2 * s, k = (ii * (NP + 1) + jj) * 3;
        pos[k] = r * ux; pos[k + 1] = r * uy; pos[k + 2] = r * cosT[ii];
        tmpColor.setHSL((1 - s) * 0.68, 1, 0.5);
        col[k] = tmpColor.r; col[k + 1] = tmpColor.g; col[k + 2] = tmpColor.b;
      }
    }
    geo.attributes.position.needsUpdate = true;
    geo.attributes.color.needsUpdate = true;
  }

  // wavefronts travelling along the steered beam + a tracked user device
  var zAxis = new THREE.Vector3(0, 0, 1), dir = new THREE.Vector3(0, 0, 1), rings = [];
  var rg = new THREE.RingGeometry(0.96, 1.0, 64);
  for (i = 0; i < 6; i++) {
    var rm = new THREE.Mesh(rg, new THREE.MeshBasicMaterial({
      color: 0x7fe9ff, transparent: true, opacity: 0.5, side: THREE.DoubleSide, depthWrite: false }));
    ant.add(rm); rings.push(rm);
  }
  var dev = new THREE.Mesh(new THREE.SphereGeometry(0.22, 24, 24), new THREE.MeshBasicMaterial({ color: 0xffc247 }));
  ant.add(dev);
  var halo = new THREE.Mesh(new THREE.RingGeometry(0.34, 0.4, 40),
    new THREE.MeshBasicMaterial({ color: 0xffc247, transparent: true, opacity: 0.8, side: THREE.DoubleSide }));
  ant.add(halo);

  // sparkles
  var pn = 520, pp = new Float32Array(pn * 3);
  for (i = 0; i < pn; i++) { pp[i * 3] = (Math.random() - 0.5) * 30; pp[i * 3 + 1] = Math.random() * 14 - 5; pp[i * 3 + 2] = (Math.random() - 0.5) * 30; }
  var pgeo = new THREE.BufferGeometry(); pgeo.setAttribute('position', new THREE.BufferAttribute(pp, 3));
  var stars = new THREE.Points(pgeo, new THREE.PointsMaterial({ color: 0x7fd6ff, size: 0.07, transparent: true, opacity: 0.7 }));
  scene.add(stars);

  // camera orbit (drag to rotate)
  var az = 0.6, el = 0.2, R = 14.5, drag = false, lx = 0, ly = 0;
  canvas.addEventListener('pointerdown', function (e) { drag = true; lx = e.clientX; ly = e.clientY; });
  window.addEventListener('pointerup', function () { drag = false; });
  window.addEventListener('pointermove', function (e) {
    if (!drag) return;
    az -= (e.clientX - lx) * 0.006; el = Math.max(-0.15, Math.min(1.0, el + (e.clientY - ly) * 0.004));
    lx = e.clientX; ly = e.clientY;
  });

  var t0 = performance.now();
  function loop() {
    requestAnimationFrame(loop);
    var t = (performance.now() - t0) / 1000;
    if (!drag) az += 0.0025;
    camera.position.set(R * Math.cos(el) * Math.sin(az), 1 + R * Math.sin(el), R * Math.cos(el) * Math.cos(az));
    camera.lookAt(0, 0.2, 0);

    var th0 = 0.08 + 0.55 * (0.5 + 0.5 * Math.sin(0.7 * t)), ph0 = 0.9 * t;
    updateLobe(th0, ph0);
    dir.set(Math.sin(th0) * Math.cos(ph0), Math.sin(th0) * Math.sin(ph0), Math.cos(th0)).normalize();
    for (var k = 0; k < rings.length; k++) {
      var dist = ((t * 1.6 + k * 1.2) % 7.2) + 0.8, sc = 0.35 + dist * 0.42;
      rings[k].position.copy(dir).multiplyScalar(dist);
      rings[k].quaternion.setFromUnitVectors(zAxis, dir);
      rings[k].scale.set(sc, sc, sc);
      rings[k].material.opacity = Math.max(0, 0.55 * (1 - dist / 8));
    }
    dev.position.copy(dir).multiplyScalar(6.4);
    halo.position.copy(dev.position);
    halo.quaternion.setFromUnitVectors(zAxis, dir);
    var hs = 1 + 0.25 * Math.sin(4 * t); halo.scale.set(hs, hs, hs);
    ant.rotation.y = 0.3 * Math.sin(0.25 * t);
    stars.rotation.y = t * 0.02;
    renderer.render(scene, camera);
  }
  loop();
})();
