/* Hero: identity embeddings condensing on a hypersphere (illustration, not data). */
(function () {
  'use strict';
  var stage = document.getElementById('orb');
  if (!stage) return;

  function noWebGL() { document.documentElement.classList.add('no-webgl'); }
  if (typeof THREE === 'undefined') { noWebGL(); return; }

  var renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  } catch (e) { noWebGL(); return; }
  if (!renderer.getContext()) { noWebGL(); return; }

  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0xffffff, 0);
  stage.appendChild(renderer.domElement);

  var NAVY = 0x0b1d45, GOLD = 0xc9a227, GOLD_MARK = 0xa8820f;
  var scene = new THREE.Scene();
  scene.fog = new THREE.Fog(0xffffff, 3.6, 5.6);
  var camera = new THREE.PerspectiveCamera(32, 1, 0.1, 20);
  camera.position.set(0, 0, 4.4);

  scene.add(new THREE.AmbientLight(0xffffff, 0.62));
  var key = new THREE.DirectionalLight(0xffffff, 0.85);
  key.position.set(-2.5, 3, 4);
  scene.add(key);
  var warm = new THREE.PointLight(GOLD, 0.55, 8);
  warm.position.set(2.2, 1.4, 2.6);
  scene.add(warm);

  var root = new THREE.Group();
  root.rotation.set(0.32, -0.5, 0);
  scene.add(root);

  /* deterministic randomness so every visit sees the same sphere */
  var seed = 7;
  function rnd() {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    var t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  function gauss() {
    var u = Math.max(rnd(), 1e-9), v = rnd();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  function randUnit() {
    return new THREE.Vector3(gauss(), gauss(), gauss()).normalize();
  }

  /* veil sphere: hides the far side softly so the near side reads first */
  var veil = new THREE.Mesh(
    new THREE.SphereGeometry(0.985, 64, 48),
    new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.55, depthWrite: false })
  );
  veil.renderOrder = 2;
  root.add(veil);

  /* faint latitude and longitude guides */
  var guideMat = new THREE.LineBasicMaterial({ color: NAVY, transparent: true, opacity: 0.13 });
  function ring(points) {
    var g = new THREE.BufferGeometry().setFromPoints(points);
    root.add(new THREE.LineLoop(g, guideMat));
  }
  var i, j, k, a;
  for (i = -2; i <= 2; i++) {
    var lat = i * Math.PI / 7, pts = [];
    for (k = 0; k < 96; k++) {
      a = k / 96 * Math.PI * 2;
      pts.push(new THREE.Vector3(Math.cos(lat) * Math.cos(a), Math.sin(lat), Math.cos(lat) * Math.sin(a)));
    }
    ring(pts);
  }
  for (i = 0; i < 6; i++) {
    var lon = i * Math.PI / 6, pts2 = [];
    for (k = 0; k < 96; k++) {
      a = k / 96 * Math.PI * 2;
      pts2.push(new THREE.Vector3(Math.cos(a) * Math.cos(lon), Math.sin(a), Math.cos(a) * Math.sin(lon)));
    }
    ring(pts2);
  }

  /* identity centres: a Fibonacci lattice, with the target identity facing the viewer */
  var N_ID = 16, PER = 26;
  var centres = [];
  for (i = 0; i < N_ID; i++) {
    var y = 1 - (i + 0.5) / N_ID * 2, r = Math.sqrt(1 - y * y), th = i * 2.399963;
    centres.push(new THREE.Vector3(r * Math.cos(th), y, r * Math.sin(th)));
  }
  var facing = new THREE.Vector3(0.42, 0.12, 0.9).normalize()
    .applyEuler(new THREE.Euler(-root.rotation.x, -root.rotation.y, 0, 'YXZ'));
  var best = 0;
  for (i = 1; i < N_ID; i++) if (centres[i].dot(facing) > centres[best].dot(facing)) best = i;
  var tmp = centres[0]; centres[0] = centres[best]; centres[best] = tmp;
  var target = centres[0];

  /* embeddings: start scattered, end clustered */
  var count = N_ID * PER;
  var startPos = [], endPos = [];
  var dotGeo = new THREE.SphereGeometry(0.024, 14, 10);
  var dotMat = new THREE.MeshStandardMaterial({ roughness: 0.38, metalness: 0.15 });
  var dots = new THREE.InstancedMesh(dotGeo, dotMat, count);
  var shades = [0x0b1d45, 0x17357a, 0x26478f, 0x3a5ba3];
  var col = new THREE.Color();
  for (i = 0, k = 0; i < N_ID; i++) {
    for (j = 0; j < PER; j++, k++) {
      startPos.push(randUnit());
      var spread = i === 0 ? 0.075 : 0.1;
      endPos.push(centres[i].clone().add(new THREE.Vector3(gauss(), gauss(), gauss()).multiplyScalar(spread)).normalize());
      col.setHex(i === 0 ? GOLD_MARK : shades[(i + j) % shades.length]);
      dots.setColorAt(k, col);
    }
  }
  root.add(dots);

  /* the query: a gold point just outside the target cluster */
  var side = new THREE.Vector3(0, 1, 0).cross(target).normalize();
  var qDir = target.clone().applyAxisAngle(side, 0.62).normalize();
  var query = new THREE.Mesh(
    new THREE.SphereGeometry(0.052, 24, 18),
    new THREE.MeshStandardMaterial({ color: GOLD, roughness: 0.25, metalness: 0.45, emissive: 0x3a2a00 })
  );
  query.position.copy(qDir);
  root.add(query);
  var halo = new THREE.Mesh(
    new THREE.SphereGeometry(0.09, 24, 18),
    new THREE.MeshBasicMaterial({ color: GOLD, transparent: true, opacity: 0.18, depthWrite: false })
  );
  halo.position.copy(qDir);
  root.add(halo);

  /* great-circle arc from the query to its identity */
  function slerp(p, q, t) {
    var w = Math.acos(Math.min(1, Math.max(-1, p.dot(q))));
    if (w < 1e-6) return p.clone();
    var s = Math.sin(w);
    return p.clone().multiplyScalar(Math.sin((1 - t) * w) / s).add(q.clone().multiplyScalar(Math.sin(t * w) / s));
  }
  var arcPts = [];
  for (k = 0; k <= 40; k++) arcPts.push(slerp(qDir, target, k / 40).multiplyScalar(1.018 + 0.05 * Math.sin(Math.PI * k / 40)));
  var arcGeo = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(arcPts), 80, 0.0075, 8, false);
  var arcMat = new THREE.MeshStandardMaterial({ color: GOLD, roughness: 0.3, metalness: 0.4, emissive: 0x2a1e00 });
  var arc = new THREE.Mesh(arcGeo, arcMat);
  root.add(arc);
  var arcIndexCount = arcGeo.index.count;

  /* angular-margin cap around the target identity */
  var u = side.clone(), v = target.clone().cross(u).normalize(), capPts = [], CAP = 0.3;
  for (k = 0; k < 120; k++) {
    a = k / 120 * Math.PI * 2;
    capPts.push(target.clone().multiplyScalar(Math.cos(CAP))
      .add(u.clone().multiplyScalar(Math.cos(a) * Math.sin(CAP)))
      .add(v.clone().multiplyScalar(Math.sin(a) * Math.sin(CAP))).multiplyScalar(1.01));
  }
  var capMat = new THREE.MeshBasicMaterial({ color: GOLD_MARK, transparent: true, opacity: 0 });
  var cap = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(capPts, true), 160, 0.0045, 6, true), capMat);
  root.add(cap);

  /* timeline */
  var m4 = new THREE.Matrix4(), p = new THREE.Vector3();
  function ease(t) { return 1 - Math.pow(1 - Math.min(1, Math.max(0, t)), 3); }
  function setState(time) {
    var c = ease((time - 0.25) / 2.4);
    for (var n = 0; n < count; n++) {
      p.copy(slerp(startPos[n], endPos[n], c)).multiplyScalar(1.0);
      m4.makeTranslation(p.x, p.y, p.z);
      dots.setMatrixAt(n, m4);
    }
    dots.instanceMatrix.needsUpdate = true;
    var ca = ease((time - 2.1) / 0.9);
    capMat.opacity = 0.9 * ca;
    var qa = ease((time - 2.5) / 0.6);
    query.scale.setScalar(Math.max(0.001, qa));
    halo.scale.setScalar(Math.max(0.001, qa * (1 + 0.12 * Math.sin(time * 2.2))));
    var aa = ease((time - 2.9) / 1.1);
    arc.geometry.setDrawRange(0, Math.floor(arcIndexCount * aa / 3) * 3);
  }

  /* size */
  function resize() {
    var w = stage.clientWidth, h = stage.clientHeight || w;
    if (!w) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    draw();
  }
  function draw() { renderer.render(scene, camera); }

  /* drag to rotate, with inertia */
  var dragging = false, lx = 0, ly = 0, vx = 0, vy = 0;
  stage.addEventListener('pointerdown', function (e) {
    dragging = true; lx = e.clientX; ly = e.clientY; vx = vy = 0;
    stage.setPointerCapture(e.pointerId);
    wake();
  });
  stage.addEventListener('pointermove', function (e) {
    if (!dragging) return;
    var dx = e.clientX - lx, dy = e.clientY - ly;
    lx = e.clientX; ly = e.clientY;
    vy = dx * 0.006; vx = dy * 0.006;
    root.rotation.y += vy;
    root.rotation.x = Math.max(-1.1, Math.min(1.1, root.rotation.x + vx));
    if (reduce) draw();
  });
  function end() { dragging = false; }
  stage.addEventListener('pointerup', end);
  stage.addEventListener('pointercancel', end);

  /* loop, paused when off screen */
  var visible = true, running = false, t0 = null, last = 0, clock = 0;
  function frame(now) {
    if (!visible) { running = false; return; }
    if (t0 === null) { t0 = now; last = now; }
    var dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    clock += dt;
    if (!dragging) {
      root.rotation.y += vy + dt * 0.09;
      root.rotation.x = Math.max(-1.1, Math.min(1.1, root.rotation.x + vx));
      vx *= 0.93; vy *= 0.93;
    }
    setState(clock);
    draw();
    requestAnimationFrame(frame);
  }
  function wake() {
    if (reduce || running || !visible) return;
    running = true;
    last = performance.now();
    if (t0 !== null) t0 = last;
    requestAnimationFrame(frame);
  }

  if ('ResizeObserver' in window) new ResizeObserver(resize).observe(stage);
  else window.addEventListener('resize', resize);

  if (reduce) {
    setState(10);
    resize();
    return;
  }
  setState(0);
  resize();
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (entries) {
      visible = entries[0].isIntersecting;
      if (visible) wake();
    }).observe(stage);
  }
  wake();
})();
