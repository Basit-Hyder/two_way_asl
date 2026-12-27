/* =====================================================================
   avatar.js — 3D avatar rig for the ASL app
   ---------------------------------------------------------------------
   Plain ES2019, no modules, no build step. Depends only on the global
   THREE (three.js r128) loaded before this file.

   Public API (used by app.js / signplayer.js):
     window.Avatar = class Avatar {
       constructor(container)
       build()                       // build rig + append one <canvas>
       resize()  render()
       startIdle()  stopIdle()
       setHandPose(side, {target, palm, handshape, spread, thumb, cross, palmNormal, rot})
       setBaseHand(side, {handshape, location, palm})
       setHandsIdle()
       setBrows(level)
       setHeadLook({pitch, yaw})
       setEmotion(name)
     }
   Additive helpers (safe to ignore):
     setHandshapes(lib.handshapes)  // lets us resolve handshape NAMES
     getHandRest(side)              // rest pose used by SignPlayer
     palmNormal(palm, side)         // palm string -> world normal

   COORDINATES
     World units = meters. Avatar ~1.72 m tall, feet at y=0, faces +Z.
     The avatar's OWN right side is world -X (it faces the camera).
     Signer-space x>0 = signer's right-hand side, so when placing a
     location: worldX = (side === 'right') ? -x : +x.
   ===================================================================== */

(function () {
  'use strict';

  // ---------------------------------------------------------------
  // Small math helpers (NaN-safe)
  // ---------------------------------------------------------------
  var DEG = Math.PI / 180;

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function safeNum(v, fallback) {
    return (typeof v === 'number' && isFinite(v)) ? v : fallback;
  }

  function easeK(dt, rate) {
    // frame-rate independent smoothing factor
    return clamp(1 - Math.exp(-safeNum(dt, 0.016) * rate), 0, 1);
  }

  function lerp(a, b, t) { return a + (b - a) * t; }

  // ---------------------------------------------------------------
  // Palm string -> world-space normal.
  // "side"  = palm faces the avatar's own midline
  // "sideOut" = palm faces away from the midline
  // ---------------------------------------------------------------
  function palmNormal(palm, side) {
    switch (palm) {
      case 'in':      return { x: 0,  y: 0,  z: -1 };
      case 'up':      return { x: 0,  y: 1,  z: 0 };
      case 'down':    return { x: 0,  y: -1, z: 0 };
      case 'side':    return { x: side === 'right' ? 1 : -1, y: 0, z: 0 };
      case 'sideOut': return { x: side === 'right' ? -1 : 1, y: 0, z: 0 };
      case 'out':
      default:        return { x: 0, y: 0, z: 1 };
    }
  }

  // ---------------------------------------------------------------
  // Fingers-pref direction: which way the fingers should point,
  // given the palm normal (then orthogonalised against it).
  // ---------------------------------------------------------------
  function fingersDirFor(palmN, out) {
    out = out || new THREE.Vector3();
    var px = palmN.x, py = palmN.y, pz = palmN.z;
    // vertical palms -> fingers up; horizontal palms -> fingers forward
    var fx = 0, fy = 1, fz = 0;
    if (Math.abs(py) > 0.7) { fy = 0; fz = 1; }
    // orthogonalise pref against palm normal
    var d = fx * px + fy * py + fz * pz;
    fx -= px * d; fy -= py * d; fz -= pz * d;
    var len = Math.sqrt(fx * fx + fy * fy + fz * fz);
    if (len < 1e-4) { // degenerate: fall back to world up/forward
      fx = 0; fy = Math.abs(pz) > 0.7 ? 1 : 0; fz = Math.abs(pz) > 0.7 ? 0 : 1;
      d = fx * px + fy * py + fz * pz;
      fx -= px * d; fy -= py * d; fz -= pz * d;
      len = Math.sqrt(fx * fx + fy * fy + fz * fz) || 1;
    }
    out.set(fx / len, fy / len, fz / len);
    return out;
  }

  // ---------------------------------------------------------------
  // Built-in fallback handshapes (used if setLibrary was never called)
  // ---------------------------------------------------------------
  var BUILTIN_SHAPES = {
    flat:    { fingers: [0, 0, 0, 0], spread: false, thumb: 'across' },
    open5:   { fingers: [0, 0, 0, 0], spread: true,  thumb: 'out' },
    point:   { fingers: [0, 1, 1, 1], spread: false, thumb: 'across' },
    A:       { fingers: [1, 1, 1, 1], spread: false, thumb: 'side' },
    S:       { fingers: [1, 1, 1, 1], spread: false, thumb: 'across' },
    fist:    { fingers: [1, 1, 1, 1], spread: false, thumb: 'across' },
    B:       { fingers: [0, 0, 0, 0], spread: false, thumb: 'across' },
    C:       { fingers: [0.5, 0.5, 0.5, 0.5], spread: false, thumb: 'curve' },
    O:       { fingers: [0.6, 0.6, 0.6, 0.6], spread: false, thumb: 'touchTip' },
    V:       { fingers: [0, 0, 1, 1], spread: true,  thumb: 'across' },
    claw:    { fingers: [0.45, 0.45, 0.45, 0.45], spread: true, thumb: 'out' },
    bentB:   { fingers: [0.4, 0.4, 0.4, 0.4], spread: false, thumb: 'across' },
    thumbsUp:{ fingers: [1, 1, 1, 1], spread: false, thumb: 'up' }
  };

  // Rest pose for one hand (world space), shared with SignPlayer.
  var REST = {
    right: { x: -0.15, y: 1.03, z: 0.24 },
    left:  { x: 0.15,  y: 1.03, z: 0.24 }
  };
  var REST_SHAPE = { fingers: [0.15, 0.15, 0.15, 0.15], spread: false, thumb: 'across' };

  // ---------------------------------------------------------------
  // Location table (SIGNER space). worldX per side, see header.
  // ---------------------------------------------------------------
  var LOCATIONS = {
    neutral:  { x: 0.16, y: 1.16, z: 0.32 },
    forehead: { x: 0.08, y: 1.62, z: 0.16 },
    temple:   { x: 0.16, y: 1.60, z: 0.08 },
    chin:     { x: 0.05, y: 1.44, z: 0.18 },
    mouth:    { x: 0.05, y: 1.49, z: 0.19 },
    cheek:    { x: 0.11, y: 1.52, z: 0.14 },
    chest:    { x: 0.10, y: 1.28, z: 0.22 },
    shoulder: { x: 0.20, y: 1.42, z: 0.12 },
    ear:      { x: 0.19, y: 1.55, z: 0.04 },
    nose:     { x: 0.03, y: 1.53, z: 0.22 },
    eye:      { x: 0.07, y: 1.58, z: 0.20 },
    waist:    { x: 0.15, y: 1.02, z: 0.24 },
    side:     { x: 0.34, y: 1.26, z: 0.16 },
    baseHand: { x: 0.02, y: 1.12, z: 0.30 }
  };

  function locationToWorld(locName, side) {
    var l = LOCATIONS[locName] || LOCATIONS.neutral;
    var sx = (side === 'right') ? -1 : 1;      // mirror for the left hand
    return { x: l.x * sx, y: l.y, z: l.z };
  }

  // ---------------------------------------------------------------
  // Mesh factory helpers
  // ---------------------------------------------------------------
  function mat(color, rough) {
    return new THREE.MeshStandardMaterial({
      color: color,
      roughness: rough === undefined ? 0.85 : rough,
      metalness: 0.02
    });
  }

  // Capsule = cylinder + two end spheres, grouped (three r128 has no
  // CapsuleGeometry). Hangs from y=0 down to y=-len.
  function capsule(radius, len, material, seg) {
    seg = seg || 10;
    var g = new THREE.Group();
    var cyl = new THREE.Mesh(
      new THREE.CylinderGeometry(radius, radius, len, seg), material);
    cyl.position.y = -len / 2;
    var top = new THREE.Mesh(new THREE.SphereGeometry(radius, seg, 6), material);
    top.position.y = 0;
    var bot = new THREE.Mesh(new THREE.SphereGeometry(radius, seg, 6), material);
    bot.position.y = -len;
    g.add(cyl); g.add(top); g.add(bot);
    return g;
  }

  function box(w, h, d, material) {
    return new THREE.Mesh(new THREE.BoxGeometry(w, h, d), material);
  }

  /* =================================================================
     Avatar class
     ================================================================= */
  window.Avatar = class Avatar {
    constructor(container) {
      this.container = container || document.body;
      this.built = false;
      this._rafAdded = false;
      this._lastT = 0;
      this._time = 0;
      this._idle = false;
      this._idleW = 0;          // 0..1 breathing weight
      this.handshapes = null;   // set via setHandshapes()

      // face targets (lerped every frame)
      this.face = {
        brow: 0, browT: 0,
        smile: 0, smileT: 0,
        headPitch: 0, headPitchT: 0,
        headYaw: 0, headYawT: 0,
        eyeOpen: 0, eyeOpenT: 0
      };
      this._emotion = 'neutral';
      this._headLook = { pitch: 0, yaw: 0 };

      // per-side hand state (filled in build())
      this.hands = { right: null, left: null };
      this.rig = {};
    }

    /* =============================================================
       BUILD — scene, lights, body, arms, hands, face
       ============================================================= */
    build() {
      if (this.built) return;
      this.built = true;

      var C = this.container;

      // ---- renderer (the one and only canvas we append) ----
      this.renderer = new THREE.WebGLRenderer({ antialias: true });
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.renderer.shadowMap.enabled = true;
      this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
      if (THREE.sRGBEncoding) this.renderer.outputEncoding = THREE.sRGBEncoding;
      this.renderer.domElement.style.display = 'block';
      C.appendChild(this.renderer.domElement);

      // ---- scene / camera ----
      this.scene = new THREE.Scene();
      this.scene.background = new THREE.Color(0xf2f4f8);

      this.camera = new THREE.PerspectiveCamera(38, 1, 0.1, 60);
      this.camera.position.set(0, 1.35, 2.6);
      this.camera.lookAt(0, 1.25, 0);

      // ---- lights: one directional + ambient ----
      var sun = new THREE.DirectionalLight(0xffffff, 0.9);
      sun.position.set(2.2, 4.2, 3.0);
      sun.castShadow = true;
      sun.shadow.mapSize.set(1024, 1024);
      sun.shadow.camera.left = -2; sun.shadow.camera.right = 2;
      sun.shadow.camera.top = 2.5; sun.shadow.camera.bottom = -0.5;
      sun.shadow.camera.near = 0.5; sun.shadow.camera.far = 12;
      sun.shadow.bias = -0.0004;
      this.scene.add(sun);
      this.scene.add(new THREE.AmbientLight(0xffffff, 0.55));

      // ---- ground ----
      var ground = new THREE.Mesh(
        new THREE.CircleGeometry(3.2, 40),
        new THREE.MeshStandardMaterial({ color: 0xdfe3ea, roughness: 1 })
      );
      ground.rotation.x = -Math.PI / 2;
      ground.receiveShadow = true;
      this.scene.add(ground);

      // ---- materials ----
      var M = {
        skin:  mat(0xe0ac69, 0.9),
        shirt: mat(0x3b6ea5, 0.85),
        pants: mat(0x39404d, 0.9),
        hair:  mat(0x2c2320, 0.95),
        shoe:  mat(0x24262b, 0.9),
        white: mat(0xf7f7f7, 0.7),
        dark:  mat(0x2a2a2e, 0.8),
        mouth: mat(0x9c5148, 0.8)
      };
      this.M = M;

      this._buildBody(M);
      this._buildArms(M);
      this._buildFace(M);

      // soft shadows on every body mesh
      var self = this;
      this.root.traverse(function (o) {
        if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; }
      });

      this.resize();
      if (!this._rafAdded) {
        this._rafAdded = true;
        window.addEventListener('resize', function () { self.resize(); });
      }

      // start in the relaxed idle pose
      this.setHandsIdle();
      this.startIdle();
    }

    /* -------------------------------------------------------------
       BODY: pelvis -> spine -> chest -> neck -> head, plus legs
       ------------------------------------------------------------- */
    _buildBody(M) {
      var root = new THREE.Group();
      this.root = root;
      this.scene.add(root);

      // pelvis (hips)
      var pelvis = new THREE.Group();
      pelvis.position.y = 0.95;
      root.add(pelvis);
      var hips = box(0.30, 0.17, 0.20, M.pants);
      hips.position.y = -0.02;
      pelvis.add(hips);

      // spine pivot (breathing moves the chest a little)
      var spine = new THREE.Group();
      spine.position.y = 0.07;
      pelvis.add(spine);

      // chest group — shoulders hang off this one
      var chest = new THREE.Group();
      chest.position.y = 0.10;                 // world y = 1.12
      spine.add(chest);
      this.rig.chest = chest;
      this.rig.chestBaseY = chest.position.y;

      // torso mesh (breathes via scale) — spans waist (~1.08) to shoulders (~1.38)
      var torso = capsule(0.155, 0.30, M.shirt, 14);
      torso.position.y = 0.26;
      torso.scale.set(1.0, 1.0, 0.68);
      chest.add(torso);
      this.rig.torso = torso;

      // neck + head
      var neck = new THREE.Group();
      neck.position.y = 0.30;                  // world y = 1.42
      chest.add(neck);
      this.rig.neck = neck;
      var neckMesh = capsule(0.045, 0.07, M.skin, 10);
      neckMesh.position.y = 0.07;
      neck.add(neckMesh);

      var head = new THREE.Group();
      head.position.y = 0.16;                  // world y = 1.58
      neck.add(head);
      this.rig.head = head;
      this._headBase = { x: 0, y: 0, z: 0 };

      var skull = new THREE.Mesh(new THREE.SphereGeometry(0.115, 24, 18), M.skin);
      skull.scale.set(1, 1.08, 0.98);
      skull.position.y = 0.02;
      head.add(skull);

      // hair cap
      var hair = new THREE.Mesh(
        new THREE.SphereGeometry(0.121, 20, 14, 0, Math.PI * 2, 0, 1.55), M.hair);
      hair.scale.set(1, 1.05, 1);
      hair.position.set(0, 0.02, -0.008);
      head.add(hair);

      // ears
      [-1, 1].forEach(function (sx) {
        var ear = new THREE.Mesh(new THREE.SphereGeometry(0.026, 10, 8), M.skin);
        ear.scale.set(0.5, 1, 0.8);
        ear.position.set(sx * 0.112, 0.0, 0.0);
        head.add(ear);
      });

      // legs (slightly apart)
      [-1, 1].forEach(function (sx) {
        var leg = new THREE.Group();
        leg.position.set(sx * 0.10, -0.03, 0);
        pelvis.add(leg);
        var thigh = capsule(0.075, 0.36, M.pants, 10);
        thigh.position.y = -0.04;
        leg.add(thigh);
        var shin = capsule(0.058, 0.36, M.pants, 10);
        shin.position.y = -0.44;
        leg.add(shin);
        var foot = box(0.095, 0.07, 0.21, M.shoe);
        foot.position.set(0, -0.845, 0.05);
        leg.add(foot);
      });
    }

    /* -------------------------------------------------------------
       ARMS: shoulder -> upper arm (L1) -> elbow -> forearm (L2) -> hand
       Bone segments hang down local -Y so rotations stay intuitive.
       ------------------------------------------------------------- */
    _buildArms(M) {
      var L1 = 0.30, L2 = 0.27;
      this.L1 = L1; this.L2 = L2;

      var chest = this.rig.chest;
      var self = this;

      ['right', 'left'].forEach(function (side) {
        var sgn = (side === 'right') ? 1 : -1;   // mesh mirroring
        // shoulders at world (±0.18, 1.40, 0); right shoulder = -0.18
        // (chest sits at world y 1.12, so local y = 0.28)
        var shoulder = new THREE.Group();
        shoulder.position.set(side === 'right' ? -0.18 : 0.18, 0.28, 0);
        chest.add(shoulder);

        var deltoid = new THREE.Mesh(new THREE.SphereGeometry(0.072, 12, 10), M.shirt);
        shoulder.add(deltoid);

        var upper = capsule(0.052, L1, M.shirt, 10);
        shoulder.add(upper);

        var elbow = new THREE.Group();
        elbow.position.y = -L1;
        shoulder.add(elbow);
        var fore = capsule(0.045, L2, M.skin, 10);
        elbow.add(fore);

        var hand = new THREE.Group();            // wrist joint
        hand.position.y = -L2;
        elbow.add(hand);
        self._buildHand(hand, side, sgn, M);

        self.hands[side] = {
          shoulder: shoulder,
          elbow: elbow,
          hand: hand,
          sgn: sgn,
          rest: {
            target: new THREE.Vector3(REST[side].x, REST[side].y, REST[side].z),
            palmN: new THREE.Vector3(),
            fingers: REST_SHAPE.fingers.slice(),
            spread: 0, thumb: 'across', cross: false,
            rot: { pitch: 0, yaw: 0, twist: 0 }
          },
          tgt: null,
          cur: null
        };
        var h = self.hands[side];
        h.rest.palmN.copy(palmNormal('side', side));
        h.tgt = self._clonePose(h.rest);
        h.cur = self._clonePose(h.rest);
      });
    }

    /* -------------------------------------------------------------
       HAND: palm + 4 fingers (3 joints each) + thumb (2 joints)
       Local frame: fingers extend along -Y, palm faces +Z,
       thumb sits at local +X on the right hand (mirrored on left).
       ------------------------------------------------------------- */
    _buildHand(handGroup, side, sgn, M) {
      var palm = box(0.082, 0.09, 0.026, M.skin);
      palm.position.y = -0.045;
      handGroup.add(palm);

      // finger roots: index closest to the thumb
      var xs = [0.026, 0.009, -0.009, -0.026];
      var lens = [0.034, 0.037, 0.033, 0.027];   // proximal lengths
      var widths = [0.015, 0.016, 0.0145, 0.0125];
      var fingers = [];

      for (var i = 0; i < 4; i++) {
        var mcp = new THREE.Group();
        mcp.position.set(xs[i] * sgn, -0.088, 0);
        handGroup.add(mcp);

        var w = widths[i];
        var prox = capsule(w, lens[i], M.skin, 8);
        mcp.add(prox);

        var pip = new THREE.Group();
        pip.position.y = -lens[i];
        mcp.add(pip);
        var mid = capsule(w * 0.94, lens[i] * 0.82, M.skin, 8);
        pip.add(mid);

        var dip = new THREE.Group();
        dip.position.y = -lens[i] * 0.82;
        pip.add(dip);
        var tip = capsule(w * 0.86, lens[i] * 0.66, M.skin, 8);
        dip.add(tip);

        fingers.push({ mcp: mcp, pip: pip, dip: dip });
      }

      // thumb: root at the palm's radial edge, resting 45 deg out-down
      var thumbRoot = new THREE.Group();
      thumbRoot.position.set(sgn * 0.030, -0.018, 0.007);
      handGroup.add(thumbRoot);
      var thumbBase = capsule(0.017, 0.034, M.skin, 8);
      thumbRoot.add(thumbBase);
      var thumbMid = new THREE.Group();
      thumbMid.position.y = -0.034;
      thumbRoot.add(thumbMid);
      var thumbTip = capsule(0.015, 0.030, M.skin, 8);
      thumbMid.add(thumbTip);

      handGroup.userData.fingers = fingers;
      handGroup.userData.thumb = { root: thumbRoot, mid: thumbMid };
      handGroup.userData.sgn = sgn;
    }

    /* -------------------------------------------------------------
       FACE: eyes, brows, nose, mouth (corner pieces for the smile)
       ------------------------------------------------------------- */
    _buildFace(M) {
      var head = this.rig.head;

      this.rig.eyes = [];
      this.rig.brows = [];
      [-1, 1].forEach(function (sx) {
        var eye = new THREE.Mesh(new THREE.SphereGeometry(0.021, 12, 10), M.white);
        eye.position.set(sx * 0.041, 0.022, 0.094);
        head.add(eye);
        var pupil = new THREE.Mesh(new THREE.SphereGeometry(0.009, 10, 8), M.dark);
        pupil.position.set(0, 0, 0.015);
        eye.add(pupil);
        this.rig.eyes.push(eye);

        var brow = box(0.048, 0.010, 0.012, M.hair);
        brow.position.set(sx * 0.043, 0.058, 0.096);
        brow.userData.baseY = 0.058;
        brow.userData.side = sx;    // +1 = avatar's left (world +X)
        head.add(brow);
        this.rig.brows.push(brow);
      }, this);

      var nose = new THREE.Mesh(new THREE.SphereGeometry(0.016, 10, 8), M.skin);
      nose.position.set(0, -0.012, 0.106);
      head.add(nose);

      // mouth: centre bar + two corners we can lift for a smile
      var mouthG = new THREE.Group();
      mouthG.position.set(0, -0.052, 0.094);
      head.add(mouthG);
      var mouthBar = box(0.042, 0.010, 0.012, M.mouth);
      mouthG.add(mouthBar);
      this.rig.mouthCorners = [];
      [-1, 1].forEach(function (sx) {
        var c = box(0.015, 0.009, 0.011, M.mouth);
        c.position.set(sx * 0.027, 0, -0.002);
        c.userData.side = sx;
        mouthG.add(c);
        this.rig.mouthCorners.push(c);
      }, this);
      this.rig.mouth = mouthG;
    }

    /* =============================================================
       PUBLIC: sizing / rendering / idle
       ============================================================= */
    resize() {
      if (!this.built) return;
      var w = this.container.clientWidth || window.innerWidth || 800;
      var h = this.container.clientHeight || window.innerHeight || 600;
      w = Math.max(w, 200); h = Math.max(h, 200);
      this.renderer.setSize(w, h, true);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    }

    render() {
      if (!this.built) return;
      var now = performance.now();
      var dt = this._lastT ? (now - this._lastT) / 1000 : 0.016;
      this._lastT = now;
      dt = clamp(dt, 0.001, 0.1);
      this._time += dt;

      this._updateFace(dt);
      this._updateIdle(dt);
      this._updateHands(dt);

      this.renderer.render(this.scene, this.camera);
    }

    startIdle() {
      this._idle = true;
      this.setHandsIdle();
    }

    stopIdle() { this._idle = false; }

    /* =============================================================
       PUBLIC: hand posing
       ============================================================= */

    // Resolve a handshape name-or-spec into a validated spec object.
    setHandshapes(map) { this.handshapes = map || null; }

    _resolveShape(input) {
      var src = null;
      if (typeof input === 'string') {
        src = (this.handshapes && this.handshapes[input]) ||
              BUILTIN_SHAPES[input] ||
              BUILTIN_SHAPES.flat;
      } else if (input && typeof input === 'object' && input.fingers) {
        src = input;
      } else {
        src = BUILTIN_SHAPES.flat;
      }
      var f = src.fingers || [0, 0, 0, 0];
      var out = [];
      for (var i = 0; i < 4; i++) out.push(clamp(safeNum(f[i], 0), 0, 1));
      return {
        fingers: out,
        spread: !!src.spread,
        thumb: typeof src.thumb === 'string' ? src.thumb : 'across',
        cross: !!src.cross
      };
    }

    // ---- main per-frame hand pose (called by SignPlayer) ----
    // opts: {target:{x,y,z} WORLD, palm, handshape, spread, thumb, cross,
    //        palmNormal:{x,y,z} optional blended normal,
    //        rot:{pitch,yaw,twist} optional wrist extras (radians)}
    setHandPose(side, opts) {
      if (side !== 'right' && side !== 'left') side = 'right';
      if (!this.hands[side]) return;
      opts = opts || {};
      var h = this.hands[side];
      var t = h.tgt;

      // target: validate, else keep previous, else rest
      var tg = opts.target;
      if (tg && isFinite(tg.x) && isFinite(tg.y) && isFinite(tg.z)) {
        t.target.set(
          clamp(tg.x, -1.2, 1.2),
          clamp(tg.y, 0.1, 2.2),
          clamp(tg.z, -0.8, 1.4)
        );
      } // else: keep the previous target (defensive fallback)

      // palm normal (blended vector wins over the string)
      var pn = opts.palmNormal;
      if (pn && isFinite(pn.x) && isFinite(pn.y) && isFinite(pn.z)) {
        var n = Math.sqrt(pn.x * pn.x + pn.y * pn.y + pn.z * pn.z);
        if (n > 1e-5) t.palmN.set(pn.x / n, pn.y / n, pn.z / n);
      } else if (typeof opts.palm === 'string') {
        var p = palmNormal(opts.palm, side);
        t.palmN.set(p.x, p.y, p.z);
      }

      // handshape
      var spec = this._resolveShape(opts.handshape);
      for (var i = 0; i < 4; i++) t.fingers[i] = spec.fingers[i];
      // spread may be a bool (contract) or a 0..1 number (smooth blend)
      t.spread = (typeof opts.spread === 'number')
        ? clamp(opts.spread, 0, 1)
        : (opts.spread === true ? 1 : (opts.spread === false ? 0 : (spec.spread ? 1 : 0)));
      t.thumb = (typeof opts.thumb === 'string') ? opts.thumb : spec.thumb;
      t.cross = (typeof opts.cross === 'boolean') ? opts.cross : spec.cross;

      // optional wrist rotation extras
      var r = opts.rot;
      if (r) {
        t.rot.pitch = clamp(safeNum(r.pitch, t.rot.pitch), -1.6, 1.6);
        t.rot.yaw = clamp(safeNum(r.yaw, t.rot.yaw), -6.3, 6.3);
        t.rot.twist = clamp(safeNum(r.twist, t.rot.twist), -6.3, 6.3);
      } else {
        t.rot.pitch = 0; t.rot.yaw = 0; t.rot.twist = 0;
      }
    }

    // ---- non-dominant "base" hand (location is SIGNER space) ----
    setBaseHand(side, opts) {
      if (side !== 'right' && side !== 'left') return;
      opts = opts || {};
      var loc = (typeof opts.location === 'string') ? opts.location : 'waist';
      var world = locationToWorld(loc, side);
      this.setHandPose(side, {
        target: world,
        palm: opts.palm || 'up',
        handshape: opts.handshape || 'flat'
      });
    }

    // both arms back to a natural rest pose
    setHandsIdle() {
      if (!this.built) return;
      ['right', 'left'].forEach(function (side) {
        var h = this.hands[side];
        if (!h) return;
        var t = h.tgt;
        t.target.copy(h.rest.target);
        t.palmN.copy(h.rest.palmN);
        for (var i = 0; i < 4; i++) t.fingers[i] = h.rest.fingers[i];
        t.spread = 0; t.thumb = 'across'; t.cross = false;
        t.rot.pitch = 0; t.rot.yaw = 0; t.rot.twist = 0;
      }, this);
    }

    // rest pose (SignPlayer seeds its "previous pose" from this)
    getHandRest(side) {
      if (side !== 'right' && side !== 'left') side = 'right';
      var r = (this.built && this.hands[side]) ? this.hands[side].rest : null;
      if (!r) {
        return {
          target: { x: REST[side].x, y: REST[side].y, z: REST[side].z },
          palm: 'side',
          handshape: { fingers: REST_SHAPE.fingers.slice(), spread: false, thumb: 'across' }
        };
      }
      var palmStr = 'side';
      return {
        target: { x: r.target.x, y: r.target.y, z: r.target.z },
        palm: palmStr,
        handshape: { fingers: r.fingers.slice(), spread: false, thumb: 'across' }
      };
    }

    /* =============================================================
       PUBLIC: face
       ============================================================= */
    setBrows(level) {
      this.face.browT = clamp(safeNum(level, 0), -1, 1);
      // raised brows open the eyes a little
      this.face.eyeOpenT = this.face.browT > 0 ? this.face.browT * 0.6 : 0;
    }

    setHeadLook(look) {
      look = look || {};
      this._headLook.pitch = clamp(safeNum(look.pitch, 0), -0.35, 0.35);
      this._headLook.yaw = clamp(safeNum(look.yaw, 0), -0.6, 0.6);
    }

    setEmotion(name) {
      this._emotion = name || 'neutral';
      switch (this._emotion) {
        case 'question_wh':
          this.setBrows(-1);
          this.face.smileT = -0.3;
          this.face.headPitchT = 0.10;      // head tips slightly forward
          break;
        case 'question_yesno':
          this.setBrows(1);
          this.face.smileT = 0;
          this.face.headPitchT = -0.03;
          break;
        case 'happy':
          this.setBrows(0.35);
          this.face.smileT = 1;
          this.face.headPitchT = 0;
          break;
        default:
          this.setBrows(0);
          this.face.smileT = 0;
          this.face.headPitchT = 0;
      }
    }

    /* =============================================================
       INTERNAL: per-frame updates
       ============================================================= */
    _updateFace(dt) {
      var f = this.face;
      var k = easeK(dt, 10);
      f.brow = lerp(f.brow, f.browT, k);
      f.smile = lerp(f.smile, f.smileT, k);
      f.eyeOpen = lerp(f.eyeOpen, f.eyeOpenT, k);
      f.headPitch = lerp(f.headPitch, f.headPitchT + this._headLook.pitch, k);
      f.headYaw = lerp(f.headYaw, this._headLook.yaw, k);

      if (!this.rig.brows) return;

      for (var i = 0; i < this.rig.brows.length; i++) {
        var b = this.rig.brows[i];
        var sx = b.userData.side;                 // +1 = world +X side
        b.position.y = b.userData.baseY + f.brow * 0.018;
        // sx = -1 is the avatar's right brow (world -X); negated so that
        // +1 (raised) lifts the INNER ends and -1 (furrow) drops them
        b.rotation.z = -sx * f.brow * 0.14;
      }
      for (var e = 0; e < this.rig.eyes.length; e++) {
        var s = 1 + f.eyeOpen * 0.18;
        this.rig.eyes[e].scale.set(1, s, 1);
      }
      for (var c = 0; c < this.rig.mouthCorners.length; c++) {
        var m = this.rig.mouthCorners[c];
        m.rotation.z = m.userData.side * f.smile * 0.55;
        m.position.y = f.smile * 0.005;
      }

      // head orientation (look + emotion pitch + idle sway)
      var idleYaw = this._idleW * 0.03 * Math.sin(this._time * 0.55);
      var idlePitch = this._idleW * 0.015 * Math.sin(this._time * 0.9);
      var idleRoll = this._idleW * 0.02 * Math.sin(this._time * 0.7);
      this.rig.neck.rotation.set(
        clamp(f.headPitch + idlePitch, -0.5, 0.5),
        clamp(f.headYaw + idleYaw, -0.9, 0.9),
        idleRoll
      );
    }

    _updateIdle(dt) {
      var want = this._idle ? 1 : 0;
      this._idleW = lerp(this._idleW, want, easeK(dt, 6));
      var w = this._idleW;
      var breath = Math.sin(this._time * 1.5);

      // breathing: torso scales, chest lifts a touch
      if (this.rig.torso) {
        this.rig.torso.scale.y = 1 + 0.02 * breath * w;
      }
      if (this.rig.chest) {
        this.rig.chest.position.y = this.rig.chestBaseY + 0.005 * breath * w;
      }
      // gentle body sway
      if (this.root) {
        this.root.rotation.y = 0.02 * w * Math.sin(this._time * 0.45);
        this.root.position.x = 0.008 * w * Math.sin(this._time * 0.4);
      }
    }

    _clonePose(p) {
      return {
        target: p.target.clone(),
        palmN: p.palmN.clone(),
        fingers: p.fingers.slice(),
        spread: p.spread,
        thumb: p.thumb,
        cross: p.cross,
        rot: { pitch: p.rot.pitch, yaw: p.rot.yaw, twist: p.rot.twist }
      };
    }

    // Smooth every hand toward its target, then solve IK + fingers.
    _updateHands(dt) {
      var k = easeK(dt, 14);
      var kF = easeK(dt, 18);
      ['right', 'left'].forEach(function (side) {
        var h = this.hands[side];
        if (!h) return;
        var t = h.tgt, c = h.cur;

        c.target.lerp(t.target, k);
        c.palmN.lerp(t.palmN, k);
        if (c.palmN.lengthSq() < 1e-6) c.palmN.set(0, 0, 1);
        c.palmN.normalize();

        for (var i = 0; i < 4; i++) {
          c.fingers[i] = clamp(lerp(c.fingers[i], t.fingers[i], kF), 0, 1);
        }
        c.spread = lerp(c.spread, t.spread, kF);
        c.thumb = t.thumb;   // strings/bools switch directly
        c.cross = t.cross;
        c.rot.pitch = lerp(c.rot.pitch, t.rot.pitch, kF);
        c.rot.yaw = lerp(c.rot.yaw, t.rot.yaw, kF);
        c.rot.twist = lerp(c.rot.twist, t.rot.twist, kF);

        this._solveArm(side, c);
        this._applyHandOrientation(side, c, k);
        this._applyFingers(side, c, kF);
      }, this);
    }

    /* -------------------------------------------------------------
       TWO-BONE IK: shoulder -> elbow -> wrist reaches `pose.target`.
       Elbow points down-and-back; reach clamped so it never extends.
       ------------------------------------------------------------- */
    _solveArm(side, pose) {
      var h = this.hands[side];
      var L1 = this.L1, L2 = this.L2;

      var sh = h.shoulder;
      var shW = new THREE.Vector3();
      sh.getWorldPosition(shW);

      var dir = new THREE.Vector3().copy(pose.target).sub(shW);
      var d = dir.length();
      if (!isFinite(d) || d < 1e-5) { dir.set(0, -1, 0); d = 1e-5; }
      var dMin = Math.abs(L1 - L2) + 0.01;
      var dMax = L1 + L2 - 0.01;
      d = clamp(d, dMin, dMax);
      dir.normalize();

      // pole: elbow prefers to sit down and slightly behind the line
      var pole = new THREE.Vector3(0, -1, -0.55).normalize();
      var axis = new THREE.Vector3().crossVectors(dir, pole);
      if (axis.lengthSq() < 1e-8) axis.set(1, 0, 0);
      axis.normalize();

      var cosA = clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1);
      var a = Math.acos(cosA);
      var elbowDir = dir.clone().applyAxisAngle(axis, a);

      // orient a bone so local -Y follows `boneDir` and local X = bend axis
      var qWorld = this._basisQuat(elbowDir, axis);
      var qParent = new THREE.Quaternion();
      sh.parent.getWorldQuaternion(qParent);
      sh.quaternion.copy(qParent.conjugate().multiply(qWorld));

      // forearm: from elbow toward the (clamped) wrist target
      var elbowW = new THREE.Vector3().copy(shW).addScaledVector(elbowDir, L1);
      var foreDir = new THREE.Vector3().copy(pose.target).sub(elbowW);
      if (foreDir.lengthSq() < 1e-8) foreDir.copy(elbowDir);
      foreDir.normalize();

      var el = h.elbow;
      var qW2 = this._basisQuat(foreDir, axis);
      var qP2 = new THREE.Quaternion();
      el.parent.getWorldQuaternion(qP2);
      el.quaternion.copy(qP2.conjugate().multiply(qW2));
    }

    // world quaternion whose local -Y = boneDir and local X = bendAxis
    _basisQuat(boneDir, bendAxis) {
      var y = boneDir.clone().negate();               // local +Y
      var x = bendAxis.clone();
      var d = x.dot(y);
      x.addScaledVector(y, -d);                        // orthogonalise
      if (x.lengthSq() < 1e-8) x.set(1, 0, 0).addScaledVector(y, -y.x);
      x.normalize();
      var z = new THREE.Vector3().crossVectors(x, y);  // X x Y = Z
      var m = new THREE.Matrix4().makeBasis(x, y, z);
      return new THREE.Quaternion().setFromRotationMatrix(m);
    }

    /* -------------------------------------------------------------
       Wrist orientation: fingers along -Y, palm facing pose.palmN,
       plus optional nod/roll/twist extras (in hand-local space).
       ------------------------------------------------------------- */
    _applyHandOrientation(side, pose, k) {
      var h = this.hands[side];
      var fingers = fingersDirFor(pose.palmN, new THREE.Vector3());

      var y = fingers.clone().negate();               // local +Y
      var z = pose.palmN.clone();                     // local +Z = palm
      var x = new THREE.Vector3().crossVectors(y, z); // X x Y = Z -> X = Y x Z
      if (x.lengthSq() < 1e-8) x.set(1, 0, 0);
      x.normalize();
      // re-orthogonalise z against x,y
      z.crossVectors(x, y).normalize();

      var m = new THREE.Matrix4().makeBasis(x, y, z);
      var qWorld = new THREE.Quaternion().setFromRotationMatrix(m);

      var extra = new THREE.Quaternion().setFromEuler(new THREE.Euler(
        pose.rot.pitch, pose.rot.yaw, pose.rot.twist, 'XYZ'));
      qWorld.multiply(extra);

      var qParent = new THREE.Quaternion();
      h.hand.parent.getWorldQuaternion(qParent);
      var qLocal = qParent.conjugate().multiply(qWorld);
      h.hand.quaternion.slerp(qLocal, k);
      if (!isFinite(h.hand.quaternion.x)) h.hand.quaternion.identity();
    }

    /* -------------------------------------------------------------
       Finger joints: MCP/PIP/DIP per finger, spread, cross, thumb.
       Angles lerp toward their targets — never snap.
       ------------------------------------------------------------- */
    _applyFingers(side, pose, k) {
      var h = this.hands[side];
      var ud = h.hand.userData;
      var fingers = ud.fingers, thumb = ud.thumb, sgn = ud.sgn;
      if (!fingers) return;

      var spreadSigns = [1, 0.35, -0.35, -1];        // index .. pinky
      for (var i = 0; i < 4; i++) {
        var curl = clamp(pose.fingers[i], 0, 1);
        var f = fingers[i];

        // curl angles from the spec: MCP 85, PIP 105, DIP 55 degrees
        var tMcp = -curl * 85 * DEG;
        var tPip = -curl * 105 * DEG;
        var tDip = -curl * 55 * DEG;

        // spread (splay) in the palm plane
        var tZ = spreadSigns[i] * 8 * DEG * pose.spread * sgn;

        // cross flag (R): index and middle rotate across each other
        if (pose.cross && i === 0) { tZ = -sgn * 0.30; }
        if (pose.cross && i === 1) { tZ = sgn * 0.26; }

        f.mcp.rotation.x = lerp(f.mcp.rotation.x, tMcp, k);
        f.mcp.rotation.z = lerp(f.mcp.rotation.z, tZ, k);
        var crossY = (pose.cross && i === 0) ? sgn * 0.45 : 0;
        f.mcp.rotation.y = lerp(f.mcp.rotation.y, crossY, k);
        f.pip.rotation.x = lerp(f.pip.rotation.x, tPip, k);
        f.dip.rotation.x = lerp(f.dip.rotation.x, tDip, k);

        if (!isFinite(f.mcp.rotation.x)) f.mcp.rotation.set(0, 0, 0);
      }

      // ---- thumb modes ----
      var s = sgn;
      var rx = 0, ry = 0, rz = s * 45 * DEG, bend = 8 * DEG;
      var pz = 0, px = 0;
      switch (pose.thumb) {
        case 'out':    rz = s * 100 * DEG; bend = 6 * DEG; break;
        case 'side':   rz = s * 80 * DEG;  bend = 8 * DEG; break;
        case 'up':     rz = s * 115 * DEG; bend = 4 * DEG; break;
        case 'across': ry = -s * 40 * DEG; rz = s * 30 * DEG; bend = 35 * DEG; break;
        case 'curve':  rz = s * 75 * DEG;  bend = 45 * DEG; break;
        case 'touchTip':
        case 'touchIndex':
          ry = -s * 60 * DEG; rz = s * 35 * DEG; bend = 95 * DEG; pz = 0.011; break;
        case 'between':       // thumb between middle + ring (K, P)
          ry = -s * 85 * DEG; rz = s * 25 * DEG; bend = 65 * DEG; pz = 0.012; break;
        case 'betweenIndex':  // thumb between index + middle (T)
          ry = -s * 60 * DEG; rz = s * 40 * DEG; bend = 80 * DEG; pz = 0.012; break;
        case 'tuck':          // thumb flat under the fingers (M, N)
          ry = -s * 88 * DEG; rz = s * 10 * DEG; bend = 35 * DEG;
          pz = 0.007; px = -s * 0.003; break;
        default: break;       // unknown -> relaxed across-palm
      }

      var tr = thumb.root.rotation;
      tr.x = lerp(tr.x, rx, k);
      tr.y = lerp(tr.y, ry, k);
      tr.z = lerp(tr.z, rz, k);
      thumb.mid.rotation.x = lerp(thumb.mid.rotation.x, -bend, k);
      thumb.root.position.z = lerp(thumb.root.position.z, 0.007 + pz, k);
      thumb.root.position.x = lerp(thumb.root.position.x, s * 0.030 + px, k);
      if (!isFinite(tr.x)) thumb.root.rotation.set(0, 0, s * 45 * DEG);
    }
  };

  // expose the location table + palm helper for SignPlayer/app use
  window.Avatar.LOCATIONS = LOCATIONS;
  window.Avatar.locationToWorld = locationToWorld;
  window.Avatar.palmNormal = palmNormal;
  window.Avatar.fingersDirFor = fingersDirFor;
})();
