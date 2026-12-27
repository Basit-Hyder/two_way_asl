/* =====================================================================
   signplayer.js — timeline player that drives window.Avatar
   ---------------------------------------------------------------------
   Plain ES2019, no modules, no build step. Depends on THREE only
   indirectly (through Avatar). Loads after avatar.js.

   Public API (used by app.js):
     window.SignPlayer = class SignPlayer {
       constructor(avatar)
       setLibrary(lib)                 // parsed asl_signs.json object
       setSteps(steps, {question})     // question: null | "wh" | "yes_no"
       play() pause() resume() replay() stop()
       setSpeed(mult)                  // 0.5 | 1 | 1.5 | 2
       get state()                     // {playing, paused, index, total,
                                       //  progress, currentGloss}
       onUpdate(cb) onFinish(cb) onUnsupported(cb)
       start()                         // starts the rAF loop (non-blocking)
     }

   ANIMATION MODEL
     step total time = (animation.duration || 1.2) / speed
       first 35%  : easeInOutCubic from the previous step's final pose
                    to this step's base target
       last  65%  : the movement pattern plays around the base target
   ===================================================================== */

(function () {
  'use strict';

  // ---------------------------------------------------------------
  // Math helpers
  // ---------------------------------------------------------------
  var DEG = Math.PI / 180;

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function safeNum(v, f) {
    return (typeof v === 'number' && isFinite(v)) ? v : f;
  }

  function lerp(a, b, t) { return a + (b - a) * t; }

  function easeInOutCubic(t) {
    t = clamp(t, 0, 1);
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  function easeOutCubic(t) {
    t = clamp(t, 0, 1);
    return 1 - Math.pow(1 - t, 3);
  }

  // ---------------------------------------------------------------
  // Location table (SIGNER space) + palm helpers — local copies so
  // the player never hard-depends on Avatar statics.
  // worldX = (side === 'right') ? -x : +x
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
    var sx = (side === 'right') ? -1 : 1;
    return { x: l.x * sx, y: l.y, z: l.z };
  }

  function palmNormal(palm, side) {
    switch (palm) {
      case 'in':      return { x: 0, y: 0, z: -1 };
      case 'up':      return { x: 0, y: 1, z: 0 };
      case 'down':    return { x: 0, y: -1, z: 0 };
      case 'side':    return { x: side === 'right' ? 1 : -1, y: 0, z: 0 };
      case 'sideOut': return { x: side === 'right' ? -1 : 1, y: 0, z: 0 };
      case 'out':
      default:        return { x: 0, y: 0, z: 1 };
    }
  }

  // preferred finger direction for a palm normal (up or forward),
  // orthogonalised against the normal
  function fingersDirFor(palmN) {
    var px = palmN.x, py = palmN.y, pz = palmN.z;
    var fx = 0, fy = 1, fz = 0;
    if (Math.abs(py) > 0.7) { fy = 0; fz = 1; }
    var d = fx * px + fy * py + fz * pz;
    fx -= px * d; fy -= py * d; fz -= pz * d;
    var len = Math.sqrt(fx * fx + fy * fy + fz * fz);
    if (len < 1e-4) { fx = 0; fy = 0; fz = 1; d = fz * pz;
      fx -= px * d; fy -= py * d; fz -= pz * d;
      len = Math.sqrt(fx * fx + fy * fy + fz * fz) || 1; }
    return { x: fx / len, y: fy / len, z: fz / len };
  }

  var REST_RIGHT = { x: -0.15, y: 1.03, z: 0.24 };
  var REST_LEFT = { x: 0.15, y: 1.03, z: 0.24 };

  /* =================================================================
     MOVEMENT OFFSETS
     Returns WORLD-space offsets + rotation extras for one movement.
       name      — movement name from meta.movements
       p         — 0..1 progress inside the 65% movement window
       side      — 'right' | 'left'
       ctx       — {palmN, fingers, mirrorX}
     out fields: x,y,z (m), pitch,yaw,twist (rad), curlAdd, fingerDelta
     ================================================================= */
  function moveOffset(name, p, side, ctx, out) {
    out.x = 0; out.y = 0; out.z = 0;
    out.pitch = 0; out.yaw = 0; out.twist = 0;
    out.curlAdd = 0;
    out.fingerDelta = null;

    var e = easeInOutCubic(p);          // smooth excursion progress
    var m = ctx.mirrorX;                // table-x -> world-x per side
    var pn = ctx.palmN, u = ctx.fingers;
    var i;

    switch (name) {
      // ---------------- TRAVEL: one smooth excursion ----------------
      case 'forward':  out.z = lerp(-0.10, 0.10, e); break;
      case 'backward': out.z = lerp(0.10, -0.10, e); break;
      case 'up':       out.y = lerp(-0.09, 0.09, e); break;
      case 'down':     out.y = lerp(0.09, -0.09, e); break;
      case 'side':     out.x = m * lerp(-0.10, 0.10, e); break;
      case 'pull':     out.z = lerp(0.12, -0.12, e); break;   // in toward body
      case 'push':     out.z = lerp(-0.12, 0.12, e); break;   // out away
      case 'sweep':
        out.x = m * lerp(-0.16, 0.16, e);
        out.z = Math.sin(p * Math.PI) * 0.05;
        break;
      case 'arcUp':
        out.y = lerp(-0.10, 0.10, e);
        out.z = Math.sin(p * Math.PI) * 0.05;
        break;
      case 'arcDown':
        out.y = lerp(0.10, -0.10, e);
        out.z = Math.sin(p * Math.PI) * 0.05;
        break;
      case 'apart':    out.x = m * lerp(-0.12, 0.12, e); break;  // start together
      case 'together': out.x = m * lerp(0.12, -0.12, e); break;  // start apart
      case 'draw':
        out.x = m * lerp(-0.04, 0.04, e);
        out.y = lerp(-0.04, 0.04, e);
        break;
      case 'scoop':
        out.y = lerp(-0.07, 0.05, e);
        out.z = lerp(0.06, -0.05, e) - Math.sin(p * Math.PI) * 0.02;
        break;

      // ------------- OSCILLATION / PATTERN (repeat) ----------------
      case 'tap': {
        var bump = Math.abs(Math.sin(p * Math.PI * 2));   // two taps
        out.x = pn.x * 0.03 * bump;
        out.y = pn.y * 0.03 * bump;
        out.z = pn.z * 0.03 * bump;
        break;
      }
      case 'strike': {
        var hit = 1 - easeOutCubic(Math.min(1, p * 3.2)); // fast hit, then hold
        out.x = pn.x * 0.05 * hit;
        out.y = pn.y * 0.05 * hit;
        out.z = pn.z * 0.05 * hit;
        break;
      }
      case 'nod':
        out.pitch = Math.sin(p * Math.PI * 4) * 12 * DEG;  // 2 cycles
        break;
      case 'shake':
        out.x = m * Math.sin(p * Math.PI * 6) * 0.05;      // 3 cycles
        break;
      case 'wiggle':
        out.y = -0.03 * p;                                 // drifts down
        out.fingerDelta = [
          Math.sin(p * Math.PI * 6) * 0.30,
          Math.sin(p * Math.PI * 6 + 1.0) * 0.30,
          Math.sin(p * Math.PI * 6 + 2.0) * 0.30,
          Math.sin(p * Math.PI * 6 + 3.0) * 0.30
        ];
        break;
      case 'circle':
      case 'circleWide': {
        var r = (name === 'circle') ? 0.06 : 0.11;
        var sign = (side === 'right') ? 1 : -1;            // mirror direction
        var ang = sign * p * Math.PI * 2;
        // circle in the hand's own plane (fingers x palmNormal)
        var vx = pn.y * u.z - pn.z * u.y;
        var vy = pn.z * u.x - pn.x * u.z;
        var vz = pn.x * u.y - pn.y * u.x;
        var ca = Math.cos(ang), sa = Math.sin(ang);
        out.x = (u.x * ca + vx * sa) * r;
        out.y = (u.y * ca + vy * sa) * r;
        out.z = (u.z * ca + vz * sa) * r;
        break;
      }
      case 'twist':
        out.twist = Math.sin(p * Math.PI * 4) * 45 * DEG;  // palm +-45, 2 cycles
        break;
      case 'zigzag': {
        var A = 0.05;                                      // X then Y (a Z)
        if (p < 0.5) {
          out.x = m * lerp(-A, A, p * 2);
          out.y = -A;
        } else {
          out.x = m * A;
          out.y = lerp(-A, A, (p - 0.5) * 2);
        }
        break;
      }
      case 'flip':
        out.yaw = p * Math.PI;                             // palm turns over
        break;
      case 'alternate': {
        var ph = (side === 'right') ? 0 : Math.PI;         // 180 deg apart
        out.z = Math.sin(p * Math.PI * 2 + ph) * 0.06;
        break;
      }
      case 'rock':
        out.yaw = Math.sin(p * Math.PI * 4) * 15 * DEG;    // +-15 deg roll
        break;
      case 'roll':
        out.yaw = p * Math.PI * 3;                         // 1.5 turns
        out.y = Math.sin(p * Math.PI * 3) * 0.03;
        out.z = (1 - Math.cos(p * Math.PI * 3)) * 0.015;
        break;
      case 'squeeze':
        // fingers close + open twice, hand drifts 0.02 toward the body
        out.curlAdd = 0.175 * (1 - Math.cos(p * Math.PI * 4));
        out.z = -0.02 * p;
        break;

      case 'hold':
      default:
        break;                                             // no offset
    }

    // NaN guard — never feed garbage to the avatar
    if (!isFinite(out.x)) out.x = 0;
    if (!isFinite(out.y)) out.y = 0;
    if (!isFinite(out.z)) out.z = 0;
    if (!isFinite(out.pitch)) out.pitch = 0;
    if (!isFinite(out.yaw)) out.yaw = 0;
    if (!isFinite(out.twist)) out.twist = 0;
    if (!isFinite(out.curlAdd)) out.curlAdd = 0;
    for (i = 0; out.fingerDelta && i < 4; i++) {
      if (!isFinite(out.fingerDelta[i])) out.fingerDelta[i] = 0;
    }
    return out;
  }

  /* =================================================================
     SignPlayer class
     ================================================================= */
  window.SignPlayer = class SignPlayer {
    constructor(avatar) {
      this.avatar = avatar || null;
      this.lib = null;
      this.steps = [];
      this.question = null;

      this.index = 0;
      this._stepTime = 0;
      this.speed = 1;
      this.playing = false;
      this.paused = false;
      this.finished = false;

      this._raf = null;
      this._started = false;
      this._unsupT = 0;
      this._unsupReported = false;

      this._cbUpdate = null;
      this._cbFinish = null;
      this._cbUnsupported = null;

      // last known pose per side (start of the next ease)
      this._prev = { right: null, left: null };
      // last base-hand request per side (kept when a step has no base)
      this._baseKeep = {
        right: { handshape: 'flat', location: 'waist', palm: 'up' },
        left:  { handshape: 'flat', location: 'waist', palm: 'up' }
      };

      this._offset = { x: 0, y: 0, z: 0, pitch: 0, yaw: 0, twist: 0,
                       curlAdd: 0, fingerDelta: null };
      this._offset0 = { x: 0, y: 0, z: 0, pitch: 0, yaw: 0, twist: 0,
                        curlAdd: 0, fingerDelta: null };

      // Kick the shared rAF loop immediately so the avatar renders its
      // idle pose before the first Play. start() is idempotent.
      this.start();
    }

    /* =============================================================
       CONFIGURATION
       ============================================================= */
    setLibrary(lib) {
      this.lib = lib || null;
      // let the avatar resolve handshape NAMES too (additive, optional)
      if (this.avatar && typeof this.avatar.setHandshapes === 'function' &&
          lib && lib.handshapes) {
        this.avatar.setHandshapes(lib.handshapes);
      }
    }

    // contract: setSteps(steps, {question} = {})  — manual default here
    setSteps(steps, opts) {
      opts = opts || {};
      this.steps = Array.isArray(steps) ? steps.slice() : [];
      this.question = opts.question || null;
      this.index = 0;
      this._stepTime = 0;
      this._unsupT = 0;
      this._unsupReported = false;
      this.playing = false;
      this.paused = false;
      this.finished = false;
      this._seedPrev();
      this._applyQuestion();
    }

    onUpdate(cb) { this._cbUpdate = typeof cb === 'function' ? cb : null; }
    onFinish(cb) { this._cbFinish = typeof cb === 'function' ? cb : null; }
    onUnsupported(cb) { this._cbUnsupported = typeof cb === 'function' ? cb : null; }

    setSpeed(mult) {
      var v = Number(mult);
      if (!isFinite(v) || v <= 0) v = 1;
      this.speed = clamp(v, 0.25, 4);
    }

    /* =============================================================
       TRANSPORT
       ============================================================= */
    start() {
      if (this._started) return;         // non-blocking, idempotent
      this._started = true;
      var self = this;
      var last = performance.now();

      function frame(ts) {
        self._raf = requestAnimationFrame(frame);
        var dt = (ts - last) / 1000;
        last = ts;
        if (!isFinite(dt) || dt < 0) dt = 0.016;
        dt = Math.min(dt, 0.1);          // clamp huge tab-switch gaps

        if (self.playing && !self.paused) self._advance(dt);

        if (self.avatar && typeof self.avatar.render === 'function') {
          self.avatar.render();
        }
        if (self._cbUpdate && self.playing && !self.paused) {
          self._cbUpdate(self.state);
        }
      }
      this._raf = requestAnimationFrame(frame);
    }

    play() {
      this.start();                       // ensure the rAF loop is running
      if (!this.steps.length) {
        this.finished = true;
        if (this._cbUpdate) this._cbUpdate(this.state);
        if (this._cbFinish) this._cbFinish();
        return;
      }
      if (this.finished || this.index >= this.steps.length) {
        this.index = 0;
        this._stepTime = 0;
        this._unsupT = 0;
        this._unsupReported = false;
        this._seedPrev();
      }
      this.finished = false;
      this.paused = false;
      this.playing = true;
      if (this.avatar) {
        if (typeof this.avatar.stopIdle === 'function') this.avatar.stopIdle();
        this._applyQuestion();
      }
    }

    pause() {
      if (this.playing) { this.paused = true; this.playing = false; }
    }

    resume() {
      this.start();                       // ensure the rAF loop is running
      if (this.paused) {
        this.paused = false;
        this.playing = true;
        if (this.avatar && typeof this.avatar.stopIdle === 'function') {
          this.avatar.stopIdle();
        }
      }
    }

    replay() {
      this.start();                       // ensure the rAF loop is running
      if (!this.steps.length) return;
      this.index = 0;
      this._stepTime = 0;
      this._unsupT = 0;
      this._unsupReported = false;
      this.finished = false;
      this.paused = false;
      this.playing = true;
      this._seedPrev();
      if (this.avatar) {
        if (typeof this.avatar.stopIdle === 'function') this.avatar.stopIdle();
        this._applyQuestion();
      }
    }

    stop() {
      this.playing = false;
      this.paused = false;
      this.finished = false;
      this.index = 0;
      this._stepTime = 0;
      this._unsupT = 0;
      this._unsupReported = false;
      this._seedPrev();
      if (this.avatar) {
        if (typeof this.avatar.setHandsIdle === 'function') {
          this.avatar.setHandsIdle();
        }
        if (typeof this.avatar.startIdle === 'function') this.avatar.startIdle();
        if (typeof this.avatar.setEmotion === 'function') {
          this.avatar.setEmotion('neutral');
        }
        if (typeof this.avatar.setBrows === 'function') this.avatar.setBrows(0);
      }
      if (this._cbUpdate) this._cbUpdate(this.state);
    }

    /* =============================================================
       STATE
       ============================================================= */
    get state() {
      var total = this.steps.length;
      var frac = 0;
      if (total && this.index < total) {
        frac = this.finished ? 1 : clamp(this._stepTime / this._durOf(this.steps[this.index]), 0, 1);
      } else if (total) {
        frac = 1;
      }
      var idx = total ? clamp(this.index, 0, total - 1) : 0;
      var gloss = total ? (this.steps[idx] && this.steps[idx].gloss) || null : null;
      return {
        playing: !!this.playing,
        paused: !!this.paused,
        finished: !!this.finished,
        index: idx,
        total: total,
        progress: total ? clamp((idx + frac) / total, 0, 1) : 0,
        currentGloss: gloss
      };
    }

    /* =============================================================
       INTERNAL: timeline
       ============================================================= */
    _durOf(step) {
      var anim = (step && step.animation) || {};
      var d = safeNum(anim.duration, 0);
      return (d > 0.1) ? d : 1.2;        // default 1.2 s
    }

    // resolve a handshape name-or-spec into a validated spec
    _shapeOf(input) {
      var src = null;
      if (typeof input === 'string') {
        src = (this.lib && this.lib.handshapes && this.lib.handshapes[input]) ||
              { fingers: [0, 0, 0, 0], spread: false, thumb: 'across' };
      } else if (input && typeof input === 'object' && input.fingers) {
        src = input;
      } else {
        src = { fingers: [0, 0, 0, 0], spread: false, thumb: 'across' };
      }
      var f = src.fingers || [];
      var out = [];
      for (var i = 0; i < 4; i++) out.push(clamp(safeNum(f[i], 0), 0, 1));
      return {
        fingers: out,
        spread: !!src.spread,
        thumb: typeof src.thumb === 'string' ? src.thumb : 'across',
        cross: !!src.cross
      };
    }

    // seed the "previous final pose" used by the first 35% ease
    _seedPrev() {
      ['right', 'left'].forEach(function (side) {
        var target = side === 'right' ? REST_RIGHT : REST_LEFT;
        var rest = null;
        if (this.avatar && typeof this.avatar.getHandRest === 'function') {
          rest = this.avatar.getHandRest(side);
        }
        if (rest && rest.target) target = rest.target;
        this._prev[side] = {
          target: { x: safeNum(target.x, 0), y: safeNum(target.y, 1.03), z: safeNum(target.z, 0.24) },
          palm: 'side',
          palmN: palmNormal('side', side),
          fingers: (rest && rest.handshape && rest.handshape.fingers)
            ? rest.handshape.fingers.slice() : [0.15, 0.15, 0.15, 0.15],
          spread: 0,
          thumb: 'across',
          cross: false,
          rot: { pitch: 0, yaw: 0, twist: 0 }
        };
      }, this);
    }

    _applyQuestion() {
      if (!this.avatar || typeof this.avatar.setEmotion !== 'function') return;
      if (this.question === 'wh') this.avatar.setEmotion('question_wh');
      else if (this.question === 'yes_no') this.avatar.setEmotion('question_yesno');
      else this.avatar.setEmotion('neutral');
    }

    // which sides carry the main animation of this step
    _sidesOf(anim) {
      if (anim.hand === 'both') return ['right', 'left'];
      if (anim.hand === 'left') return ['left'];
      return ['right'];
    }

    // advance the clock by dt (seconds, already raw — speed applied here)
    _advance(dt) {
      var guard = 0;
      while (guard++ < 25) {
        if (this.index >= this.steps.length) { this._finish(); return; }
        var step = this.steps[this.index];

        // ---- unsupported steps: report once, skip after ~0.5 s ----
        if (!step || step.type === 'unsupported') {
          if (step && !this._unsupReported) {
            this._unsupReported = true;
            if (this._cbUnsupported) {
              this._cbUnsupported(step.gloss || '', step.reason || 'not supported');
            }
          }
          this._unsupT += dt;
          if (this._unsupT >= 0.5) {
            this._unsupT = 0;
            this._unsupReported = false;
            this.index++;
            continue;
          }
          return;
        }

        // ---- supported sign step ----
        var dur = this._durOf(step);
        var remain = dur - this._stepTime;
        var adv = dt * this.speed;        // speed scales step durations
        if (adv < remain) {
          this._stepTime += adv;
          this._applyStep(step, this._stepTime);
          return;
        }
        // step complete: apply its final pose, then move on
        this._stepTime = dur;
        this._applyStep(step, dur);
        dt = (adv - remain) / this.speed; // leftover, back in raw seconds
        this._stepTime = 0;
        this.index++;
        this._unsupT = 0;
        this._unsupReported = false;
      }
    }

    _finish() {
      var wasPlaying = this.playing;
      this.playing = false;
      this.paused = false;
      this.finished = true;
      if (this.steps.length) {
        this.index = this.steps.length - 1;
        this._stepTime = this._durOf(this.steps[this.index]);
      }
      if (this.avatar) {
        if (typeof this.avatar.setHandsIdle === 'function') {
          this.avatar.setHandsIdle();
        }
        if (typeof this.avatar.startIdle === 'function') this.avatar.startIdle();
        if (typeof this.avatar.setEmotion === 'function') {
          this.avatar.setEmotion('neutral');
        }
        if (typeof this.avatar.setBrows === 'function') this.avatar.setBrows(0);
      }
      if (this._cbUpdate) this._cbUpdate(this.state);
      if (this._cbFinish && wasPlaying) this._cbFinish();
    }

    /* =============================================================
       INTERNAL: pose of one step at local time t
       ============================================================= */
    _applyStep(step, t) {
      if (!this.avatar || typeof this.avatar.setHandPose !== 'function') return;
      var anim = step.animation || {};
      var sides = this._sidesOf(anim);
      var dur = this._durOf(step);
      var easeEnd = dur * 0.35;
      var spec = this._shapeOf(anim.handshape);
      var basePalm = (typeof anim.palm === 'string') ? anim.palm : 'out';
      var baseLoc = (typeof anim.location === 'string') ? anim.location : 'neutral';
      var movement = (typeof anim.movement === 'string') ? anim.movement : 'hold';

      var i, side;

      // ---- main hand(s) ----
      for (i = 0; i < sides.length; i++) {
        side = sides[i];
        var pose = this._poseAt(side, t, dur, easeEnd, baseLoc, basePalm,
                                spec, movement);
        if (t >= easeEnd) this._prev[side] = pose;   // remember for next ease
        this.avatar.setHandPose(side, {
          target: pose.target,
          palm: pose.palm,
          palmNormal: pose.palmN,
          handshape: {
            fingers: pose.fingers, spread: pose.spread,
            thumb: pose.thumb, cross: pose.cross
          },
          spread: pose.spread,
          thumb: pose.thumb,
          cross: pose.cross,
          rot: pose.rot
        });
      }

      // ---- non-dominant base hand ----
      if (sides.length === 1) {
        var baseSide = (sides[0] === 'right') ? 'left' : 'right';
        if (anim.base) {
          this._baseKeep[baseSide] = {
            handshape: anim.base.handshape || 'flat',
            location: anim.base.location || 'neutral',
            palm: anim.base.palm || 'up'
          };
        }
        var b = this._baseKeep[baseSide];
        if (typeof this.avatar.setBaseHand === 'function') {
          this.avatar.setBaseHand(baseSide, {
            handshape: b.handshape,
            location: b.location,
            palm: b.palm
          });
        }
        // keep the prev-pose fresh so this side eases nicely when it
        // becomes the dominant hand in a later step
        var bspec = this._shapeOf(b.handshape);
        this._prev[baseSide] = {
          target: locationToWorld(b.location, baseSide),
          palm: b.palm,
          palmN: palmNormal(b.palm, baseSide),
          fingers: bspec.fingers.slice(),
          spread: bspec.spread ? 1 : 0,
          thumb: bspec.thumb,
          cross: bspec.cross,
          rot: { pitch: 0, yaw: 0, twist: 0 }
        };
      }
    }

    // keep a pose target outside the head sphere so face-location signs
    // (e.g. forehead + "forward" travel) never push the hand through the
    // skull. Continuous projection — it cannot introduce a jump.
    _keepOutOfHead(t) {
      var CX = 0, CY = 1.60, CZ = 0.02, R = 0.135;
      var dx = t.x - CX, dy = t.y - CY, dz = t.z - CZ;
      var d2 = dx * dx + dy * dy + dz * dz;
      if (d2 >= R * R || d2 < 1e-9) return t;
      var rem = R * R - dx * dx - dy * dy;
      if (rem < 1e-4) rem = 1e-4;
      var nz = Math.sqrt(rem);
      t.z = CZ + (dz >= 0 ? nz : -nz);
      if (!isFinite(t.z)) t.z = CZ;
      return t;
    }

    // full pose record for `side` at time t inside the step
    _poseAt(side, t, dur, easeEnd, baseLoc, basePalm, spec, movement) {
      var baseTarget = locationToWorld(baseLoc, side);
      var basePalmN = palmNormal(basePalm, side);
      var prev = this._prev[side];

      var pose = {
        target: { x: baseTarget.x, y: baseTarget.y, z: baseTarget.z },
        palm: basePalm,
        palmN: { x: basePalmN.x, y: basePalmN.y, z: basePalmN.z },
        fingers: spec.fingers.slice(),
        spread: spec.spread ? 1 : 0,
        thumb: spec.thumb,
        cross: spec.cross,
        rot: { pitch: 0, yaw: 0, twist: 0 }
      };

      var ctx = {
        palmN: pose.palmN,
        fingers: fingersDirFor(pose.palmN),
        mirrorX: (side === 'right') ? -1 : 1
      };

      // ---------- FIRST 35%: ease from the previous final pose ----------
      if (t < easeEnd && prev) {
        // where the movement STARTS (base + offset at p=0). Easing toward
        // that (instead of the bare base) keeps the 35%->65% boundary
        // continuous for travel/circle/strike patterns.
        var sOff = moveOffset(movement, 0, side, ctx, this._offset0);
        var ex = baseTarget.x + sOff.x;
        var ey = baseTarget.y + sOff.y;
        var ez = baseTarget.z + sOff.z;

        var u = easeInOutCubic(t / Math.max(easeEnd, 1e-4));
        pose.target.x = lerp(prev.target.x, ex, u);
        pose.target.y = lerp(prev.target.y, ey, u);
        pose.target.z = lerp(prev.target.z, ez, u);
        for (var i = 0; i < 4; i++) {
          var fi = spec.fingers[i];
          if (sOff.fingerDelta) fi += sOff.fingerDelta[i];
          fi += sOff.curlAdd;
          pose.fingers[i] = lerp(prev.fingers[i], clamp(fi, 0, 1), u);
        }
        pose.spread = lerp(prev.spread, spec.spread ? 1 : 0, u);
        pose.rot.pitch = lerp(prev.rot.pitch, sOff.pitch, u);
        pose.rot.yaw = lerp(prev.rot.yaw, sOff.yaw, u);
        pose.rot.twist = lerp(prev.rot.twist, sOff.twist, u);
        // blend the palm normals (short arc, normalise after lerp)
        var nx = lerp(prev.palmN.x, basePalmN.x, u);
        var ny = lerp(prev.palmN.y, basePalmN.y, u);
        var nz = lerp(prev.palmN.z, basePalmN.z, u);
        var nl = Math.sqrt(nx * nx + ny * ny + nz * nz);
        if (nl > 1e-5) {
          pose.palmN.x = nx / nl; pose.palmN.y = ny / nl; pose.palmN.z = nz / nl;
        }
        // strings/bools switch at the halfway point
        if (u < 0.5) {
          pose.thumb = prev.thumb;
          pose.cross = prev.cross;
        }
        this._keepOutOfHead(pose.target);
        return pose;
      }

      // ---------- LAST 65%: movement pattern around the base ----------
      var p = clamp((t - easeEnd) / Math.max(dur - easeEnd, 1e-4), 0, 1);
      var off = moveOffset(movement, p, side, ctx, this._offset);

      pose.target.x += off.x;
      pose.target.y += off.y;
      pose.target.z += off.z;
      pose.rot.pitch = off.pitch;
      pose.rot.yaw = off.yaw;
      pose.rot.twist = off.twist;

      for (var f = 0; f < 4; f++) {
        var v = pose.fingers[f];
        if (off.fingerDelta) v += off.fingerDelta[f];
        v += off.curlAdd;
        pose.fingers[f] = clamp(v, 0, 1);
      }

      // NaN safety before handing anything to the avatar
      if (!isFinite(pose.target.x)) pose.target.x = baseTarget.x;
      if (!isFinite(pose.target.y)) pose.target.y = baseTarget.y;
      if (!isFinite(pose.target.z)) pose.target.z = baseTarget.z;
      this._keepOutOfHead(pose.target);
      return pose;
    }
  };
})();
