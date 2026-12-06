/* Swing analysis from pose landmarks.
   frames: [{t, p: [[x,y,vis] x33 in video pixels] | null}]
   opts: {hand:'R'|'L', view:'auto'|'face'|'dtl', phases?:{addr,top,imp,fin}} */
(function (root) {
  const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const deg = r => r * 180 / Math.PI;
  function ang3(a, b, c) {
    const v1 = [a[0] - b[0], a[1] - b[1]], v2 = [c[0] - b[0], c[1] - b[1]];
    const d = Math.hypot(...v1) * Math.hypot(...v2) || 1;
    return deg(Math.acos(Math.max(-1, Math.min(1, (v1[0] * v2[0] + v1[1] * v2[1]) / d))));
  }

  // Fill frames with no detection by linear interpolation between neighbours.
  function fill(frames) {
    const P = frames.map(f => f.p), n = P.length;
    const ok = P.map(p => !!p);
    if (!ok.some(Boolean)) return null;
    for (let i = 0; i < n; i++) {
      if (ok[i]) continue;
      let a = i - 1; while (a >= 0 && !ok[a]) a--;
      let b = i + 1; while (b < n && !ok[b]) b++;
      if (a < 0) P[i] = P[b]; else if (b >= n) P[i] = P[a];
      else { const w = (i - a) / (b - a); P[i] = P[a].map((q, k) => [q[0] + (P[b][k][0] - q[0]) * w, q[1] + (P[b][k][1] - q[1]) * w, Math.min(q[2], P[b][k][2]) * .5]); }
    }
    return P;
  }

  function series(P) {
    const hands = P.map(p => mid(p[15], p[16]));
    const sm = hands.map((h, i) => { const a = hands[Math.max(0, i - 1)], b = hands[Math.min(hands.length - 1, i + 1)]; return [(a[0] + h[0] + b[0]) / 3, (a[1] + h[1] + b[1]) / 3]; });
    return { hands: sm, head: P.map(p => [p[0][0], p[0][1]]), hip: P.map(p => mid(p[23], p[24])), sh: P.map(p => mid(p[11], p[12])) };
  }

  function phasesPos(S, ts) {
    const H = S.hands, n = H.length; if (n < 6) return null;
    let base = H[0][1]; for (let i = 0; i < Math.min(n, 4); i++) base = Math.max(base, H[i][1]);
    let ymin = Infinity; H.forEach(h => ymin = Math.min(ymin, h[1])); const range = base - ymin; if (range <= 0) return null;
    // top: first high point (risen > 40% of range) followed by a real drop
    let top = -1;
    for (let i = 1; i < n - 1; i++) {
      if (base - H[i][1] < .4 * range) continue;
      if (H[i][1] <= H[i - 1][1] && H[i][1] <= H[i + 1][1]) {
        let drop = 0; for (let j = i + 1; j < n; j++) drop = Math.max(drop, H[j][1] - H[i][1]);
        if (drop > .3 * (base - H[i][1])) { top = i; break; }
      }
    }
    if (top < 1) return null;
    // impact: lowest point after the top, before the hands rise again into the follow-through
    let imp = top + 1, lo = H[top + 1] ? H[top + 1][1] : -1;
    for (let j = top + 1; j < n; j++) { if (H[j][1] >= lo) { lo = H[j][1]; imp = j; } else if (lo - H[j][1] > .2 * range) break; }
    if (imp <= top || lo - H[top][1] < .3 * (base - H[top][1])) return null;
    const near = base - .15 * (base - H[top][1]); let addr = 0;
    for (let i = top - 1; i >= 0; i--) if (H[i][1] >= near) { addr = i; break; }
    const sp = H.map((h, i) => i ? Math.hypot(h[0] - H[i - 1][0], h[1] - H[i - 1][1]) / Math.max(1e-3, ts[i] - ts[i - 1]) : 0), thr = .12 * Math.max(...sp);
    let fin = imp + 1; while (fin < n - 1 && !(sp[fin] < thr && sp[fin + 1] < thr)) fin++; fin = Math.min(n - 1, fin);
    return { addr, top, imp, fin, ok: addr < top && top < imp && imp <= fin };
  }

  function phases(S, ts) {
    const pp = phasesPos(S, ts); if (pp && pp.ok) return pp;
    const H = S.hands, n = H.length;
    if (n < 8) return null;
    const sp = H.map((h, i) => i ? dist(h, H[i - 1]) / Math.max(1e-3, ts[i] - ts[i - 1]) : 0);
    const max = Math.max(...sp), thr = .12 * max;
    let m = sp.indexOf(max);
    // Impact: lowest hands near the fastest moment.
    let imp = m;
    for (let i = Math.max(1, m - 4); i <= Math.min(n - 1, m + 6); i++) if (H[i][1] > H[imp][1]) imp = i;
    // Top: highest hands before impact.
    let top = 0;
    for (let i = 0; i < imp; i++) if (H[i][1] < H[top][1]) top = i;
    // Address: walk back from the top until the hands are still.
    // Address: last moment before the top when the hands were still near their low starting point.
    let base = -1e9; for (let i = 0; i < top; i++) base = Math.max(base, H[i][1]);
    const near = base - .15 * (base - H[top][1]);
    let addr = 0; for (let i = top - 1; i >= 0; i--) if (H[i][1] >= near) { addr = i; break; }
    // step back over any frames still at rest so address sits at the start of the takeaway
    while (addr > 0 && sp[addr] < thr && H[addr][1] >= near && top - addr < 3) addr--;
    // Refine impact: first frame the hands get back to address height.
    const back = H[addr][1] - .06 * (H[addr][1] - H[top][1]);
    for (let i = top + 1; i < n; i++) if (H[i][1] >= back) { if (i <= imp + 3) imp = i; break; }
    // Finish: first still moment after impact.
    let fin = imp + 1;
    while (fin < n - 1 && !(sp[fin] < thr && sp[fin + 1] < thr)) fin++;
    fin = Math.min(n - 1, fin);
    const ok = addr < top && top < imp && imp <= fin;
    return { addr, top, imp, fin, ok };
  }

  const grade = (v, good, okr) => (v >= good[0] && v <= good[1]) ? 2 : (v >= okr[0] && v <= okr[1]) ? 1 : 0;
  const pct = v => (v > 0 ? '+' : '') + Math.round(v) + '%';

  function run(frames, opts) {
    const P = fill(frames);
    if (!P) return { error: 'No golfer was detected. Film the whole body in good light, with nothing in front of you.' };
    const ts = frames.map(f => f.t), S = series(P);
    const auto = phases(S, ts);
    const ph = Object.assign({ fin: P.length - 1 }, auto || {}, opts.phases || {});
    if (!(ph.addr < ph.top && ph.top < ph.imp)) return { error: 'Couldn’t find a full swing in this clip. Make sure it runs from address to finish and your hands stay in frame.', S, P, ph: auto };
    const R = opts.hand !== 'L';
    const L = R ? { s: 11, e: 13, w: 15, h: 23, k: 25, a: 27 } : { s: 12, e: 14, w: 16, h: 24, k: 26, a: 28 };
    const Tr = R ? { s: 12, h: 24, k: 26, a: 28 } : { s: 11, h: 23, k: 25, a: 27 };
    const A = P[ph.addr], T = P[ph.top], I = P[ph.imp];
    const shA = S.sh[ph.addr], hpA = S.hip[ph.addr], torso = dist(shA, hpA) || 1;
    const shW = dist(A[11], A[12]);
    const view = opts.view === 'auto' || !opts.view ? (shW / torso > .5 ? 'face' : 'dtl') : opts.view;
    const nrm = v => v / torso * 100;
    const vis = (...ix) => ix.every(i => A[i][2] > .3);
    const tB = ts[ph.top] - ts[ph.addr], tD = ts[ph.imp] - ts[ph.top], ratio = tB / tD;
    const M = [];
    // Pro-match style mode: style checks use the pro's ranges (never wider than tour players show); fundamentals never change.
    const SP = opts.style ? PROS.find(p => p.k === opts.style) : null, ST = (SP && STYLE[SP.k]) || {};
    const rg = (id, g, o) => ST[id] ? ST[id] : [g, o], tuned = new Set();
    const gr = (id, v, g, o) => { const r = rg(id, g, o); if (ST[id]) tuned.add(id); return grade(v, r[0], r[1]); };
    const tr = rg('tempo', [2.5, 3.6], [2, 4.2])[0];
    M.push({ id: 'tempo', area: 'tempo', title: 'Tempo', value: ratio.toFixed(1) + ' : 1', score: gr('tempo', ratio, [2.5, 3.6], [2, 4.2]), frame: ph.top, drill: 5,
      msg: ratio < tr[0] ? `Backswing ${tB.toFixed(2)}s vs downswing ${tD.toFixed(2)}s — you’re rushing from the top.` : ratio > tr[1] ? `Backswing ${tB.toFixed(2)}s is long for a ${tD.toFixed(2)}s downswing; a smoother transition may add speed.` : `Backswing ${tB.toFixed(2)}s, downswing ${tD.toFixed(2)}s — ${SP ? 'right in ' + SP.name + '\u2019s rhythm' : 'close to the 3 : 1 rhythm good players share'}.` });
    if (SP) { const d = tB - SP.tB;
      M.push({ id: 'pace', area: 'tempo', title: 'Backswing pace vs ' + SP.name, value: tB.toFixed(2) + ' s', score: Math.abs(d) <= .08 ? 2 : Math.abs(d) <= .16 ? 1 : 0, frame: ph.top, drill: 5, tunedTo: SP.name,
        msg: Math.abs(d) <= .08 ? `Your backswing takes ${tB.toFixed(2)} s, matching ${SP.name}\u2019s ${SP.style}.` : d > 0 ? `${tB.toFixed(2)} s backswing, slower than ${SP.name}\u2019s ~${SP.tB.toFixed(2)} s. Keep the same rhythm, just a touch quicker.` : `${tB.toFixed(2)} s backswing, quicker than ${SP.name}\u2019s ~${SP.tB.toFixed(2)} s. Let it breathe a little more.` }); }

    if (view === 'face') {
      const tdir = Math.sign(A[L.s][0] - A[Tr.s][0]) || 1;
      const away = nrm(-(S.head[ph.top][0] - S.head[ph.addr][0]) * tdir);
      M.push({ id: 'headB', area: 'head', title: 'Head in backswing', value: pct(away), score: grade(away, [-10, 18], [-18, 28]), frame: ph.top, drill: 3,
        msg: away > 18 ? 'Your head slides away from the target going back. Turn around a steady centre instead of swaying.' : away < -10 ? 'Your head moves toward the target going back (a reverse pivot). Let weight load into the trail side.' : 'Head stays centred as you turn back \u2014 a little drift away from the target is normal.' });
      const dy = nrm(S.head[ph.imp][1] - S.head[ph.addr][1]);
      M.push({ id: 'headI', area: 'head', title: 'Head height at impact', value: pct(-dy), score: grade(Math.abs(dy), [0, 8], [0, 15]), frame: ph.imp, drill: 4,
        msg: dy > 8 ? 'Head drops at impact — a common cause of fat shots.' : dy < -8 ? 'Head rises through impact — a common cause of thin and topped shots.' : 'Head height holds steady through impact.' });
      const sway = nrm(-(S.hip[ph.top][0] - hpA[0]) * tdir);
      M.push({ id: 'hipB', area: 'hips', title: 'Hip sway at the top', value: Math.round(sway) === 0 ? 'Level' : Math.abs(Math.round(sway)) + '% ' + (sway > 0 ? 'away' : 'toward'), score: grade(sway, [-28, 6], [-40, 14]), frame: ph.top, drill: 3,
        msg: sway > 6 ? 'Hips slide away from the target at the top \u2014 the most common amateur pattern. Tour players\u2019 hips are level with or slightly toward the target by the top.' : sway < -28 ? 'Hips slide a long way toward the target at the top. Turn more and slide less.' : 'Hips are level with or slightly toward the target at the top, like tour players.' });
      const shift = nrm((S.hip[ph.imp][0] - hpA[0]) * tdir);
      M.push({ id: 'hipI', area: 'hips', title: 'Weight shift at impact', value: pct(shift), score: grade(shift, [4, 30], [0, 40]), frame: ph.imp, drill: 8,
        msg: shift < 4 ? 'Hips haven’t moved toward the target by impact — you’re hanging back.' : shift > 30 ? 'Hips slide far past the ball; turn more and slide less.' : 'Good lateral shift toward the target before impact.' });
      const tilt = deg(Math.atan2((hpA[0] - shA[0]) * tdir, hpA[1] - shA[1]));
      M.push({ id: 'tilt', area: 'posture', title: 'Spine tilt at address', value: Math.round(tilt) + '°', score: grade(tilt, [2, 15], [-2, 20]), frame: ph.addr, drill: 7,
        msg: tilt < 2 ? 'Upper body leans toward the target at setup. Tilt slightly away, trail shoulder lower.' : tilt > 15 ? 'Lots of tilt away from the target at setup; it can lead to hitting behind the ball.' : 'Spine tilts slightly away from the target — a solid setup.' });
    } else {
      const bdir = Math.sign(S.hands[ph.addr][0] - hpA[0]) || 1;
      const sp = i => deg(Math.atan2(Math.abs(S.sh[i][0] - S.hip[i][0]), S.hip[i][1] - S.sh[i][1]));
      const a0 = sp(ph.addr), a1 = sp(ph.imp);
      M.push({ id: 'spine', area: 'posture', title: 'Forward bend at address', value: Math.round(a0) + '°', score: grade(a0, [25, 50], [18, 58]), frame: ph.addr, drill: 7,
        msg: a0 < 25 ? 'Quite upright at setup. Hinge more from the hips.' : a0 > 50 ? 'Very bent over at setup; stand a little taller.' : 'Athletic forward bend from the hips.' });
      const loss = a0 - a1;
      M.push({ id: 'post', area: 'posture', title: 'Posture through impact', value: (loss > 0 ? '−' : '+') + Math.abs(Math.round(loss)) + '°', score: grade(loss, [-6, 6], [-12, 11]), frame: ph.imp, drill: 2,
        msg: loss > 6 ? `You stand up ${Math.round(loss)}° by impact (loss of posture). Keep your chest over the ball.` : 'You keep your spine angle into impact.' });
      const ee = nrm((S.hip[ph.imp][0] - hpA[0]) * bdir);
      M.push({ id: 'ee', area: 'hips', title: 'Early extension', value: pct(ee), score: grade(ee, [-100, 5], [-100, 12]), frame: ph.imp, drill: 2,
        msg: ee > 5 ? 'Hips move toward the ball in the downswing, which makes you stand up. Keep your backside on the line.' : 'Hips stay back as you turn through.' });
      if (T[L.s][2] > .3 && T[Tr.s][2] > .3) {
        const stl = deg(Math.atan2(T[L.s][1] - T[Tr.s][1], Math.abs(T[L.s][0] - T[Tr.s][0]) || 1));
        M.push({ id: 'stilt', area: 'posture', title: 'Shoulder tilt at the top', value: Math.round(stl) + '\u00b0', score: grade(stl, [28, 50], [20, 58]), frame: ph.top, drill: 7,
          msg: stl < 28 ? 'Shoulders turn fairly level at the top. Tour players tilt more \u2014 feel the lead shoulder move down as it turns.' : stl > 50 ? 'Very steep shoulder tilt at the top; it can cause a tilt-and-dip pattern.' : 'Shoulders tilt and turn like tour players at the top.' });
      }
      const hm = nrm(dist(S.head[ph.imp], S.head[ph.addr]));
      const dy = nrm(S.head[ph.imp][1] - S.head[ph.addr][1]);
      M.push({ id: 'headD', area: 'head', title: 'Head movement to impact', value: Math.round(hm) + '%', score: grade(hm, [0, 14], [0, 22]), frame: ph.imp, drill: 4,
        msg: hm <= 14 ? 'Head stays quiet from setup to impact.' : dy < -6 ? 'Head rises before impact, usually with loss of posture.' : dy > 6 ? 'Head dips toward the ball before impact.' : 'Head moves toward or away from the ball before impact.' });
    }
    if (vis(L.s, L.e, L.w) || T[L.e][2] > .3) {
      const el = ang3(T[L.s], T[L.e], T[L.w]);
      M.push({ id: 'arm', area: 'arms', title: 'Lead arm at the top', value: Math.round(el) + '°', score: grade(el, [158, 180], [142, 180]), frame: ph.top, drill: 6,
        msg: el < 158 ? 'Lead arm bends at the top, which shortens the arc. Keep it extended (not locked).' : 'Lead arm stays extended at the top.' });
    }
    if (A[Tr.a][2] > .3 && A[Tr.k][2] > .3) {
      const k0 = ang3(A[Tr.h], A[Tr.k], A[Tr.a]), k1 = ang3(T[Tr.h], T[Tr.k], T[Tr.a]), dk = k1 - k0;
      M.push({ id: 'knee', area: 'knees', title: 'Trail knee flex', value: (dk > 0 ? '+' : '') + Math.round(dk) + '°', score: gr('knee', dk, [-12, 12], [-20, 22]), frame: ph.top, drill: 3,
        msg: dk > rg('knee', [-12, 12])[0][1] ? 'Trail leg straightens in the backswing. Keep some flex to stay grounded.' : dk < -12 ? 'Trail knee bends more going back; keep its flex constant.' : 'Trail knee keeps its flex at the top.' });
    }
    // ---- club (only when the shaft was found) ----
    const K = frames.map(f => f.k || null);
    const angd = (a, b) => Math.abs(((a - b) % 360 + 540) % 360 - 180);
    const good = j => { const k = K[j]; if (!k || k[2] < 4) return null; for (const o of [-1, 1, -2, 2]) { const n = K[j + o]; if (n && n[2] >= 3 && angd(n[0], k[0]) < 30) return k; } return null; };
    const kAt = i => { for (const o of [0, 1, -1, 2, -2]) { const k = good(i + o); if (k) return k; } return null; };
    const dv = k => [Math.cos(k[0] * Math.PI / 180), Math.sin(k[0] * Math.PI / 180)];
    if (K.some(Boolean)) {
      if (view === 'face') {
        const tdir = Math.sign(A[L.s][0] - A[Tr.s][0]) || 1, k0 = kAt(ph.addr), kt = kAt(ph.top);
        if (k0) { const d = dv(k0), lean = deg(Math.atan2(-d[0] * tdir, d[1]));
          M.push({ id: 'clean', area: 'club', title: 'Shaft lean at address', value: Math.round(lean) + '°', score: grade(lean, [-2, 12], [-8, 20]), frame: ph.addr, drill: 4,
            msg: lean < -2 ? 'Shaft leans away from the target at setup — hands behind the ball. Set your hands even with or slightly ahead of the ball.' : lean > 12 ? 'Lots of forward shaft lean at setup; it can de-loft the club. Hands just slightly ahead is enough.' : 'Hands slightly ahead of the clubhead — a solid setup.' }); }
        if (kt) { const d = dv(kt), el = deg(Math.atan2(-d[1], Math.abs(d[0])));
          M.push({ id: 'ctop', area: 'club', title: 'Club at the top', value: el > 15 ? 'Short ' + Math.round(el) + '°' : el < -15 ? 'Past ' + Math.round(-el) + '°' : 'Parallel', score: (() => { const c = ST.ctop || [15, 25]; if (ST.ctop) tuned.add('ctop'); return el < -c[1] ? 0 : el < -c[0] || el > 50 ? 1 : 2; })(), frame: ph.top, drill: 10,
            msg: ST.ctop && el < -15 && el >= -ST.ctop[0] ? `Past parallel at the top \u2014 normal for ${SP.name}\u2019s long, full-turn style.` : el < -15 ? 'The club goes past parallel at the top (overswing). A shorter, wider backswing is easier to control.' : el > 15 ? 'The club stops short of parallel — a compact three-quarter backswing. Fine for control; turn more if you want distance.' : 'The club reaches about parallel at the top.' }); }
      } else {
        const bdir = Math.sign(S.hands[ph.addr][0] - hpA[0]) || 1, k0 = kAt(ph.addr);
        const up = d => d[1] > 0 ? [-d[0], -d[1]] : d, th = d => { const u = up(d); return deg(Math.atan2(-u[1], u[0] * bdir)); };
        if (k0) {
          const d0 = dv(k0), plane = deg(Math.atan2(Math.abs(d0[1]), Math.abs(d0[0]))), t0 = th(d0);
          M.push({ id: 'cplane0', area: 'club', title: 'Shaft plane at address', value: Math.round(plane) + '°', score: grade(plane, [35, 68], [28, 75]), frame: ph.addr, drill: 7,
            msg: plane > 68 ? 'Very upright shaft at setup — you may be standing too close to the ball.' : plane < 35 ? 'Very flat shaft at setup — you may be reaching for the ball.' : 'Shaft angle at setup looks normal.' });
          let p3 = -1; for (let i = ph.addr + 1; i < ph.top; i++) if (S.hands[i][1] <= S.sh[i][1] + .3 * (S.hip[i][1] - S.sh[i][1])) { p3 = i; break; }
          const k3 = p3 > 0 ? kAt(p3) : null;
          if (k3) { const diff = th(dv(k3)) - t0;
            M.push({ id: 'cplane', area: 'club', title: 'Swing plane (backswing)', value: (diff > 0 ? '+' : '') + Math.round(diff) + '°', score: grade(diff, [-10, 10], [-20, 20]), frame: p3, drill: diff < 0 ? 0 : 9,
              msg: diff < -10 ? 'The club is steeper than your address plane in the backswing — a common start to an over-the-top move.' : diff > 10 ? 'The club gets flatter (more behind you) than your address plane in the backswing.' : 'The shaft stays parallel to your address plane — on plane.' }); }
        }
      }
    }
    // ---- Juanmi drill: checkpoints, lower body first, extension, balanced finish ----
    const H = S.hands, Hp = S.hip;
    let p2 = -1; for (let i = ph.addr + 1; i < ph.top; i++) if (H[i][1] <= Hp[i][1]) { p2 = i; break; }
    let p6 = -1; for (let i = ph.top + 1; i < ph.imp; i++) if (H[i][1] >= Hp[i][1] - .2 * torso) { p6 = i; break; }
    if (view === 'face') {
      const tdir = Math.sign(A[L.s][0] - A[Tr.s][0]) || 1;
      if (p6 > 0) { const d6 = (Hp[p6][0] - Hp[ph.top][0]) * tdir, dI = (Hp[ph.imp][0] - Hp[ph.top][0]) * tdir;
        if (dI > .04 * torso) { const f = Math.max(0, Math.min(1.2, d6 / dI));
          M.push({ id: 'seq', area: 'hips', title: 'Lower body leads', value: Math.round(Math.min(1, f) * 100) + '% by delivery', score: f >= .55 ? 2 : f >= .35 ? 1 : 0, frame: p6, drill: 8, jm: 1,
            msg: f >= .55 ? 'Your hips have done most of their shift toward the target before the hands get to hip height \u2014 the lower body is leading.' : 'The arms are starting down before the hips move. Start the downswing with a bump of the lead hip toward the target, then let the arms fall.' }); }
      }
      if (A[L.a][2] > .3 && A[Tr.a][2] > .3 && ph.fin > ph.imp + 1) {
        const span = (A[L.a][0] - A[Tr.a][0]) * tdir || 1, f = (Hp[ph.fin][0] - A[Tr.a][0]) * tdir / span;
        M.push({ id: 'finish', area: 'posture', title: 'Balanced finish', value: Math.round(f * 100) + '% on lead side', score: f >= .7 && f <= 1.2 ? 2 : f >= .5 && f <= 1.35 ? 1 : 0, frame: ph.fin, drill: 8, jm: 1,
          msg: f < .5 ? 'You finish with your weight on the back foot. Finish tall with your belt facing the target and the back heel up.' : f > 1.2 ? 'Your hips move past the lead foot at the finish \u2014 you may be falling toward the target. Hold a balanced finish for 3 seconds.' : f < .7 ? 'Most of your weight gets to the lead side. Push it a bit further \u2014 belt to the target, back foot on its toe.' : 'Weight finishes on the lead side, balanced \u2014 a full finish.' });
      }
      if (K.some(Boolean)) {
        const k2 = p2 > 0 ? kAt(p2) : null;
        if (k2) { const d = dv(k2), el = deg(Math.atan2(-d[1], Math.abs(d[0])));
          M.push({ id: 'p2', area: 'club', title: 'Shaft parallel going back', value: (el >= 0 ? '+' : '') + Math.round(el) + '\u00b0', score: grade(el, [-20, 25], [-35, 45]), frame: p2, drill: 9, jm: 1,
            msg: el > 25 ? 'The club already points up when your hands reach hip height \u2014 an early wrist set. Feel a wider, lower takeaway.' : el < -20 ? 'The club still points at the ground at hip height \u2014 the wrists set late. Let them hinge a little sooner.' : 'Shaft is about parallel to the ground at hip height \u2014 on checkpoint.' }); }
        const k6 = p6 > 0 ? kAt(p6) : null;
        if (k6) { const g = grip(P[p6]), a = k6[0] * Math.PI / 180, head = [g[0] + Math.cos(a) * k6[1], g[1] + Math.sin(a) * k6[1]], lag = ang3(P[p6][L.s], g, head);
          M.push({ id: 'lag', area: 'club', title: 'Lag at delivery', value: Math.round(lag) + '\u00b0', score: lag <= 115 ? 2 : lag <= 140 ? 1 : 0, frame: p6, drill: 10, jm: 1,
            msg: lag > 140 ? 'The club has already thrown out in line with your arm at hip height (casting). Keep the wrist angle longer and let the body turn deliver it.' : lag > 115 ? 'Some lag is being lost early. Hold the wrist angle a little longer as the hands come down.' : 'Shaft and lead arm keep a strong angle at hip height \u2014 good lag.' }); }
      }
    }
    let p8 = -1; for (let i = ph.imp + 1; i <= ph.fin; i++) if (H[i][1] <= Hp[i][1] - .3 * torso) { p8 = i; break; }
    if (p8 > 0) { const E = P[p8], tE = R ? 14 : 13, tW = R ? 16 : 15;
      if (E[Tr.s][2] > .3 && E[tE][2] > .3 && E[tW][2] > .3) { const ex = ang3(E[Tr.s], E[tE], E[tW]);
        M.push({ id: 'ext', area: 'arms', title: 'Extension after impact', value: Math.round(ex) + '\u00b0', score: ex >= 150 ? 2 : ex >= 130 ? 1 : 0, frame: p8, drill: 6, jm: 1,
          msg: ex >= 150 ? 'Both arms reach long toward the target after the ball.' : 'Your trail arm is folding early after impact (chicken wing). Feel both arms extend toward the target past the ball.' }); } }
    const hh = nrm(S.sh[ph.top][1] - S.hands[ph.top][1]);
    M.push({ id: 'hands', area: 'hands', title: 'Hand height at the top', value: pct(hh), score: gr('hands', hh, [10, 80], [-5, 100]), frame: ph.top, drill: 6,
      msg: SP && ST.hands && grade(hh, ST.hands[0], ST.hands[1]) === 2 ? `Hand height fits ${SP.name}\u2019s ${SP.style}.` : hh < 10 ? 'Hands finish below shoulder height — a short backswing. Fine for control; for distance, turn more.' : 'Hands reach well above the shoulders at the top.' });
    const BASIS = { tempo: 'tour data', hipB: 'tour data', hipI: 'tour data', ee: 'tour data', post: 'tour data', stilt: 'tour data', tilt: 'tour data',
      spine: 'coaching guideline', arm: 'coaching guideline', headB: 'coaching guideline', headI: 'coaching guideline', headD: 'coaching guideline', knee: 'coaching guideline',
      clean: 'coaching guideline', ctop: 'coaching guideline', cplane0: 'coaching guideline', cplane: 'coaching guideline', hands: 'app estimate',
      seq: 'coaching guideline', finish: 'coaching guideline', p2: 'coaching guideline', lag: 'coaching guideline', ext: 'coaching guideline' };
    M.forEach(m => m.basis = (tuned.has(m.id) || m.tunedTo) ? 'tuned to ' + SP.name + '\u2019s style' : BASIS[m.id] || 'app estimate');
    const sc = M.filter(m => m.score != null);
    const score = Math.round(sc.reduce((a, m) => a + m.score, 0) / (2 * sc.length) * 100);
    return { P, S, ph, auto, view, torso, metrics: M, score, tB, tD, ratio, hh, style: SP ? SP.name : null };
  }
  // Pro comparison. Timings: Tour Tempo frame groups at 30 fps (21/7, 24/8, 27/9),
  // Jon Rahm ~0.70 s short backswing, Corey Conners 0.937 s at ~3.5:1, John Daly very long backswing.
  const PROS = [
    { k: 'g21', name: 'Jack Nicklaus', also: 'Gary Player, Arnold Palmer, Annika Sorenstam', tB: .70, r: 3, len: 'full', style: 'quick, crisp 21/7 tempo' },
    { k: 'g24', name: 'Ernie Els', also: 'Sam Snead, Fred Couples, Nick Price', tB: .80, r: 3, len: 'full', style: 'smooth 24/8 tempo' },
    { k: 'g27', name: 'Jim Furyk', also: 'Bobby Jones, David Toms', tB: .90, r: 3, len: 'full', style: 'patient 27/9 tempo' },
    { k: 'rahm', name: 'Jon Rahm', also: '', tB: .70, r: 3, len: 'short', style: 'short, quick backswing with full power' },
    { k: 'conners', name: 'Corey Conners', also: '', tB: .94, r: 3.5, len: 'full', style: 'slow, smooth backswing with a pause at the top' },
    { k: 'daly', name: 'John Daly', also: '', tB: .85, r: 3, len: 'long', style: 'extra-long, full-turn backswing' }
  ];
  // Style ranges per pro: [good, ok]. Only style checks; each stays inside what tour players actually do.
  const T3 = [[2.6, 3.4], [2, 4.2]];
  const STYLE = {
    g21: { tempo: T3 }, g24: { tempo: T3 }, g27: { tempo: T3 },
    rahm: { tempo: T3, hands: [[-5, 60], [-15, 85]] },
    conners: { tempo: [[2.9, 4.0], [2.3, 4.6]] },
    daly: { tempo: T3, hands: [[30, 110], [10, 125]], ctop: [35, 50], knee: [[-12, 20], [-20, 30]] }
  };
  function proMatch(res) {
    if (!res || res.error || !res.tB) return null;
    const len = res.hh < 15 ? 'short' : res.hh > 85 ? 'long' : 'full';
    const sc = PROS.map(p => {
      let d = Math.abs(res.tB - p.tB) / .1 + Math.abs(res.ratio - p.r) / .5;
      if (p.len !== len) d += (p.len === 'full' || len === 'full') ? 1.6 : 3;
      return { p, d };
    }).sort((a, b) => a.d - b.d);
    const best = sc[0], sim = Math.max(5, Math.round(100 * Math.exp(-best.d / 4)));
    const lenTxt = { short: 'short (three-quarter) backswing', full: 'full-length backswing', long: 'very long backswing' }[len];
    const rows = [
      { label: 'Backswing time', you: res.tB.toFixed(2) + ' s', tour: '0.65–0.85 s', ok: res.tB >= .6 && res.tB <= .95 },
      { label: 'Downswing time', you: res.tD.toFixed(2) + ' s', tour: '0.23–0.32 s', ok: res.tD >= .2 && res.tD <= .36 },
      { label: 'Tempo', you: res.ratio.toFixed(1) + ' : 1', tour: '≈ 3 : 1', ok: res.ratio >= 2.5 && res.ratio <= 3.6 },
      { label: 'Address → impact', you: (res.tB + res.tD).toFixed(2) + ' s', tour: '0.93–1.20 s', ok: res.tB + res.tD >= .85 && res.tB + res.tD <= 1.3 }
    ];
    const why = `${res.tB.toFixed(2)} s backswing, ${res.ratio.toFixed(1)} : 1 tempo and a ${lenTxt} — closest to ${best.p.name}’s ${best.p.style}.`;
    return { name: best.p.name, also: best.p.also, sim, why, rows, len, runnerUp: sc[1].p.name };
  }
  const grip = p => { const w = mid(p[15], p[16]); if (p[19] && p[20] && p[19][2] > .3 && p[20][2] > .3) { const f = mid(p[19], p[20]); return [(w[0] + f[0]) / 2, (w[1] + f[1]) / 2]; } return w; };
  function proScores(res) {
    if (!res || res.error || !res.tB) return null;
    const len = res.hh < 15 ? 'short' : res.hh > 85 ? 'long' : 'full';
    return PROS.map(p => { let d = Math.abs(res.tB - p.tB) / .1 + Math.abs(res.ratio - p.r) / .5; if (p.len !== len) d += (p.len === 'full' || len === 'full') ? 1.6 : 3;
      return { name: p.name, also: p.also, style: p.style, sim: Math.max(1, Math.round(100 * Math.exp(-d / 4))) }; });
  }
  root.SwingAnalysis = { run, phases, fill, series, ang3, proMatch, proScores, PROS, STYLE, grip };
})(typeof window !== 'undefined' ? window : globalThis);

/* Club shaft finder: searches rays out from the hands for a thin straight line.
   G: gray Uint8Array (w*h), (hx,hy) grip point, T torso length in px, excl: angles (deg) to skip (forearms), prev: last angle or null. */
(function (root) {
  const D = Math.PI / 180, ad = (a, b) => { const d = Math.abs(((a - b) % 360 + 540) % 360 - 180); return d; };
  function detectClub(G, w, h, hx, hy, T, excl, prev) {
    const r0 = .28 * T, r1 = 1.9 * T, st = Math.max(1, T / 140), off = Math.max(2, Math.round(T / 70));
    let best = -1, bestA = null; const scores = [];
    const step = prev != null ? 2 : 3;
    for (let a = 0; a < 360; a += step) {
      if (prev != null && ad(a, prev) > 50) continue;
      if (excl.some(e => ad(a, e) < 22)) continue;
      const c = Math.cos(a * D), s = Math.sin(a * D), px = -s, py = c;
      const seg = [0, 0, 0, 0], sn = [0, 0, 0, 0]; let n = 0;
      const tot = Math.floor((r1 - r0) / st);
      for (let k = 0; k <= tot; k++) {
        const r = r0 + k * st, x = hx + c * r, y = hy + s * r;
        if (x < off + 1 || y < off + 1 || x >= w - off - 1 || y >= h - off - 1) break;
        const v = G[(y | 0) * w + (x | 0)], a1 = G[((y + py * off) | 0) * w + ((x + px * off) | 0)], a2 = G[((y - py * off) | 0) * w + ((x - px * off) | 0)];
        const q = Math.min(3, (4 * k / (tot + 1)) | 0); seg[q] += v - (a1 + a2) / 2; sn[q]++; n++;
      }
      if (n < 10) continue;
      let sc = 0, used = 0;
      for (let q = 0; q < 4; q++) if (sn[q] > 2) { sc += Math.abs(seg[q]) / sn[q]; used++; }
      sc = used ? sc / 4 : 0; // missing segments (off-frame) count as zero
      scores.push(sc); if (sc > best) { best = sc; bestA = a; }
    }
    if (bestA == null || scores.length < 5) return null;
    const sorted = scores.slice().sort((a, b) => a - b), med = sorted[sorted.length >> 1];
    // length: walk the best ray while the line response holds
    const c = Math.cos(bestA * D), s = Math.sin(bestA * D), px = -s, py = c; let len = r0, miss = 0;
    for (let r = r0; r <= r1 * 1.15; r += st) {
      const x = hx + c * r, y = hy + s * r; if (x < off + 1 || y < off + 1 || x >= w - off - 1 || y >= h - off - 1) break;
      const v = G[(y | 0) * w + (x | 0)], a1 = G[((y + py * off) | 0) * w + ((x + px * off) | 0)], a2 = G[((y - py * off) | 0) * w + ((x - px * off) | 0)];
      if (Math.abs(v - (a1 + a2) / 2) > best * .35) { len = r; miss = 0 } else if (++miss > 12) break;
    }
    return { a: bestA, conf: best / (med + 1), len, s: best };
  }
  root.SwingAnalysis = Object.assign(root.SwingAnalysis || {}, { detectClub });
})(typeof window !== 'undefined' ? window : globalThis);
