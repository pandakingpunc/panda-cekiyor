// Panda Çekiyor arayüzü. Ağırlıkları açar, Web Worker havuzu kurar,
// tek videoda CFG'yi 2 Worker'a böler (2x hız), tüm kareleri canlı oynatır ve GIF89a indirir.
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const VERI = window.PANDA_VERI; // build.mjs gömer: { meta, f16 (base64) }

  const SINIF = [
    ['roket', 'Roket', '🚀'],
    ['ufo', 'UFO', '🛸'],
    ['yanardag', 'Yanardağ', '🌋'],
    ['havai', 'Havai fişek', '🎆'],
    ['gemi', 'Gemi', '🚢'],
    ['araba', 'Araba', '🚗'],
    ['top', 'Top', '🏀'],
    ['kedi', 'Kedi', '🐱'],
    ['simsek', 'Şimşek', '⛈️'],
    ['panda', 'Panda', '🐼'],
  ];

  const YORUM_CEKERKEN = [
    'Motor! (Motor biraz tekliyor.)',
    'Işıkçı bambu yemeye gitti, eldekiyle idare…',
    'Kamerayı ters tutuyor ama çok özgüvenli.',
    'Fizik kuralları yönetmen tarafından tartışılıyor…',
    '12 kareyi birden aklında tutmaya çalışıyor…',
    'Aksiyon! Oyuncu biraz yamulmuş olabilir.',
    'Gürültüden senaryo çıkarıyor. İddialı.',
    'Kurgu masasında bambu kırıntısı var…',
  ];

  const YORUM_BITTI = {
    roket: 'Roket kalktı. Yörüngeye ulaşıp ulaşmadığı gizli.',
    ufo: 'UFO geldi. İnek konusunda resmi açıklama yok.',
    yanardag: 'Yanardağ patladı. Lav biraz kararsız aktı ama olsun.',
    havai: 'Havai fişek. Bütçe 12 kareye yetti.',
    gemi: 'Gemi yüzdü. Deniz tuttuysa Panda sorumlu değil.',
    araba: 'Araba gitti. Ehliyeti sorulmadı.',
    top: 'Top sekti. Newton biraz kaşlarını çattı.',
    kedi: 'Kedi zıpladı. Yere dört ayak üstüne indiği varsayılıyor.',
    simsek: 'Şimşek çaktı. Evin ışığı hâlâ yanıyor, sağlam elektrikçi.',
    panda: 'Panda dans etti. Yönetmen kendi filminde başrol.',
  };

  function f16coz(b64) {
    const bin = atob(b64), n = bin.length >> 1, out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const h = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
      const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
      out[i] = e === 0 ? s * f * 5.960464477539063e-8 : e === 31 ? (f ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + f / 1024);
    }
    return out;
  }

  const meta = VERI.meta;
  const cfg = meta.cfg;
  const Fm = cfg.F, H = cfg.H, HW = H * H, N = Fm * 3 * HW;
  const agirlik = f16coz(VERI.f16);

  $('rParam').textContent = (meta.params / 1e6).toFixed(2).replace('.', ',') + ' M parametre';
  $('rBoyut').textContent = `${Fm} kare · ${H}×${H}`;
  $('rAdim').textContent = meta.step.toLocaleString('tr-TR') + ' adım eğitildi';
  $('iBoyut').textContent = `${Fm} kare · ${H}×${H}`;
  $('teknik').textContent = `(2+1)D U-Net kanallar ${cfg.ch.join('/')} · ${Fm}×3×${H}×${H} · GroupNorm ${cfg.groups} · Rectified Flow (shift 1,5) + CFG · ağırlıklar float16 · kaynak ${meta.kaynak}`;

  // ---- Web Worker havuzu ----
  const motorKod = $('motorKod').textContent;
  const isciKod = motorKod + `
    let model = null;
    self.onmessage = (e) => {
      const d = e.data;
      if (d.tip === 'yukle') { model = new self.PandaVideoMotor.Model(d.paket); self.postMessage({ tip: 'hazir' }); return; }
      if (d.tip === 'eval') {
        const v = model.forward(d.x, d.t, d.y);
        self.postMessage({ tip: 'eval_ok', tag: d.tag, v: v.slice() });
        return;
      }
      if (d.tip === 'cek') {
        const x = model.sample({
          sinif: d.sinif, adim: d.adim, w: d.w, shift: d.shift, seed: d.seed,
          onStep: (i, n, x0) => self.postMessage({ tip: 'adim', id: d.id, i, n, x: x0.slice() }),
        });
        self.postMessage({ tip: 'bitti', id: d.id, x: x.slice() });
      }
    };`;

  const isciSayi = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1));
  let isciler = [], yedekModel = null, hazirSay = 0;
  const btn = $('cek');

  function yedegeGec(err) {
    if (yedekModel) return;
    console.warn('Worker kullanılamıyor, ana iş parçacığında çekilecek', err);
    isciler.forEach((w) => w.terminate());
    isciler = [];
    yedekModel = new window.PandaVideoMotor.Model({ cfg, tensors: meta.tensors, f32: agirlik });
    if (!calisiyor && btn.disabled) { btn.disabled = false; btn.textContent = 'Çek!'; }
  }

  function havuzKur() {
    isciler.forEach((w) => w.terminate());
    isciler = [];
    hazirSay = 0;
    if (yedekModel) {
      if (!calisiyor && btn.disabled) { btn.disabled = false; btn.textContent = 'Çek!'; }
      return;
    }
    try {
      const url = URL.createObjectURL(new Blob([isciKod], { type: 'text/javascript' }));
      for (let i = 0; i < isciSayi; i++) {
        const w = new Worker(url);
        w.onmessage = (e) => {
          if (e.data.tip === 'hazir') {
            hazirSay++;
            if (!calisiyor && btn.disabled && hazirSay >= 1) {
              btn.disabled = false;
              btn.textContent = 'Çek!';
            }
          }
        };
        w.onerror = (e) => yedegeGec(e);
        w.postMessage({ tip: 'yukle', paket: { cfg, tensors: meta.tensors, f32: agirlik } });
        isciler.push(w);
      }
    } catch (err) { yedegeGec(err); }
  }

  // ---- sahne düğmeleri ----
  let secili = 1; // UFO varsayılan — ilk bakışta en komik!
  SINIF.forEach(([, ad, emo], i) => {
    const b = document.createElement('button');
    b.className = 'sinif';
    b.setAttribute('role', 'radio');
    b.setAttribute('aria-checked', i === secili ? 'true' : 'false');
    b.innerHTML = `<span>${emo}</span>${ad}`;
    b.onclick = () => {
      secili = i;
      document.querySelectorAll('.sinif').forEach((x, j) => x.setAttribute('aria-checked', j === i ? 'true' : 'false'));
    };
    $('siniflar').appendChild(b);
  });
  $('w').oninput = () => { $('wDeger').textContent = (+$('w').value).toFixed(1); };

  // ---- çizim ve oynatma ----
  let aktifKartlar = [];
  let oynatZaman = null;

  function kareBoya(cv, clip, f) {
    const ctx = cv.getContext('2d'), im = ctx.createImageData(H, H), d = im.data;
    const fb = f * 3 * HW;
    for (let p = 0; p < HW; p++) {
      for (let c = 0; c < 3; c++) {
        const v = Math.round((clip[fb + c * HW + p] + 1) * 127.5);
        d[p * 4 + c] = v < 0 ? 0 : v > 255 ? 255 : v;
      }
      d[p * 4 + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
  }

  function klibiGuncelle(k, clip) {
    k.clip = clip;
    for (let f = 0; f < Fm; f++) kareBoya(k.minikler[f], clip, f);
    kareBoya(k.cv, clip, k.f);
  }

  function oynaticiKur() {
    if (oynatZaman) clearInterval(oynatZaman);
    const fps = +$('fps').value || 8;
    oynatZaman = setInterval(() => {
      for (const k of aktifKartlar) {
        if (!k.clip || !k.oynuyor) continue;
        k.f = (k.f + 1) % Fm;
        kareBoya(k.cv, k.clip, k.f);
        k.sayac.textContent = `${k.f + 1}/${Fm}`;
        k.minikler.forEach((m, j) => m.classList.toggle('aktif', j === k.f));
      }
    }, Math.round(1000 / fps));
  }
  $('fps').onchange = oynaticiKur;
  oynaticiKur();

  function indirBlob(blob, ad) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.download = ad;
    a.href = url;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }

  function indirSeritPng(clip, ad) {
    const sc = 4, pad = 2, hs = H * sc;
    const b = document.createElement('canvas');
    b.width = Fm * hs + (Fm + 1) * pad;
    b.height = hs + 2 * pad;
    const ctx = b.getContext('2d');
    ctx.fillStyle = '#121212';
    ctx.fillRect(0, 0, b.width, b.height);
    const tmp = document.createElement('canvas');
    tmp.width = tmp.height = H;
    ctx.imageSmoothingEnabled = false;
    for (let f = 0; f < Fm; f++) {
      kareBoya(tmp, clip, f);
      ctx.drawImage(tmp, pad + f * (hs + pad), pad, hs, hs);
    }
    b.toBlob((blob) => blob && indirBlob(blob, ad), 'image/png');
  }

  function indirGif(clip, ad) {
    const fps = +$('fps').value || 8;
    const bytes = window.PandaGif.encodeGif(clip, Fm, H, H, 10, fps);
    indirBlob(new Blob([bytes], { type: 'image/gif' }), ad);
  }

  // ---- üretim ----
  let calisiyor = false, oturum = 0;

  function bitir(mesaj) {
    calisiyor = false;
    btn.classList.remove('dur');
    btn.textContent = 'Bir daha çek!';
    $('rec').classList.remove('aktif');
    if (mesaj) $('yorum').textContent = mesaj;
  }

  function baslat() {
    if (calisiyor) {
      oturum++;
      havuzKur();
      $('ilerleme').firstChild.style.width = '0';
      bitir('Kestik! Panda yönetmen koltuğundan indi, biraz kırgın.');
      return;
    }
    const benim = ++oturum;
    const sinif = secili, [kod, ad] = SINIF[sinif];
    const adet = +$('adet').value, adim = +$('adim').value, w = +$('w').value, shift = 1.5;
    calisiyor = true;
    btn.classList.add('dur');
    btn.textContent = 'Kestik!';
    $('rec').classList.add('aktif');
    $('ilerleme').firstChild.style.width = '0';
    $('tuvalBaslik').textContent = `Panda ${adet > 1 ? adet + ' tane ' : ''}${ad.toLocaleLowerCase('tr-TR')} çekiyor`;

    const grid = $('grid');
    grid.innerHTML = '';
    grid.style.setProperty('--kolon', adet === 1 ? '1' : '2');
    grid.style.setProperty('--maxw', adet === 1 ? '400px' : '780px');
    const kartlar = [];
    for (let i = 0; i < adet; i++) {
      const el = document.createElement('div');
      el.className = 'kart';
      el.innerHTML = `
        <canvas class="ana" width="${H}" height="${H}"></canvas>
        <div class="serit" style="--kare:${Fm}"></div>
        <div class="alt">
          <button class="oynat" title="Oynat / Duraklat" disabled>⏸</button>
          <span class="sayac">1/${Fm}</span>
          <span class="durum">sırada</span>
          <button class="png" hidden>PNG</button>
          <button class="gif birincil" hidden>GIF indir</button>
        </div>`;
      const serit = el.querySelector('.serit');
      const minikler = [];
      const k = {
        cv: el.querySelector('canvas.ana'),
        minikler,
        oynatBtn: el.querySelector('button.oynat'),
        sayac: el.querySelector('.sayac'),
        durum: el.querySelector('.durum'),
        pngBtn: el.querySelector('button.png'),
        gifBtn: el.querySelector('button.gif'),
        clip: null, f: 0, oynuyor: true, ilerleme: 0,
      };
      for (let f = 0; f < Fm; f++) {
        const mc = document.createElement('canvas');
        mc.width = mc.height = H;
        if (f === 0) mc.classList.add('aktif');
        mc.onclick = () => {
          if (!k.clip) return;
          k.oynuyor = false;
          k.oynatBtn.textContent = '▶';
          k.f = f;
          kareBoya(k.cv, k.clip, f);
          k.sayac.textContent = `${f + 1}/${Fm}`;
          k.minikler.forEach((m, j) => m.classList.toggle('aktif', j === f));
        };
        serit.appendChild(mc);
        minikler.push(mc);
      }
      k.oynatBtn.onclick = () => {
        k.oynuyor = !k.oynuyor;
        k.oynatBtn.textContent = k.oynuyor ? '⏸' : '▶';
      };
      grid.appendChild(el);
      kartlar.push(k);
    }
    aktifKartlar = kartlar;

    const t0 = performance.now();
    let yorumSay = (Math.random() * YORUM_CEKERKEN.length) | 0;
    $('yorum').textContent = YORUM_CEKERKEN[yorumSay++ % YORUM_CEKERKEN.length];
    const yorumZaman = setInterval(() => {
      if (benim !== oturum || !calisiyor) return clearInterval(yorumZaman);
      $('yorum').textContent = YORUM_CEKERKEN[yorumSay++ % YORUM_CEKERKEN.length];
    }, 1800);

    const toplam = () => kartlar.reduce((s, k) => s + k.ilerleme, 0) / adet;
    const tohumTaban = (Math.random() * 1e9) | 0;
    let biten = 0;

    function kartAdim(i, s, n, x0) {
      const k = kartlar[i];
      k.oynatBtn.disabled = false;
      klibiGuncelle(k, x0);
      k.ilerleme = (s + 1) / n;
      k.durum.textContent = `adım ${s + 1}/${n}`;
      $('ilerleme').firstChild.style.width = (toplam() * 100).toFixed(1) + '%';
    }

    function kartBitti(i, x) {
      const k = kartlar[i];
      k.oynatBtn.disabled = false;
      klibiGuncelle(k, x);
      k.ilerleme = 1;
      k.durum.textContent = `${ad} (iddiaya göre)`;
      k.pngBtn.hidden = false;
      k.gifBtn.hidden = false;
      k.pngBtn.onclick = () => indirSeritPng(x, `panda-${kod}-${tohumTaban + i}.png`);
      k.gifBtn.onclick = () => indirGif(x, `panda-${kod}-${tohumTaban + i}.gif`);
      biten++;
      $('ilerleme').firstChild.style.width = (toplam() * 100).toFixed(1) + '%';
      if (biten === adet) {
        clearInterval(yorumZaman);
        const sn = ((performance.now() - t0) / 1000).toFixed(1).replace('.', ',');
        $('tuvalBaslik').textContent = `Kestik! ${ad} hazır`;
        bitir(`${YORUM_BITTI[kod]} (${sn} sn sürdü)`);
      }
    }

    // Yedek: Worker yoksa ana iş parçacığında adım adım
    if (!isciler.length) {
      const M = window.PandaVideoMotor;
      const tek = (i) => {
        if (benim !== oturum || i >= adet) return;
        const x = M.gurultu(N, tohumTaban + i);
        const ts = M.zamanCizelgesi(adim, shift);
        const vc = new Float32Array(N), x0 = new Float32Array(N);
        const sAdim = (s) => {
          if (benim !== oturum) return;
          if (s >= adim) {
            for (let j = 0; j < N; j++) x[j] = x[j] < -1 ? -1 : x[j] > 1 ? 1 : x[j];
            kartBitti(i, x);
            tek(i + 1);
            return;
          }
          const t = ts[s], dt = t - ts[s + 1];
          vc.set(yedekModel.forward(x, t, sinif));
          const vu = w !== 1 ? yedekModel.forward(x, t, cfg.n_cls) : null;
          for (let j = 0; j < N; j++) {
            const vel = vu ? vu[j] + w * (vc[j] - vu[j]) : vc[j];
            const est = x[j] - t * vel;
            x0[j] = est < -1 ? -1 : est > 1 ? 1 : est;
            x[j] -= dt * vel;
          }
          kartAdim(i, s, adim, x0.slice());
          setTimeout(() => sAdim(s + 1), 0);
        };
        sAdim(0);
      };
      tek(0);
      return;
    }

    // Hızlı yol: tek videoda CFG koşullu + koşulsuz geçişi 2 Worker'a paralel böl
    if (adet === 1 && isciler.length >= 2 && w !== 1) {
      const M = window.PandaVideoMotor;
      const x = M.gurultu(N, tohumTaban);
      const ts = M.zamanCizelgesi(adim, shift);
      const x0 = new Float32Array(N);
      const w0 = isciler[0], w1 = isciler[1];
      kartlar[0].durum.textContent = `adım 0/${adim} (2× paralel)`;
      const calisAdim = (s) => {
        if (benim !== oturum) return;
        if (s >= adim) {
          for (let j = 0; j < N; j++) x[j] = x[j] < -1 ? -1 : x[j] > 1 ? 1 : x[j];
          kartBitti(0, x);
          return;
        }
        const t = ts[s], dt = t - ts[s + 1], tag = `${benim}:${s}`;
        let vc = null, vu = null;
        const kontrol = () => {
          if (benim !== oturum || !vc || !vu) return;
          for (let j = 0; j < N; j++) {
            const vel = vu[j] + w * (vc[j] - vu[j]);
            const est = x[j] - t * vel;
            x0[j] = est < -1 ? -1 : est > 1 ? 1 : est;
            x[j] -= dt * vel;
          }
          kartAdim(0, s, adim, x0.slice());
          calisAdim(s + 1);
        };
        w0.onmessage = (e) => { if (e.data.tip === 'eval_ok' && e.data.tag === tag) { vc = e.data.v; kontrol(); } };
        w1.onmessage = (e) => { if (e.data.tip === 'eval_ok' && e.data.tag === tag) { vu = e.data.v; kontrol(); } };
        w0.postMessage({ tip: 'eval', tag, x, t, y: sinif });
        w1.postMessage({ tip: 'eval', tag, x, t, y: cfg.n_cls });
      };
      calisAdim(0);
      return;
    }

    // Çoklu video (veya tek Worker): her video bir Worker'da tam çalışır
    let siradaki = 0;
    function isVer(wk) {
      if (benim !== oturum || siradaki >= adet) return;
      const id = siradaki++;
      kartlar[id].durum.textContent = 'çekiliyor…';
      wk.onmessage = (e) => {
        const d = e.data;
        if (benim !== oturum) return;
        if (d.tip === 'adim') kartAdim(d.id, d.i, d.n, d.x);
        else if (d.tip === 'bitti') { kartBitti(d.id, d.x); isVer(wk); }
      };
      wk.postMessage({ tip: 'cek', id, sinif, adim, w, shift, seed: tohumTaban + id });
    }
    isciler.forEach(isVer);
  }

  btn.onclick = baslat;
  havuzKur();
})();
