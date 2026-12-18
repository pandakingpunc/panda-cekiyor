# Panda Çekiyor

**Dünyanın en aptal video üretim modeli.** [Panda doğuyor](https://github.com/pandakingpunc/panda-doguyor) ve [Panda Çiziyor](https://github.com/pandakingpunc/panda-ciziyor)'un kardeşi:
Panda konuşmayı öğrendi, çizmeyi öğrendi, şimdi de yönetmenliğe soyundu. Oscar beklemiyoruz.

👉 **Dene:** https://pandakingpunc.github.io/panda-cekiyor/ (ya da `index.html`'i indirip çift tıkla, internet gerekmez)

10 sahneden birini seç (roket, UFO, yanardağ, havai fişek, gemi, araba, top, kedi, şimşek, panda); Panda saf gürültüden başlayıp adım adım temizleyerek **12 karelik, 24×24 piksellik** bir “film” çeksin. Çekerken tüm 12 karenin canlı olarak gürültüden sahneye dönüşmesini izleyebilir, film şeridinden tek tek karelere tıklayabilir ve paylaşılabilir **`.gif`** olarak indirebilirsin.

| UFO | Disko Panda | Yanardağ | Roket | Bukalemun Top |
| :---: | :---: | :---: | :---: | :---: |
| ![UFO](docs/demo-ufo.gif) | ![Panda](docs/demo-panda.gif) | ![Yanardağ](docs/demo-yanardag.gif) | ![Roket](docs/demo-roket.gif) | ![Top](docs/demo-top.gif) |

> *Yukarıdaki 5 GIF, 20.000 adım eğitilmiş modelden varsayılan ayarlarla (`12` Euler adımı, `w=3,5`, `seed=77`) ham olarak üretildi.*

![20.000 adım sonunda her satır bir sahne: roket, UFO, yanardağ, havai fişek, gemi, araba, top, kedi, şimşek, panda](docs/ornek-20000.png)

### Gürültü nasıl inek kaçıran UFO oldu

Aynı başlangıç gürültüsüyle, eğitimin farklı anlarında (300, 1.000, 2.000, 5.000, 10.000 ve 20.000. adım) Panda'dan istenen UFO sahnesi.

![UFO sahnesinin eğitim boyunca gelişimi](docs/gelisim-ufo.png)

Diğerleri: [roket](docs/gelisim-roket.png) · [panda](docs/gelisim-panda.png) · [eğitim verisinden 10 örnek](docs/veri-ornek.png).

### Neden top sekerken renk değiştiriyor?

Hile ya da yapay efekt değil: mimaride **dikkat (attention) katmanı yok**. Zaman ekseninde yalnızca `k=3` çekirdekli yerel 1D evrişimler var. Yani Panda'nın kısa süreli hafızası yaklaşık birkaç kare; bu yüzden bazen:

- Araba gündüz sarı çıkıp 12. karede gece turuncuya dönüyor,
- Gemi yolda giderken yeşilden kırmızıya boyanıyor,
- Top her sektiğinde bukalemun gibi pembe → yeşil → sarıya geçiyor,
- Roket erken adımlarda (5.000) kendini klonlayıp ikinci bir roket fırlatıyordu.

## Sonuçlar

- **Eğitim:** 20.000 adım, batch 64, RTX 4060'ta **32,6 dakika** (~10,2 adım/sn). Son 10 kaydın ortalama kaybı **~0,064** (ilk 100 adımda `1,336`).
- **Tarayıcı:** tek dosya `index.html` **3,53 MB** (`3.535.333` bayt, ağırlıklar float16 base64 gömülü). Bir ileri geçiş Node/JS'de **~317 ms**. Tek video çekerken koşullu ve koşulsuz (CFG) geçişler **2 Web Worker'da paralel** çalışır; masaüstünde 12 adım **~4,3 sn**, 8 adım **~2,8 sn**.
- **Doğruluk:** JS motorunun çıktısı PyTorch ile karşılaştırıldı (`dev/parity.mjs`, en büyük fark **3,76·10⁻⁶**).

## Ne var içinde

- **Model:** sınıf koşullu minik bir **(2+1)D Video U-Net** (Rectified Flow / Flow Matching). Her artık blokta kare başına 2D evrişim + zaman ekseninde sıfır-başlatmalı 1D evrişim (`k=3`), GroupNorm(8) + SiLU, öğrenilmiş kare konum gömmesi (`pos`), sinüzoidal zaman gömmesi, 10 sınıf + CFG için 1 boş sınıf. Kanallar `16/48/96`, **1.304.579 parametre** (float16'da ~2,61 MB).
- **Veri:** gerçek kamera görüntüsü **değildir**. `dataset.py` ile GPU'da sıfırdan üretilen **100.000 renkli prosedürel mini klip** (10 sahne × 10.000 klip, her biri `12` kare `24×24`, eğitimde %50 yatay aynalama ile 200.000 varyasyon).
- **Eğitim:** `%85` logit-normal + `%15` üniform zaman örneklemesi, hız (`ε - x₀`) tahmini, AdamW (kosinüs düşüş, `lr=5e-4`), bf16, EMA (`0,9995`), `p_uncond=0,12`.
- **Örnekleme:** Rectified Flow Euler (`8/12/16/24` adım, `shift=1,5`) + classifier-free guidance (“İnat” kaydırıcısı).
- **Tarayıcı:** hazır kütüphane yok. `(2+1)D` U-Net ve Euler döngüsü (`web/engine.js`) ile median-cut 256 renk + LZW **GIF89a kodlayıcı** (`web/gif.js`) düz JavaScript ile yazıldı.

## Kurulum (Windows)

Python 3.10–3.12 ve NVIDIA ekran kartı (CUDA) önerilir.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install numpy pillow
```

## Veri üretimi ve eğitim

100.000 klibi üret (`data/clips.pt`, ~2,07 GB, RTX 4060'ta ~28 sn):

```powershell
.\.venv\Scripts\python.exe dataset.py --n 10000 --F 12 --H 24 --seed 42
```

Kısa duman testi:

```powershell
.\.venv\Scripts\python.exe train.py --steps 300 --lr 6e-4 --warmup 50 --out runs/smoke --grid 300 --ckpt 300
```

Tam eğitim (`--resume` ile kaldığı yerden devam eder):

```powershell
.\.venv\Scripts\python.exe train.py --steps 20000 --bs 64 --lr 5e-4 --warmup 800 --out runs/final --grid 1000 --ckpt 2000 --benchmark
```

## Komut satırından çekim

Eğitilmiş model repoda: `model/panda-cekiyor-20000.pt` (EMA ağırlıkları, ~5,0 MB).

```powershell
.\.venv\Scripts\python.exe sample.py --class ufo --n 4
.\.venv\Scripts\python.exe sample.py --class hepsi --n 1 --steps 12 --w 3.5 --seed 77
```

Sınıflar: `roket, ufo, yanardag, havai, gemi, araba, top, kedi, simsek, panda` (veya `hepsi`). Çıktılar (PNG şerit + GIF) `cekilenler/` klasörüne gider.

## Tarayıcı sayfasını yeniden üretmek

Node 18+ yeter, `npm install` yok.

```powershell
.\.venv\Scripts\python.exe export.py model/panda-cekiyor-20000.pt
node dev/parity.mjs
node build.mjs
```

## Dosyalar

| Dosya | Ne yapar |
| --- | --- |
| `dataset.py` | 10 sahne için GPU/CPU vektörize prosedürel video üreteci |
| `model.py` | `(2+1)D` Video U-Net ve Rectified Flow Euler örnekleyici |
| `train.py` | eğitim (duman testi, ara kayıt, film şeridi, `--resume`) |
| `sample.py` | Türkçe sınıf adlarıyla GIF ve PNG şerit üretimi |
| `export.py` | ağırlıkları tarayıcı için dışa aktarma + eşlik testi verisi |
| `web/engine.js` | `(2+1)D` U-Net'in saf JavaScript karşılığı |
| `web/gif.js` | sıfır kütüphaneli GIF89a kodlayıcı (median-cut + LZW) |
| `web/app.js`, `web/template.html`, `web/style.css` | arayüz ve 2 Worker paralel CFG oynatıcı |
| `build.mjs` | tek dosya `index.html` üretir |
| `model/panda-cekiyor-20000.pt` | eğitilmiş model (PyTorch EMA) |
| `web/weights/panda-cekiyor.bin` + `.json` | aynı model, tarayıcı için düz float32 |
| `dev/parity.mjs`, `dev/gelisim.py` | JS–PyTorch eşlik testi, eğitim gelişim görseli |

## Lisans

**MIT License** ([`LICENSE`](LICENSE)). Kod, eğitilmiş model ağırlıkları (`model/panda-cekiyor-20000.pt`, `web/weights/`, `index.html` içindeki gömülü ağırlıklar) ve `dataset.py` ile üretilen prosedürel veri seti dahil tamamı MIT lisansıyla yayınlanmıştır. Telif: Mustafa Karatüm (2026).
