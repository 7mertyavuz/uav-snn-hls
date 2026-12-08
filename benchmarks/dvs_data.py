"""
DVS128Gesture yükleyici — event-vision arena (arena pivotu; SHD e-prop tavanı sonrası).

Soru (BENCHMARKS T7): e-prop'un gerçek SHD'deki ~0.30 tavanı SHD'ye mi özgü (ince
konuşma-zamanlaması + konuşmacı-holdout) yoksa genel bir sınır mı? DVS128Gesture jest
tanıma — kaba uzamsal-zamansal, konuşmacı-genelleme tuzağı yok — bunu ayırt eder.

DVSGesture (IBM): 11 jest sınıfı, 128×128×2 (polarite) event kamera, ~1176 train /
288 test örnek. tonic figshare'den indirir (KULLANICI makinesinde; sandbox ağı engelli).
Her örnek: yapısal event dizisi (x, y, p, t) — t mikrosaniye.

Ham 128×128×2 = 32768 kanal SNN için çok büyük → UZAMSAL DOWNSAMPLE şart:
  ds=4 → 32×32×2 = 2048 kanal (varsayılan)
  ds=8 → 16×16×2 = 512 kanal (SHD ölçeğine yakın, hızlı)
Zaman: örnek süresini nb_steps bine böl (SHD'deki gibi ikili spike tensörü).
Çıktı: (N, nb_steps, C), C=(128/ds)²·2. ScaledSNN(n_in=C, n_out=11) doğrudan çalışır.

İndirme (GPU makinende):  python dvs_data.py download
Test:                     python dvs_data.py            # sentetik pipeline testi
"""
import os

import _console_utf8  # noqa: F401  (cp1254 konsol UTF-8 guard)
import numpy as np

F = np.float32
DVS_DIR = os.environ.get("DVS_DIR",
                         os.path.join(os.path.dirname(__file__), "..", "data"))
SENSOR = 128
N_CLASSES = 11


def events_to_tensor(events, nb_steps, ds, sensor=SENSOR):
    """Yapısal event dizisi (x,y,p,t) → (nb_steps, C) ikili spike tensörü.
    Uzamsal ds ile küçültülür; kanal = (y'·W + x')·2 + p. Zaman örnek-içi normalize."""
    W = sensor // ds
    C = W * W * 2
    out = np.zeros((nb_steps, C), dtype=F)
    if len(events) == 0:
        return out
    x = (np.asarray(events["x"]) // ds).astype(np.int64)
    y = (np.asarray(events["y"]) // ds).astype(np.int64)
    p = np.asarray(events["p"]).astype(np.int64)
    t = np.asarray(events["t"]).astype(np.float64)
    np.clip(x, 0, W - 1, out=x); np.clip(y, 0, W - 1, out=y)
    np.clip(p, 0, 1, out=p)
    t0, t1 = t.min(), t.max()
    span = max(t1 - t0, 1.0)
    tb = np.floor((t - t0) / span * nb_steps).astype(np.int64)
    np.clip(tb, 0, nb_steps - 1, out=tb)
    ch = (y * W + x) * 2 + p
    out[tb, ch] = 1.0
    return out


MANUAL = (
    "DVSGesture elle indir (figshare urllib'i 403'lüyor):\n"
    "  train: https://figshare.com/ndownloader/files/38022171  (ibmGestureTrain.tar.gz)\n"
    "  test : https://figshare.com/ndownloader/files/38020584  (ibmGestureTest.tar.gz)\n"
    "Her ikisini <data>/DVSGesture/ altına ÇIKAR → şu yapı oluşsun:\n"
    "  <data>/DVSGesture/ibmGestureTrain/<userXX_...>/<label>.npy\n"
    "  <data>/DVSGesture/ibmGestureTest/<userXX_...>/<label>.npy\n"
    "Sonra loader tonic'e gerek kalmadan doğrudan okur.")


def _install_ua():
    """figshare tarayıcı-dışı UA'yı 403'lüyor → global opener'a tarayıcı UA ekle."""
    import urllib.request
    op = urllib.request.build_opener()
    op.addheaders = [("User-Agent",
                      "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36")]
    urllib.request.install_opener(op)


def _extracted_samples(d, train):
    """Çıkarılmış DVSGesture'ı doğrudan tara (tonic'e gerek yok).
    Döndürür: [(npy_yolu, etiket)] ya da None (yoksa)."""
    folder = "ibmGestureTrain" if train else "ibmGestureTest"
    base = os.path.join(d, "DVSGesture", folder)
    if not os.path.isdir(base):
        return None
    out = []
    for root, _, files in os.walk(base):
        for f in files:
            if f.endswith(".npy"):
                out.append((os.path.join(root, f), int(f[:-4])))
    return out or None


def _npy_to_tensor(path, nb_steps, ds):
    """Bir .npy (N×4: [x,y,p,t]) → (nb_steps, C) tensör. Zaman örnek-içi normalize
    edildiği için ms/us fark etmez."""
    arr = np.load(path)
    ev = {"x": arr[:, 0], "y": arr[:, 1], "p": arr[:, 2], "t": arr[:, 3]}
    return events_to_tensor(ev, nb_steps, ds)


def download_dvs_via_tonic(save_to=None):
    """tonic ile indir (tarayıcı UA yamalı). figshare yine 403 verirse elle indir."""
    _install_ua()
    import tonic
    d = save_to or DVS_DIR
    os.makedirs(d, exist_ok=True)
    tonic.datasets.DVSGesture(save_to=d, train=True)
    tonic.datasets.DVSGesture(save_to=d, train=False)
    return d


def load_dvs(nb_steps=100, ds=4, limit=None, dir=None, download=True):
    """DVSGesture train+test → (Xtr,ytr,Xte,yte), X: (N,nb_steps,C) ikili spike.
    Çıkarılmış .npy'leri DOĞRUDAN okur (tonic'e gerek yok); yoksa tonic ile indirmeyi
    dener (UA yamalı), o da olmazsa elle-indirme talimatı verir.

    DVS_DIR tuzağı: modül-seviyesi `DVS_DIR` import ANINDA okunur → bir çağıran
    `os.environ["DVS_DIR"]=...` yapıp SONRA `from dvs_data import load_dvs` ederse
    bu değer dondurulmuş olur. Burada env ÇAĞRI-ZAMANINDA yeniden okunur (dir=None
    ise) → import sırası önemsiz hale gelir."""
    d = dir if dir is not None else os.environ.get("DVS_DIR", DVS_DIR)
    W = SENSOR // ds

    def build(train):
        samples = _extracted_samples(d, train)
        if samples is None and download:
            print(f"DVSGesture bulunamadı → tonic ile indiriliyor ({d}/DVSGesture/; "
                  f"~2GB)...", flush=True)
            try:
                download_dvs_via_tonic(d)
            except Exception as e:
                raise RuntimeError(f"tonic indiremedi ({e}).\n" + MANUAL) from None
            samples = _extracted_samples(d, train)
        if samples is None:
            raise FileNotFoundError(MANUAL)
        if limit is not None:
            samples = samples[:limit]
        X = np.zeros((len(samples), nb_steps, W * W * 2), dtype=F)
        y = np.zeros(len(samples), dtype=np.int64)
        for i, (p, lab) in enumerate(samples):
            X[i] = _npy_to_tensor(p, nb_steps, ds)
            y[i] = lab
        return X, y

    Xtr, ytr = build(True)
    Xte, yte = build(False)
    print(f"GERÇEK DVS: train={len(Xtr)} test={len(Xte)} T={nb_steps} "
          f"kanal={W*W*2} dir={d}", flush=True)
    return Xtr, ytr, Xte, yte


# ---------------------------------------------------------------- sentetik DVS
def make_synthetic_dvs(n_per_class=20, n_classes=N_CLASSES, ds=4, seed=0):
    """Pipeline testi için sentetik 'jest' event dizileri (x,y,p,t) listesi + etiket.
    Her sınıf: 128×128 düzleminde farklı yönde hareket eden bir spike-bulutu (jest
    vekili). events_to_tensor ile gerçek loader yolunu test eder."""
    rng = np.random.default_rng(seed)
    dt = np.dtype([("x", np.int16), ("y", np.int16), ("p", bool), ("t", np.int64)])
    samples, labels = [], []
    for c in range(n_classes):
        ang = 2 * np.pi * c / n_classes           # sınıfa özgü hareket yönü
        dx, dy = np.cos(ang), np.sin(ang)
        for _ in range(n_per_class):
            n_ev = 800
            ts = np.sort(rng.integers(0, 1_000_000, n_ev))
            frac = ts / 1e6
            cx = 64 + 40 * dx * (frac - 0.5) + rng.normal(0, 6, n_ev)
            cy = 64 + 40 * dy * (frac - 0.5) + rng.normal(0, 6, n_ev)
            xs = np.clip(cx, 0, 127).astype(np.int16)
            ys = np.clip(cy, 0, 127).astype(np.int16)
            ps = rng.integers(0, 2, n_ev).astype(bool)
            ev = np.empty(n_ev, dtype=dt)
            ev["x"], ev["y"], ev["p"], ev["t"] = xs, ys, ps, ts
            samples.append(ev); labels.append(c)
    idx = rng.permutation(len(labels))
    return [samples[i] for i in idx], np.asarray(labels, np.int64)[idx]


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "download":
        print(f"tonic ile DVSGesture indiriliyor → {DVS_DIR}/DVSGesture/ ...")
        download_dvs_via_tonic()
        print("Bitti. Artık: python train_dvs_gpu.py")
        sys.exit(0)
    # self-test: sentetik jestler → tensör
    ds = 4
    evs, ys = make_synthetic_dvs(n_per_class=8, ds=ds)
    X = np.stack([events_to_tensor(e, 100, ds) for e in evs])
    W = SENSOR // ds
    print(f"sentetik DVS: X={X.shape} (C={W*W*2}) sınıflar={sorted(set(ys.tolist()))}")
    print(f"ort spike/örnek={X.sum()/len(X):.0f}  "
          f"aktif-adım oranı={((X.sum(2)>0).mean()):.3f}")
