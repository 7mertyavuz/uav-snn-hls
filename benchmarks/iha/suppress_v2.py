"""
DİKEY 1 · T-C1 — IMU-koşullu bastırma v2 (doğruluğu bozmayan bastırma arayışı).

NEDEN: v1 (`egomotion_data.imu_inhibit`) olayları %52-54 kesiyor AMA doğruluğu
0.836 → 0.45'e düşürüyor (1 tohum şansa çöküyor). Bu dosya kök-nedeni ölçülebilir
kılar ve iki SOMUT tahmin-hatasını düzeltir.

v1'in mekanizması:
    E_masked_t = relu(E_t − eta · warp_round_wrap(E_{t−1}, imu_t))

v1'de tespit edilen İKİ HATA (üreteci `egomotion_data.make_egomotion` okuyarak):

  H1 · TAM-SAYI YUVARLAMA. Ego kayması kesirlidir (ego_speed=1.1 → adım başına
       ~1.1 px, yön açısına göre 0.3/0.7/1.04... gibi). v1 `np.round(imu)` ile
       tam-sayıya yuvarlar → tahmin 0.5 px'e kadar kayar. Kayan tahmin (a) gerçek
       arka planı bastıramaz (sızıntı), (b) komşu pikseldeki HEDEF olayını basar.
       DÜZELTME: çift-doğrusal (bilinear) alt-piksel warp.

  H2 · TOROİDAL SARMA. v1 `np.roll` kullanır, yani kadrajın sağından çıkanı soldan
       geri sokar. Ama decoupled sahnede arka plan SARMAZ, kadraj dışına çıkar
       (`bx = uniform(-0.3R, 1.3R)`, mod YOK). Dolayısıyla `roll` karşı kenarda
       HAYALET tahmin üretir ve oradaki gerçek hedef olaylarını siler.
       DÜZELTME: sıfır-dolgulu kaydırma (wrap=False). ego_couple=True sahnesi
       gerçekten toroidaldir → orada wrap=True doğru kalır (parametre bırakıldı).

İKİLİ ÇIKTIYI KORUYAN KNOB: girdi ikili {0,1} olduğundan v1'in `eta` katsayısı
işe yaramaz (relu(1 − eta) > 0 her eta<1 için → hiçbir şey bastırılmaz, eta=1'de
hepsi bastırılır; ikili girdide `eta` AÇIK/KAPALI anahtarıdır, kadran değildir).
v2 bunun yerine EŞİK `tau` kullanır:

    pred_t = warp_bilinear(E_{t−1}, imu_t)        ∈ [0,1]  (yumuşak tahmin kütlesi)
    E_masked_t = E_t · [ pred_t < tau ]           ∈ {0,1}  (ÇIKTI İKİLİ KALIR)

  tau ↓ (→0)  : "en ufak tahmin kütlesi bile varsa bas"  → agresif, çok olay keser
  tau ↑ (→1)  : "yalnız tam-isabetli tahmini bas"        → muhafazakâr, az keser
  tau bir ÇALIŞMA NOKTASI kadranıdır → olay↓ / doğruluk ödünleşim EĞRİSİNİ verir.

Çıktının ikili kalması ENERJİ MUHASEBESİ için şarttır: input-SynOps = olay sayısı.
Kesirli (graded) çıktı üreten bir bastırma `X.sum()`'ı düşürür ama SIFIR-OLMAYAN
girdi sayısını düşürmez → enerji kazancı SAHTE olur. Bu tuzağa düşülmedi;
`events_per_sample` burada sıfır-olmayan SAYISIdır (ikili çıktıda sum ile aynıdır).

ADİL KIYAS · SÜRÜŞ EŞLEME (drive matching). Ölçülen gerçek: ağın bir minimum girdi
sürüşü eşiği var (gain × olay ≈ 1000). ego-raw gain=1.0'da (sürüş 516) ŞANSTA
(0.125), gain=2.0'da (sürüş 1032) 0.835. v1'in 0.836→0.45 düşüşü bu yüzden
BİLGİ kaybı değil, kısmen ÖLÇEK artefaktıdır: raw 1032 sürüşte, inhib 496 sürüşte
kıyaslanmış — yanlış çalışma noktasında haksız kıyas. v2 ÖN-KAYITLI tek kural
uygular (varyant başına ayar YOK, kiraz-toplama YOK):

    gain_varyant = gain_temel × (olay_temel / olay_varyant)

Bu kural temeli DEĞİŞTİRMEZ (oran 1.0 → gain aynı kalır), yani kendi-tutarlıdır.

ÇEKİRDEĞE DOKUNMAZ: `egomotion_data.py` ve `spiking_ssm2` import edilir, DEĞİŞTİRİLMEZ.
Bastırma SSM'in ÖNÜNDE ayrı ön-işlemdir (v1 ile aynı konum).

DÜRÜST SINIR (3.6): sentetik vekil. Gerçek DVS+IMU kaydı DEĞİL.
"""
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__)))))
import nowa_env as _nowa_env  # noqa: F401,E402

import os  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

F = np.float32


# --------------------------------------------------------------------------
# kaydırma çekirdekleri
# --------------------------------------------------------------------------
def _gather(frames, dx, dy, wrap):
    """(N,R,R,2) kareleri örnek-başına TAM-SAYI kaydır: out[y+dy, x+dx] = in[y, x].

    Toplama (gather) biçimi: out[i,y,x] = in[i, y−dy_i, x−dx_i].
    wrap=False → kadraj dışı SIFIR (decoupled sahnenin fiziği: arka plan kadrajdan
    çıkar, geri gelmez). wrap=True → toroidal (ego_couple=True sahnesinin fiziği).

    Tamamen vektörel: örnek-başına Python döngüsü YOK (v1'in `np.roll` döngüsü
    N·T·4 kez çağrılıyordu; bilinear warp'ta bu tek başına dakikalar sürüyordu).
    """
    N, R = frames.shape[0], frames.shape[1]
    ar = np.arange(R)
    ys = ar[None, :] - np.asarray(dy, np.int64)[:, None]   # (N,R)
    xs = ar[None, :] - np.asarray(dx, np.int64)[:, None]   # (N,R)
    if wrap:
        ys, xs = np.mod(ys, R), np.mod(xs, R)
        ok = None
    else:
        vy, vx = (ys >= 0) & (ys < R), (xs >= 0) & (xs < R)
        ys, xs = np.clip(ys, 0, R - 1), np.clip(xs, 0, R - 1)
        ok = (vy[:, :, None] & vx[:, None, :])[..., None]  # (N,R,R,1)
    out = frames[np.arange(N)[:, None, None], ys[:, :, None], xs[:, None, :]]
    return out if ok is None else out * ok


def _shift_int_nowrap(frames, dx, dy):
    """SIFIR-dolgulu tam-sayı kaydırma (sarma YOK)."""
    return _gather(frames, dx, dy, wrap=False)


def _shift_int_wrap(frames, dx, dy):
    """TOROİDAL tam-sayı kaydırma (ego_couple=True fiziği)."""
    return _gather(frames, dx, dy, wrap=True)


def warp_bilinear(frames, dx, dy, wrap=False):
    """ALT-PİKSEL (çift-doğrusal) warp → yumuşak tahmin kütlesi ∈ [0,1].

    Kesirli kayma (fx + rx) dört tam-sayı kaydırmanın ağırlıklı toplamıdır:
        pred = (1-rx)(1-ry)·S(fx,   fy  ) + rx(1-ry)·S(fx+1, fy  )
             + (1-rx)ry   ·S(fx,   fy+1) + rx·ry   ·S(fx+1, fy+1)
    Ağırlıklar toplamı 1'dir → kütle korunur (kadraj dışı kayıp hariç).
    """
    shift = _shift_int_wrap if wrap else _shift_int_nowrap
    fx = np.floor(dx).astype(np.int64)
    fy = np.floor(dy).astype(np.int64)
    rx = (dx - fx).astype(np.float32)[:, None, None, None]
    ry = (dy - fy).astype(np.float32)[:, None, None, None]
    p00 = shift(frames, fx, fy)
    p10 = shift(frames, fx + 1, fy)
    p01 = shift(frames, fx, fy + 1)
    p11 = shift(frames, fx + 1, fy + 1)
    return ((1 - rx) * (1 - ry) * p00 + rx * (1 - ry) * p10
            + (1 - rx) * ry * p01 + rx * ry * p11)


def _dilate3(pred):
    """(N,R,R,2) tahmin kütlesini 3×3 komşulukta MAKS ile genişlet (tolerans)."""
    out = pred.copy()
    for sy in (-1, 0, 1):
        for sx in (-1, 0, 1):
            if sx == 0 and sy == 0:
                continue
            out = np.maximum(out, np.roll(np.roll(pred, sy, axis=1), sx, axis=2))
    return out


# --------------------------------------------------------------------------
# bastırıcılar
# --------------------------------------------------------------------------
def suppress_v2(X, IMU, R=16, tau=0.5, wrap=False, bilinear=True, dilate=False):
    """v2 bastırma — çıktı İKİLİ kalır.

        pred_t = warp(E_{t−1}, imu_t);   E_masked_t = E_t · [pred_t < tau]

    tau: eşik (↓ agresif, ↑ muhafazakâr). bilinear=False → v1'in tam-sayı warp'ı
    (H1 ablasyonu). wrap=True → v1'in toroidal kaydırması (H2 ablasyonu).
    """
    N, T, C = X.shape
    Xf = X.reshape(N, T, R, R, 2)
    out = np.empty_like(Xf)
    out[:, 0] = Xf[:, 0]                       # t=0: geçmiş yok → iptal yok
    for t in range(1, T):
        prev = Xf[:, t - 1]
        dx, dy = IMU[:, t, 0], IMU[:, t, 1]
        if bilinear:
            pred = warp_bilinear(prev, dx, dy, wrap=wrap)
        else:
            rdx = np.round(dx).astype(np.int64)
            rdy = np.round(dy).astype(np.int64)
            pred = (_shift_int_wrap if wrap else _shift_int_nowrap)(prev, rdx, rdy)
        if dilate:
            pred = _dilate3(pred)
        out[:, t] = Xf[:, t] * (pred < tau)
    return out.reshape(N, T, C).astype(F)


def suppress_stochastic(X, IMU, R=16, p=1.0, tau=0.5, seed=0, **kw):
    """Tahmin edilen olayı p olasılıkla bas (donanımda LFSR ile bedava).

    tau sürekli bir kadran veremediğinde (ikili tahmin) çalışma noktası kadranı.
    """
    rng = np.random.default_rng(seed)
    Xs = suppress_v2(X, IMU, R=R, tau=tau, **kw)
    removed = (X > 0) & (Xs == 0)              # bastırmanın sildiği olaylar
    keep = rng.random(X.shape) >= p            # bir kısmını GERİ ver
    return np.where(removed & keep, X, Xs).astype(F)


# --------------------------------------------------------------------------
# metrikler
# --------------------------------------------------------------------------
def events_per_sample(X):
    """Örnek başına SIFIR-OLMAYAN girdi sayısı = input-SynOps tabanı."""
    return float((X > 0).sum()) / len(X)


def matched_gain(base_gain, ev_base, ev_variant):
    """ÖN-KAYITLI sürüş-eşleme kuralı: gain × olay sabit tutulur."""
    return float(base_gain) * float(ev_base) / max(float(ev_variant), 1e-9)
