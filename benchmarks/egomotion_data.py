"""
DİKEY 1 — İHA olay-kamerası: sentetik EGO-MOTION DVS üreteci (3.4-1).

DÜRÜST NOT: Bu GERÇEK dron verisi DEĞİL, kontrollü bir ego-motion VEKİLİdir. Amaç
mekanizma dumanı: "İHA uçarken tüm arka plan hareket eder → DVS milyonlarca gereksiz
olay üretir → ego-motion telafisiz SNN boğulur" hipotezini ÖLÇÜLEBİLİR kılmak.

Sahne modeli:
  * Arka plan (background): N_bg statik özellik-noktası (rastgele konum + polarite).
    Kamera ego-motion'u ile TÜM arka plan birlikte kayar (rigid global akış). Her t'de
    özellik i, p_i + kümülatif_shift_t konumunda bir olay üretir → arka plan olayları
    IMU ile TUTARLI hareket eder (statik maske ile iptal EDİLEMEZ; yalnız IMU-tahminli
    akışla iptal edilir — asıl mesele bu).
  * Hedef (target): bağımsız hareket eden TEK blob; hızı sınıfa özgü yön (8 yön).
    Ego-motion'dan FARKLI hareket eder → IMU-warp onu iptal ETMEZ (residual = hedef).

IMU izi: her adımın kamera piksel-kayması (dx_t, dy_t). Gözlenen IMU = gerçek kayma +
gauss gürültüsü (sensör gürültüsü/drift vekili). Ego-motion büyüklüğü arka plan olay
YOĞUNLUĞUNU değil, arka planın ne kadar SÜPÜRDÜĞÜNÜ kontrol eder (coğrafi karışma).

Çıktı (make_egomotion):
  X    : (N, T, C) ikili spike tensörü,  C = R*R*2  (dvs_data channel düzeni ile aynı)
  imu  : (N, T, 2) gözlenen kamera piksel-kayması (gürültülü)
  y    : (N,) hedef yön sınıfı (0..n_classes-1)

Kanal düzeni dvs_data.events_to_tensor ile AYNI: ch = (y*R + x)*2 + p. Böylece
spiking_ssm2 / ScaledSNN aynı n_in=C ile doğrudan çalışır (drop-in korunur).
"""
import numpy as np

F = np.float32


def _emit(frame, xs, ys, ps, R):
    """(xs,ys,ps) piksel-olaylarını (R,R,2) kareye yaz (sınır-içi olanlar)."""
    xi = np.round(xs).astype(np.int64)
    yi = np.round(ys).astype(np.int64)
    m = (xi >= 0) & (xi < R) & (yi >= 0) & (yi < R)
    frame[yi[m], xi[m], ps[m]] = 1.0


def _frame_to_channels(frame, R):
    """(R,R,2) → (C,) düz kanal, dvs_data düzeni ch=(y*R+x)*2+p."""
    return frame.reshape(R * R * 2)


def make_egomotion(n_per_class=40, n_classes=8, R=16, T=20,
                   n_bg=35, ego_speed=0.7, ego_rot=0.0, target_speed=0.5,
                   target_blob=1, imu_noise=0.15, ego_couple=False, seed=0):
    """Sentetik ego-motion DVS. Bkz. modül başlığı.

    ego_speed  : kare başına arka plan piksel-kayması büyüklüğü (0 → sabit kamera).
    target_speed: hedef blob hızı (piksel/kare); sınıf = hareket YÖNÜ.
    imu_noise  : gözlenen IMU'ya eklenen gauss sensör gürültüsü (piksel).
    ego_couple : hedef ego'ya BAĞLI mı?
        False (VARSAYILAN, ÇÖZÜLEBİLİR proxy): hedef sabit-grid'de (dünya-referanslı /
          gimbal-stabilize vekili); yalnız arka plan süpürülür. Ofset-başlangıç → kadraj-
          içi kalır. Toplam-okuma SSM'in ÇÖZEBİLDİĞİ (pozisyon ipucu var) rejim → temiz
          enerji A/B. Bastırma iptalsize karşı ölçülür.
        True (FAİTHFUL ama ZOR): ego TÜM sahneyi kaydırır (kamera-frame), toroidal wrap.
          Görünür hedef-hareketi = v+ego → yalnız IMU-telafisi ayrıştırır. AMA saf yön
          sınıfı toplam-okuma ile okunamaz (pozisyon ipucu wrap'le silinir) → SIRA-duyarlı
          okuma (6 ALIF+SSM hibrit) gerekir; toplam-SSM burada şansta. Dürüst sınır 3.6.
    """
    rng = np.random.default_rng(seed)
    C = R * R * 2
    N = n_per_class * n_classes
    X = np.zeros((N, T, C), dtype=F)
    IMU = np.zeros((N, T, 2), dtype=F)
    y = np.zeros(N, dtype=np.int64)
    cx0 = (R - 1) / 2.0

    k = 0
    for c in range(n_classes):
        tang = 2 * np.pi * c / n_classes            # hedef DÜNYA-yönü (sınıf)
        tvx, tvy = target_speed * np.cos(tang), target_speed * np.sin(tang)
        for _ in range(n_per_class):
            bp = rng.integers(0, 2, n_bg)
            eang = rng.uniform(0, 2 * np.pi)
            evx, evy = ego_speed * np.cos(eang), ego_speed * np.sin(eang)
            if ego_couple:                           # faithful: toroidal, wrap
                bx = rng.uniform(0, R, n_bg); by = rng.uniform(0, R, n_bg)
                tx = rng.uniform(0, R); ty = rng.uniform(0, R)
            else:                                    # decoupled: geniş bg + ofset hedef
                bx = rng.uniform(-R * 0.3, R * 1.3, n_bg)
                by = rng.uniform(-R * 0.3, R * 1.3, n_bg)
                tx = cx0 - 0.5 * tvx * T + rng.uniform(-2, 2)
                ty = cx0 - 0.5 * tvy * T + rng.uniform(-2, 2)
            sx = sy = 0.0
            for t in range(T):
                frame = np.zeros((R, R, 2), dtype=F)
                dx = evx + rng.normal(0, 0.05)
                dy = evy + rng.normal(0, 0.05)
                sx += dx; sy += dy
                if ego_couple:
                    rx = np.mod(bx + sx, R); ry = np.mod(by + sy, R)
                    txx = np.mod(tx + tvx * t + sx, R)
                    tyy = np.mod(ty + tvy * t + sy, R)
                    wrap = R
                else:
                    rx = bx + sx; ry = by + sy         # arka plan süpürülür
                    txx = tx + tvx * t; tyy = ty + tvy * t   # hedef ego'suz
                    wrap = None
                _emit(frame, rx, ry, bp, R)
                for oxx in range(-target_blob, target_blob + 1):
                    for oyy in range(-target_blob, target_blob + 1):
                        ax = np.array([txx + oxx, txx + oxx])
                        ay = np.array([tyy + oyy, tyy + oyy])
                        if wrap:
                            ax = np.mod(ax, wrap); ay = np.mod(ay, wrap)
                        _emit(frame, ax, ay, np.array([0, 1]), R)
                X[k, t] = _frame_to_channels(frame, R)
                IMU[k, t, 0] = dx + rng.normal(0, imu_noise)
                IMU[k, t, 1] = dy + rng.normal(0, imu_noise)
            y[k] = c
            k += 1
    perm = rng.permutation(N)
    return X[perm], IMU[perm], y[perm]


def imu_inhibit(X, IMU, R=16, eta=1.0):
    """3.4-3 · IMU-koşullu TAHMİNE-DAYALI BASTIRMA (Dale-uyumlu inhibisyon).

    Tahmin: t anındaki arka plan ≈ (t-1 karesinin IMU-kaymasıyla warp'ı). IMU çeviri
    kaymasını (dx,dy) bilir → önceki kareyi bu kadar kaydırıp "ego ile açıklanan"
    olayları çıkarır. Bağımsız-hareket eden hedef IMU-warp ile eşleşmez → residual.

    E_masked_t = relu(E_t - eta * warp(E_{t-1}, imu_shift_t))

    SADECE IMU + geçmiş olayları kullanır (hedef etiketi DEĞİL) — meşru ön-işlem.
    Dale: çıkarım (negatif akım) = inhibitör; NeuronPool.is_inhibitory ruhu.
    Drop-in KORUNUR: bu SSM'in ÖNÜNDE bir maske; grow/run/features/prune arayüzü
    değişmez.

    Döndürür: X_masked (N,T,C) — aynı şekil, aynı kanal düzeni.
    """
    N, T, C = X.shape
    Xf = X.reshape(N, T, R, R, 2)
    out = np.empty_like(Xf)
    out[:, 0] = Xf[:, 0]                              # t=0: iptal yok (önceki yok)
    for t in range(1, T):
        prev = Xf[:, t - 1]                          # (N,R,R,2)
        # örnek-başına IMU tam-piksel kayma (yuvarlanmış)
        dx = np.round(IMU[:, t, 0]).astype(np.int64)
        dy = np.round(IMU[:, t, 1]).astype(np.int64)
        pred = _shift_batch(prev, dx, dy)            # warp(E_{t-1}, shift)
        out[:, t] = np.maximum(Xf[:, t] - eta * pred, 0.0)
    return out.reshape(N, T, C).astype(F)


def _shift_batch(frames, dx, dy):
    """Örnek-başına TOROIDAL (wrap) tam-piksel kayma; sahnenin mod-R wrap'iyle uyumlu.
    np.roll: out[y,x] = frames[y-sy, x-sx] → özellik +(sy,sx) kaymış görünür (=+ego)."""
    N = frames.shape[0]
    out = np.empty_like(frames)
    for i in range(N):
        out[i] = np.roll(frames[i], (int(dy[i]), int(dx[i])), axis=(0, 1))
    return out


if __name__ == "__main__":
    # self-test: üret, iptal-öncesi/sonrası olay sayımı
    R, T = 16, 20
    X, IMU, y = make_egomotion(n_per_class=6, n_classes=8, R=R, T=T, seed=0)
    Xm = imu_inhibit(X, IMU, R=R, eta=1.0)
    ev_raw = X.sum() / len(X)
    ev_inh = Xm.sum() / len(X)
    print(f"sentetik ego-motion DVS: X={X.shape} C={R*R*2} sınıf={sorted(set(y.tolist()))}")
    print(f"olay/örnek  ham={ev_raw:.0f}  iptalli={ev_inh:.0f}  "
          f"bastırma={100*(1-ev_inh/ev_raw):.1f}%")
    print(f"IMU izi şekli={IMU.shape}  ort |kayma|={np.abs(IMU).mean():.2f} piksel")
