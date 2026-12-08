"""
SHD-stand-in zamansal spike görevi (C1).

Gerçek Heidelberg Spiking Digits (SHD, zenkelab.org) bu ortamdan İNDİRİLEMEDİ
(sandbox'ta DNS/dış-ağ yok). Onun yerine SHD'nin ÇEKİRDEK zorluğunu izole eden
sentetik bir görev: sınıf yalnız ZAMANSAL yapıda kodlu, kanal-marjinali sınıflar
arası ~özdeş => zaman-toplamı (oran) sınıflandırıcı şansa yakın kalır, zamansal
entegre eden SNN çözebilir. Bu, "SNN gereksiz mi?" itirazına doğrudan yanıt:
SNN'in statik-görüntüde (MNIST) olmayan doğal avantajını gösterir.

Görev — döngüsel faz süpürmesi: t anında aktif kanal ≈ (start_c + t·step) mod n_ch.
step·T ≈ n_ch olduğundan her kanal örnek başına ~bir kez ateşler => zaman-toplamı
büyük ölçüde sınıf-bağımsız. Sınıf = başlangıç fazı (start_c kovası); ayırt edici
bilgi tamamen "hangi kanal NE ZAMAN" zamanlamasında.

────────────────────────────────────────────────────────────────────────────────
F1.3 — `make_temporal_bind`: AYIRT EDİCİ varyant (2026-07-25)
────────────────────────────────────────────────────────────────────────────────
Yukarıdaki `make_temporal` bir YETENEK kanıtı değil, sağlık kontrolüdür: tam
koşumda düz **lineer** sınıflandırıcı da 1.000 yapıyor (bkz. `docs/EVIDENCE.md`
§C1). "SNN gerekli" iddiası bu yüzden geri çekildi.

`make_temporal_bind` görevi lineer olarak çözülemez hale getirir — ve bunu
tasarım gereği, ampirik olarak değil:

  * Dizinin BAŞINDA bir "A" ipucu (n_sym kanaldan biri ateşler),
    dizinin SONUNDA bir "B" ipucu (başka n_sym kanaldan biri).
  * Sınıf = **(A + B) mod n_sym** — yani iki ipucunun BİRLEŞİMİ (conjunction).
  * Aradaki uzun boşluk dağıtıcı kanallarla doldurulur.

Neden lineer model çöker (kanıt, ölçüm değil): girdi A ve B'nin one-hot
kodlamalarının birleşimidir. B üniform dağıldığında her A değeri için sınıf
dağılımı da üniformdur — yani sınıfın **marjinal** bilgisi ne A'da ne B'de
vardır, yalnız ÇARPIMLARINDA (etkileşim teriminde) vardır. Lineer bir okuyucu
yalnız marjinalleri görebildiği için tanım gereği şansta kalır. Çözmek için
(a) A'yı B gelene kadar HATIRLAMAK ve (b) ikisini DOĞRUSAL OLMAYAN biçimde
birleştirmek gerekir — recurrent + nonlineer bir modelin tam olarak yaptığı iş.

Dürüst not: bu görev "spiking gerekli" DEMEZ. `flat_mlp` (non-spiking, zamanı
gören, nonlineer) da çözebilmelidir. Ayırt ettiği şey **lineer vs nonlineer
zamansal model**dir; SNN'in bu arenadaki argümanı doğruluk değil enerjidir.
"""
import numpy as np

F = np.float32


def make_temporal(n_classes=8, n_ch=100, T=50, per_class=500, jitter=1,
                  noise=0.005, band=6, seed=0):
    rng = np.random.default_rng(seed)
    step = n_ch // T if n_ch >= T else 1
    starts = [int(c * n_ch / n_classes) for c in range(n_classes)]  # faz kovaları
    N = n_classes * per_class
    X = np.zeros((N, T, n_ch), F); y = np.zeros(N, np.int64); idx = 0
    for c in range(n_classes):
        s0 = starts[c]
        for _ in range(per_class):
            for t in range(T):
                ctr = (s0 + t * step) % n_ch
                for dch in range(-band // 2, band // 2 + 1):
                    ch = (ctr + dch) % n_ch
                    if rng.random() < 0.8:
                        tj = int(np.clip(t + rng.integers(-jitter, jitter + 1), 0, T - 1))
                        X[idx, tj, ch] = 1.0
            nm = rng.random((T, n_ch)) < noise
            X[idx][nm] = 1.0
            y[idx] = c; idx += 1
    o = rng.permutation(N)
    return X[o], y[o]


def make_temporal_bind(n_classes=4, n_ch=40, T=40, per_class=250, jitter=0,
                       noise=0.0, n_distract=0, cue_width=1, seed=0):
    """F1.3 — LİNEER OLARAK ÇÖZÜLEMEZ zamansal bağlama (binding) görevi.

    Sınıf = (A + B) mod n_classes; A dizinin BAŞINDA, B SONUNDA verilir.
    Bilgi yalnız iki ipucunun ETKİLEŞİMİNDE olduğu için lineer okuyucu tanım
    gereği şansta kalır (modül başlığındaki gerekçe). Çözmek için A'yı B gelene
    kadar hatırlamak + nonlineer birleştirmek gerekir.

    Kanal düzeni:
        [0, n_classes)                    → A ipucu (one-hot, t≈0)
        [n_classes, 2·n_classes)          → B ipucu (one-hot, t≈T-1)
        [2·n_classes, n_ch)               → dağıtıcı kanallar (sınıfla ilgisiz)

    n_distract=None ise kalan tüm kanallar dağıtıcıdır. Dağıtıcılar her örnekte
    rastgele ateşler; marjinalleri sınıftan bağımsızdır, yani "kolay kestirme"
    yol açmazlar — yalnız görevi gürültülendirirler.

    ⚠ VARSAYILANLAR NEDEN "TEMİZ" (jitter=0, noise=0, dağıtıcı yok) — ölçülerek
    seçildi, keyfi değil. Bağlama sinyali örnek başına yalnız İKİ spike'tır;
    gürültü/dağıtıcı eklendiğinde sinyal-gürültü oranı çöküyor ve görevi
    **hiçbir** öğrenici çözemiyor (yani ayırt edici olmaktan çıkıp imkânsız
    oluyor). Bu ayarda ölçüldü (4 sınıf, n_ch=40, T=40, per_class=250):

        jitter=0 noise=0     dağıtıcı yok  → flat_linear 0.297 · flat_mlp 0.947
        jitter=0 noise=0.005 dağıtıcı 8    → flat_linear 0.228 · flat_mlp 0.244
        jitter=1 noise=0.01  dağıtıcı 32   → flat_linear 0.269 · flat_mlp 0.284

    Yani gürültülü varyantlar "zor" değil, bu örneklem boyutunda **öğrenilemez**.
    Zorluğu artırmak isteyen önce per_class'ı büyütmeli. Varsayılan, görevin
    ayırt edici olduğu (lineer şansta, nonlineer yüksek) tek rejimdir.
    """
    rng = np.random.default_rng(seed)
    need = 2 * n_classes
    if n_ch < need:
        raise ValueError(f"n_ch ({n_ch}) en az 2·n_classes ({need}) olmalı")
    n_dist = (n_ch - need) if n_distract is None else min(n_distract, n_ch - need)

    N = n_classes * per_class
    X = np.zeros((N, T, n_ch), F)
    y = np.zeros(N, np.int64)
    t_a, t_b = 1, T - 2                      # ipucu zamanları (uçlardan 1 içeride)

    # A'yı sınıf içinde TAM DENGELİ dolaş (rastgele çekme DEĞİL). Rastgele çekmede
    # sonlu-örneklem dalgalanması A'nın marjinalini sınıfa hafifçe bağlıyor ve lineer
    # baseline şansın üstüne çıkabiliyor — ölçüldü: tohuma göre flat_linear 0.241,
    # 0.297, hatta 0.491. Dengeli dolaşımda her sınıf her A değerini tam olarak
    # per_class/n_classes kez görür ⇒ marjinal sızıntı YAPISAL olarak sıfırdır ve
    # "lineer tanım gereği şansta" iddiası ampirik değil, kurgusal olarak doğrudur.
    if per_class % n_classes:
        raise ValueError(
            f"per_class ({per_class}) n_classes'a ({n_classes}) tam bölünmeli — "
            f"aksi halde A marjinali sınıf bilgisi sızdırır.")

    idx = 0
    for c in range(n_classes):
        for r in range(per_class):
            # (A + B) mod n_classes = c olacak şekilde A dengeli dolaşır, B türetilir
            a = r % n_classes
            b = (c - a) % n_classes
            for ch, t0 in ((a, t_a), (n_classes + b, t_b)):
                for w in range(cue_width):   # ipucu birkaç adım sürebilir
                    tj = int(np.clip(t0 + w + rng.integers(-jitter, jitter + 1),
                                     0, T - 1))
                    X[idx, tj, ch] = 1.0
            if n_dist > 0:                   # dağıtıcılar: sınıftan bağımsız aktivite
                dm_ = rng.random((T, n_dist)) < 0.15
                X[idx, :, need:need + n_dist][dm_] = 1.0
            nm = rng.random((T, n_ch)) < noise
            X[idx][nm] = 1.0
            y[idx] = c
            idx += 1

    o = rng.permutation(N)
    return X[o], y[o]
