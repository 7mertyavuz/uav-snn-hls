"""
T3a · İHA adil-görev (faithful): ego_couple=True — toplam-okuma kolaylaştırmasını gider.

DİKEY-1'in enerji A/B'si ego_couple=False (decoupled) rejimde koştu: arka plan süpürülür ama
hedef sabit-grid'de → toplam-okuma SSM'in pozisyon-ipucuyla çözebildiği KOLAY rejim (bu yüzden
ego-raw doğruluğu yüksekti, bastırma doğruluğu düşürüyordu). Bu adil DEĞİL.

Bu script ego_couple=True (faithful) koşar: ego TÜM sahneyi kaydırır (kamera-frame, toroidal
wrap), pozisyon-ipucu silinir → görünür hedef-hareketi = v+ego, yalnız IMU-telafisi ayrıştırır.
Adil arenada: ego-inhib (IMU-bastırma) ego-raw'ı GEÇİYOR mu? (Geçerse çürüyen hipotez adil
testte canlanır; geçmezse dürüst-negatif — toplam-okuma yetersiz, sıra-duyarlı okuma gerek → T3b.)

ÇEKİRDEĞE DOKUNMAZ: spiking_ssm2 drop-in; readout yalnız dec_mask (per-adım karar ağırlığı)
ile ayarlanır — bu core parametresidir, kod değişmez. İzole (iha/).

Çalıştır: PYTHONIOENCODING=utf-8 python iha/egomotion_faithful.py [seed]
"""
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from egomotion_data import make_egomotion, imu_inhibit   # noqa: E402
from spiking_ssm2 import SpikingSSM2                       # noqa: E402
from ssm_core import onehot                                # noqa: E402

R, T, NCLS = 16, 20, 8


def train_eval_dm(Xtr, ytr, Xte, yte, n_cls, dm, cap=64, L=2, epochs=14, lr=1e-3,
                  seed=0, gain=2.0):
    """spiking_ssm2 eğit + değerlendir; readout = dec_mask (dm) ağırlıklı. Core değişmez."""
    Ytr = onehot(ytr, n_cls); Yte = onehot(yte, n_cls)
    net = SpikingSSM2(n_in=Xtr.shape[2], n_out=n_cls, capacity=cap, n_blocks=L,
                      thr=1.0, lr=lr, seed=seed, w_in_gain=gain, scan="parallel")
    net.grow(cap)
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        o = rng.permutation(len(Xtr))
        for i in range(0, len(o), 64):
            b = o[i:i + 64]
            net.run(Xtr[b], Ytr[b], dm, learn=True, loss="ce")
    return net.acc(Xte, Yte, dm)


def build(seed, ego_couple):
    Xtr, Itr, ytr = make_egomotion(n_per_class=40, n_classes=NCLS, R=R, T=T, ego_speed=1.1,
                                   ego_couple=ego_couple, seed=seed)
    Xte, Ite, yte = make_egomotion(n_per_class=20, n_classes=NCLS, R=R, T=T, ego_speed=1.1,
                                   ego_couple=ego_couple, seed=seed + 100)
    Xmtr = imu_inhibit(Xtr, Itr, R=R, eta=1.0)
    Xmte = imu_inhibit(Xte, Ite, R=R, eta=1.0)
    return (Xtr, ytr, Xte, yte), (Xmtr, ytr, Xmte, yte)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    chance = 1.0 / NCLS
    dm_full = np.ones(T, np.float32)   # toplam-okuma (baseline)
    t0 = time.time()

    print("=" * 72)
    print(f"T3a · İHA ADİL-GÖREV (ego_couple=True, faithful) — toplam-okuma, seed={seed}")
    print("=" * 72)
    (Xr, yr, Xrt, yrt), (Xi, yi, Xit, yit) = build(seed, ego_couple=True)
    a_raw = train_eval_dm(Xr, yr, Xrt, yrt, NCLS, dm_full, seed=seed)
    a_inh = train_eval_dm(Xi, yi, Xit, yit, NCLS, dm_full, seed=seed)
    print(f"  [faithful] ego-raw={a_raw:.3f}  ego-inhib={a_inh:.3f}  (şans={chance:.3f})  "
          f"Δ(inhib-raw)={a_inh-a_raw:+.3f}")

    # kıyas için decoupled (kolay) rejim
    (Xr2, yr2, Xrt2, yrt2), (Xi2, yi2, Xit2, yit2) = build(seed, ego_couple=False)
    a_raw2 = train_eval_dm(Xr2, yr2, Xrt2, yrt2, NCLS, dm_full, seed=seed)
    a_inh2 = train_eval_dm(Xi2, yi2, Xit2, yit2, NCLS, dm_full, seed=seed)
    print(f"  [decoupled] ego-raw={a_raw2:.3f}  ego-inhib={a_inh2:.3f}  (kolay rejim, kıyas)")

    print("\n" + "-" * 72)
    faithful_at_chance = abs(a_raw - chance) < 0.06 and abs(a_inh - chance) < 0.06
    inhib_wins = a_inh > a_raw + 0.03
    if faithful_at_chance:
        verdict = ("DÜRÜST-NEGATİF: adil arenada toplam-okuma ŞANSTA (pozisyon-ipucu wrap'le "
                   "silindi) → sıra-duyarlı okuma gerekli (T3b seq_readout).")
    elif inhib_wins:
        verdict = "POZİTİF: adil arenada ego-inhib ego-raw'ı geçiyor (bastırma faydası canlandı)."
    else:
        verdict = ("DÜRÜST-NEGATİF: adil arenada ego-inhib ego-raw'ı geçmiyor → toplam-okuma "
                   "yetersiz; sıra-duyarlı okuma gerek (T3b).")
    print("SONUÇ:", verdict)
    print(f"Süre: {time.time()-t0:.0f}s  |  DÜRÜST: sentetik-vekil; kök-neden dosyada.")

    out = {"seed": seed, "chance": chance,
           "faithful": {"ego_raw": a_raw, "ego_inhib": a_inh},
           "decoupled": {"ego_raw": a_raw2, "ego_inhib": a_inh2},
           "faithful_at_chance": bool(faithful_at_chance), "inhib_wins": bool(inhib_wins),
           "verdict": verdict}
    json.dump(out, open(os.path.join(_HERE, "iha_faithful.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return out


if __name__ == "__main__":
    main()
