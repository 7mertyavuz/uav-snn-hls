"""
DİKEY 1 — İHA ego-motion A/B (3.4-2/3/4, Kapı A adayı 3.5).

Hipotez (çürütülecek, 3.2): İHA uçarken tüm arka plan hareket eder → DVS gereksiz
olayla dolar → ego-motion telafisiz SNN boğulur, hedefi kaybeder. Bastırma katmanı
(IMU-koşullu tahmine-dayalı inhibisyon) bunu çürütmeli.

Üç koşul (ekartsız baseline = "iptalsiz"):
  A. no-ego     : kamera SABİT (ego_speed=0) — hedef temiz, üst-referans.
  B. ego-raw    : ego-motion AÇIK, bastırma YOK — boğulma (3.4-2).
  C. ego-inhib  : ego-motion AÇIK + IMU-bastırma (3.4-3) — çürütme denemesi.

Ölçüm (3.4-4): (a) hedef-yön doğruluğu, (b) olay/örnek + INPUT SynOps enerji
(ego-motion'un şişirdiği, bastırmanın kestiği dominant event-camera maliyeti),
(c) SSM spike oranı (aşağı-akış yük vekili).

DÜRÜST: sentetik vekil (3.6). spiking_ssm2 drop-in KORUNUR — bastırma SSM'in
ÖNÜNDE ayrı ön-işlem; grow/run/features/prune arayüzü değişmez.

Çalıştırma:
    python egomotion_moat.py            # varsayılan (CPU, ~1-2 dk)
    NOWA_GPU=1 python egomotion_moat.py  # GPU (daha büyük ölçek)
"""
import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
import os
import sys
import time

import _console_utf8  # noqa: F401  (cp1254 konsol UTF-8 guard)
import numpy as np

from egomotion_data import make_egomotion, imu_inhibit
from spiking_ssm2 import SpikingSSM2
from ssm_core import onehot

E_AC = 0.9   # pJ/accumulate (45 nm, Horowitz 2014) — energy.py ile aynı referans


def train_eval(Xtr, ytr, Xte, yte, n_cls, cap=64, L=2, epochs=10, lr=1e-3,
               seed=0, gain=2.0):
    """spiking_ssm2 eğit, test doğruluğu + spike oranı döndür (drop-in arayüz)."""
    T = Xtr.shape[1]
    dm = np.ones(T, np.float32)   # tam-pencere karar (probe: kısmi pencereden iyi)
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
    acc = net.acc(Xte, Yte, dm)
    spk = net.spike_rate(Xte[:min(160, len(Xte))], dm)
    return acc, spk, net


def events_per_sample(X):
    return float(X.sum()) / len(X)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    R, T, NCLS = 16, 20, 8
    cap = int(os.environ.get("NOWA_CAP", "64"))
    epochs = int(os.environ.get("NOWA_EPOCHS", "12"))
    npc_tr = int(os.environ.get("NOWA_NPC", "40"))
    t0 = time.time()

    print("=" * 70)
    print(f"İHA EGO-MOTION A/B — sentetik vekil (R={R}, T={T}, {NCLS} yön, "
          f"cap={cap}, seed={seed})")
    print("=" * 70)

    # --- veri: ego AÇIK (B/C) ve ego KAPALI (A) ---
    Xtr, Itr, ytr = make_egomotion(n_per_class=npc_tr, n_classes=NCLS, R=R, T=T,
                                   ego_speed=1.1, seed=seed)
    Xte, Ite, yte = make_egomotion(n_per_class=20, n_classes=NCLS, R=R, T=T,
                                   ego_speed=1.1, seed=seed + 100)
    X0tr, _, y0tr = make_egomotion(n_per_class=npc_tr, n_classes=NCLS, R=R, T=T,
                                   ego_speed=0.0, seed=seed)
    X0te, _, y0te = make_egomotion(n_per_class=20, n_classes=NCLS, R=R, T=T,
                                   ego_speed=0.0, seed=seed + 100)
    # bastırma uygulanmış (C)
    Xmtr = imu_inhibit(Xtr, Itr, R=R, eta=1.0)
    Xmte = imu_inhibit(Xte, Ite, R=R, eta=1.0)

    ev_noego = events_per_sample(X0te)
    ev_raw = events_per_sample(Xte)
    ev_inh = events_per_sample(Xmte)
    print(f"\nolay/örnek (test): no-ego={ev_noego:.0f}  ego-raw={ev_raw:.0f}  "
          f"ego-inhib={ev_inh:.0f}  → bastırma {100*(1-ev_inh/ev_raw):.0f}%")

    rows = []
    for label, (Xa, ya, Xb, yb) in [
        ("A no-ego     ", (X0tr, y0tr, X0te, y0te)),
        ("B ego-raw    ", (Xtr, ytr, Xte, yte)),
        ("C ego-inhib  ", (Xmtr, ytr, Xmte, yte)),
    ]:
        acc, spk, net = train_eval(Xa, ya, Xb, yb, NCLS, cap=cap, epochs=epochs,
                                   seed=seed)
        ev = events_per_sample(Xb)
        # INPUT SynOps: her olay net.n post-kanala accumulate tetikler
        syn_in = ev * net.n
        e_in = syn_in * E_AC
        rows.append((label, acc, spk, ev, syn_in, e_in))
        print(f"  [{label}] acc={acc:.3f}  ssm_spike={spk:.3f}  olay/örn={ev:.0f}  "
              f"input_SynOps={syn_in:.0f}  enerji={e_in/1e3:.1f} nJ  "
              f"({time.time()-t0:.0f}s)")

    print("\n" + "-" * 70)
    a_acc = rows[0][1]; b_acc = rows[1][1]; c_acc = rows[2][1]
    b_e = rows[1][5]; c_e = rows[2][5]
    chance = 1.0 / NCLS
    print(f"şans={chance:.3f}")
    print(f"BOĞULMA (3.4-2): no-ego {a_acc:.3f} → ego-raw {b_acc:.3f} "
          f"(Δ={a_acc-b_acc:+.3f})")
    print(f"ÇÜRÜTME (3.4-3): ego-raw {b_acc:.3f} → ego-inhib {c_acc:.3f} "
          f"(Δ={c_acc-b_acc:+.3f})")
    print(f"ENERJİ (3.4-4): input SynOps {b_e/1e3:.1f} → {c_e/1e3:.1f} nJ "
          f"({100*(1-c_e/b_e):.0f}% ↓)")
    verdict = "ÇÜRÜTÜLDÜ (bastırma çalışıyor)" if (c_acc > b_acc + 0.03 and c_e < b_e) \
        else "ÇÜRÜTÜLEMEDİ (bastırma yetersiz — kök-neden yaz)"
    print(f"KAPI A adayı (3.5): {verdict}")
    print(f"\nToplam süre: {time.time()-t0:.0f}s  |  DÜRÜST: sentetik vekil (3.6)")


if __name__ == "__main__":
    main()
