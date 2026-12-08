"""
export_weights_iha.py — Faz 2 / B3: IHA (egomotion) modelini STATIK HLS formatina dondur.

export_weights.py'nin (temporal) IHA muadili: ayni kalibrasyon + emisyon makinesini yeniden
kullanir (import), yalniz egitim gorevini egomotion (n_in=512, cap64, n_out=8, L2, T=20) ile
degistirir ve `weights_iha/` altina yazar. Cekirdek C++ (nowa_infer.cpp) boyutlari header'dan
okur -> KOD DEGISMEZ. SADECE CIKARIM.

Kosum: PYTHONIOENCODING=utf-8 NOWA_GPU=0 python -m hw.hls.export_weights_iha
"""
import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import nowa_env as _nowa_env  # noqa: F401,E402
import json
import os
import sys

import numpy as np

os.environ.setdefault("NOWA_GPU", "0")
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.normpath(os.path.join(_HERE, "..", ".."))
_BENCH = os.path.join(_ROOT, "benchmarks")
for p in (_BENCH, os.path.join(_BENCH, "iha")):
    if p not in sys.path:
        sys.path.insert(0, p)

import hw.hls.export_weights as EW           # noqa: E402  (paylasilan makine)
from egomotion_data import make_egomotion   # noqa: E402
from spiking_ssm2 import SpikingSSM2          # noqa: E402
from ssm_core import onehot                   # noqa: E402

# --- IHA konfig (egomotion_faithful ile ayni: R16 -> n_in=512, cap64, 8 sinif) ---
R, T_IHA, NCLS_IHA, CAP_IHA = 16, 20, 8, 64


def train_iha():
    # ego_couple=False (decoupled ego-raw): modelin GERCEKTEN ogrendigi rejim (~0.65 >> sans 0.125).
    # NOT (dururst): IMU-bastirma "moat"i (ego_couple=True) ayri bir benchmark sorusudur (T3a/b,
    # faithful+toplam-okuma orada sans-seviyesi -> sira-okuma gerekir). Faz 2 HLS'in dogruladigi
    # sey GOREV ZORLUGU degil, cekirdegin Python golden'a BIT-AYNILIGI (n_in=512/cap64 olceginde).
    Xtr, Itr, ytr = make_egomotion(n_per_class=40, n_classes=NCLS_IHA, R=R, T=T_IHA,
                                   ego_speed=1.1, ego_couple=False, seed=0)
    Xte, Ite, yte = make_egomotion(n_per_class=20, n_classes=NCLS_IHA, R=R, T=T_IHA,
                                   ego_speed=1.1, ego_couple=False, seed=100)
    dm = np.ones(T_IHA, np.float32)                # toplam-okuma
    Ytr = onehot(ytr, NCLS_IHA)
    net = SpikingSSM2(n_in=Xtr.shape[2], n_out=NCLS_IHA, capacity=CAP_IHA, n_blocks=2,
                      thr=1.0, lr=1e-3, seed=0, w_in_gain=2.0, scan="parallel")
    net.grow(CAP_IHA)
    rng = np.random.default_rng(0)
    for _ in range(14):
        o = rng.permutation(len(Xtr))
        for i in range(0, len(o), 64):
            b = o[i:i + 64]
            net.run(Xtr[b], Ytr[b], dm, learn=True, loss="ce")
    return net, Xte, yte, dm, T_IHA


def main():
    print("=" * 72)
    print("Faz 2 / B3 export — IHA (egomotion) modeli -> STATIK ap_fixed HLS header")
    print("=" * 72)
    # paylasilan makinenin global'lerini IHA'ya ayarla (emit/calibrate bunlari okur)
    EW.NCLS, EW.CAP, EW.L = NCLS_IHA, CAP_IHA, 2

    net, Xte, yte, dm, T = train_iha()
    ranges = EW.calibrate_and_forward(net, Xte, dm, formats=None)
    fmts = EW.build_formats(net, ranges)
    logits, preds = EW.calibrate_and_forward(net, Xte, dm, formats=fmts)
    acc = float((preds == yte).mean())
    print(f"Statik-format sabit-nokta cikarim dogrulugu (IHA): {acc:.4f} "
          f"(sans {1/NCLS_IHA:.3f}, N={len(Xte)}, n_in={net.n_in}, cap={net.n})")
    print("Statik formatlar (ap_fixed<W,I>):")
    for i in range(EW.L):
        u = fmts["u"][i]
        print(f"  blok{i}: W<{fmts['W'][i].total_bits},{EW._iap(fmts['W'][i])}> "
              f"q<{fmts['q'][i].total_bits},{EW._iap(fmts['q'][i])}> "
              f"h<{fmts['h'][i].total_bits},{EW._iap(fmts['h'][i])}>"
              + (f" u<{u.total_bits},{EW._iap(u)}>" if u else ""))

    wdir = os.path.join(_HERE, "weights_iha")
    os.makedirs(wdir, exist_ok=True)
    EW.emit_weights_header(net, fmts, os.path.join(wdir, "nowa_weights.hpp"), T)
    EW.emit_test_vectors(Xte, dm, logits, preds, yte,
                         os.path.join(wdir, "nowa_test_vectors.hpp"))
    print(f"\nYazildi: {os.path.relpath(os.path.join(wdir, 'nowa_weights.hpp'), _ROOT)}")
    print(f"Yazildi: {os.path.relpath(os.path.join(wdir, 'nowa_test_vectors.hpp'), _ROOT)}")

    in_density = float((np.asarray(Xte) > 0.5).mean())
    dec_steps = int(np.asarray(dm).sum())
    json.dump({"acc": acc, "n_vec": min(64, len(Xte)), "n_ch": net.n, "n_in": net.n_in,
               "n_out": NCLS_IHA, "L": 2, "T": T, "in_density": in_density,
               "dec_steps": dec_steps, "format": {"W": EW.W_BITS, "V": EW.V_BITS,
               "decay": EW.DECAY_BITS}},
              open(os.path.join(_HERE, "export_summary_iha.json"), "w"), indent=2)
    return acc


if __name__ == "__main__":
    main()
