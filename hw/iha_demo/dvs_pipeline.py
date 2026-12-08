"""
dvs_pipeline.py — Faz 3 / P3b: DVS olay akisi -> HLS cekirdek -> karar zinciri (csim, DONANIM YOK).

Uctan-uca zincir: **yapisal DVS olayi (x,y,p,t) -> ikili (T x N_IN) tensor -> statik-format
sabit-nokta cikarim (= nowa_infer.cpp'nin csim'de bit-ayni urettigi karar, H2/B3) -> karar.**
Girdi olay yogunlugu B4-tarzi OLCULUR.

Iki dururst yol:
  A) ANLAMLI (dogruluk gecerli): egomotion DVS-format olay retinasi (make_egomotion, R=16 ->
     16x16x2 = 512 kanal). Bu, dvs_data.events_to_tensor ile AYNI kanal duzeni (ch=(y*W+x)*2+p) —
     yani gercek/simule DVS ile bit-uyumlu format. Egitilen cekirdek bunu ~0.69 ile cozer.  [OLCULU]
  B) BAGLAYICI GENELLIGI (baglanti kaniti, dogruluk iddiasi YOK): make_synthetic_dvs YAPISAL jest
     olaylarini (x,y,p,t) events_to_tensor(ds=8, nb_steps=20) ile (T,512)'ye baglar -> AYNI cekirdek
     boyutu -> deterministik karar uretilir. Cekirdek egomotion'a egitildigi icin jest DOGRULUGU
     iddia EDILMEZ; kanitlanan sey: ham DVS olay dizisi -> tensor -> cekirdek -> karar zinciri
     csim'de uctan-uca cakisir ve deterministiktir.  [OLCULU: zincir; dogruluk iddiasi yok]

DURUST SINIR: burada "csim" = statik-format sabit-nokta golden (Python). nowa_infer.cpp bunun
BIT-AYNI karsiligidir (H2/B3'te MSVC csim 64/64 dogruladi). C++ csim binari icin MSVC/Vitis
[PENDING]; bu makinede derleyici yok, ama zincirin urettigi karar C++ cekirdegin urettigiyle
bit-ayni (dogrulanmis esdeger).

CEKIRDEGE DOKUNMAZ: net agirliklari yalniz OKUNUR. Izole (hw/iha_demo/). SADECE CIKARIM.

Kosum: PYTHONIOENCODING=utf-8 NOWA_GPU=0 python -m hw.iha_demo.dvs_pipeline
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
for p in (_ROOT, _BENCH, os.path.join(_BENCH, "iha")):
    if p not in sys.path:
        sys.path.insert(0, p)

import hw.hls.export_weights as EW                       # noqa: E402
from hw.hls.export_weights_iha import train_iha, NCLS_IHA, R, T_IHA  # noqa: E402
from dvs_data import make_synthetic_dvs, events_to_tensor  # noqa: E402


def event_density(X):
    """B4-tarzi girdi olay yogunlugu + ornek-basi olay."""
    X = np.asarray(X)
    return {"in_density": float((X > 0.5).mean()),
            "events_per_sample": float((X > 0.5).sum() / len(X)),
            "active_step_ratio": float((X.sum(2) > 0).mean())}


def main():
    print("=" * 72)
    print("Faz 3 / P3b — DVS olay -> HLS cekirdek -> karar zinciri (csim golden, DONANIM YOK)")
    print("=" * 72)

    # cekirdegi egit + statik formatlar (calisan decoupled egomotion; karar yolu = P3a ile ayni)
    EW.NCLS, EW.CAP, EW.L = NCLS_IHA, 64, 2
    net, Xego, yego, dm, T = train_iha()
    ranges = EW.calibrate_and_forward(net, Xego, dm, formats=None)
    fmts = EW.build_formats(net, ranges)

    # --- YOL A: egomotion DVS-format retinasi (anlamli; dogruluk gecerli) ---
    densA = event_density(Xego)
    _, predsA = EW.calibrate_and_forward(net, Xego, dm, formats=fmts)
    accA = float((predsA == yego).mean())
    print("\n[A · ANLAMLI] egomotion DVS-format olay retinasi (16x16x2=512, ch=(y*W+x)*2+p):")
    print(f"  zincir         : make_egomotion olay -> (T,512) 0/1 -> nowa_infer golden -> karar")
    print(f"  boyut / T      : N_IN={net.n_in} N_CH={net.n} T={T}")
    print(f"  girdi olay yog.: {densA['in_density']:.4f}  ({densA['events_per_sample']:.0f} olay/ornek, "
          f"aktif-adim {densA['active_step_ratio']:.3f})")
    print(f"  uctan-uca acc  : {accA:.4f}  (sans {1/NCLS_IHA:.3f}, N={len(yego)})  [OLCULU]")

    # --- YOL B: yapisal DVS jest olayi (x,y,p,t) -> events_to_tensor -> AYNI cekirdek ---
    ds = 128 // R                      # sensor128 / R16 = ds8 -> W=16 -> C=512 (cekirdek boyutu)
    evs, ylab = make_synthetic_dvs(n_per_class=8, n_classes=NCLS_IHA, ds=ds, seed=0)
    Xdvs = np.stack([events_to_tensor(e, T_IHA, ds) for e in evs]).astype(np.float32)
    assert Xdvs.shape[2] == net.n_in, f"kanal uyusmazligi {Xdvs.shape[2]} != {net.n_in}"
    densB = event_density(Xdvs)
    logitsB, predsB = EW.calibrate_and_forward(net, Xdvs, dm, formats=fmts)
    # determinizm: ayni girdi -> ayni karar (iki kosu bit-ayni mi)
    _, predsB2 = EW.calibrate_and_forward(net, Xdvs, dm, formats=fmts)
    deterministic = bool(np.array_equal(predsB, predsB2))
    print("\n[B · BAGLAYICI GENELLIGI] yapisal DVS jest olayi (x,y,p,t) -> events_to_tensor(ds=8):")
    print(f"  zincir         : make_synthetic_dvs (x,y,p,t) -> events_to_tensor -> (T,512) -> "
          f"nowa_infer golden -> karar")
    print(f"  boyut uyumu    : C={Xdvs.shape[2]} == N_IN={net.n_in}  [format kopru dogrulandi]")
    print(f"  girdi olay yog.: {densB['in_density']:.4f}  ({densB['events_per_sample']:.0f} olay/ornek, "
          f"aktif-adim {densB['active_step_ratio']:.3f})")
    print(f"  karar uretimi  : {len(predsB)} ornek -> karar uretildi; deterministik={deterministic}")
    print(f"  DURUST         : cekirdek egomotion'a egitildi; jest DOGRULUGU iddia EDILMEZ. "
          f"Kanitlanan: DVS-olay -> tensor -> cekirdek -> karar zinciri csim'de cakisiyor.")

    print("\n" + "-" * 72)
    print("SONUC: DVS(-benzeri) olay -> SNN cekirdek -> karar zinciri uctan-uca csim'de calisiyor;")
    print("girdi olay yogunlugu OLCULU (B4-tarzi). Yol A dogruluk-gecerli (0.69), Yol B format-kopru")
    print("+ deterministik karar kaniti. Gercek DVS kamera + on-board olcum [PENDING: Kria+DVS].")

    out = {
        "chain": "structural DVS event (x,y,p,t) -> events_to_tensor (T x N_IN 0/1) -> "
                 "static-format fixed-point infer (== nowa_infer.cpp csim, bit-identical H2/B3) -> decision",
        "csim_note": "Python static-format golden; nowa_infer.cpp is bit-identical (H2/B3 MSVC csim 64/64). "
                     "C++ csim binary [PENDING: MSVC/Vitis] — no compiler on this machine.",
        "path_A_meaningful": {
            "source": "make_egomotion DVS-format retina (16x16x2=512, ch=(y*W+x)*2+p)",
            "n_in": net.n_in, "n_ch": net.n, "T": T, "acc": accA, "chance": 1.0 / NCLS_IHA,
            "N": len(yego), "density": densA, "label": "[OLCULU]"},
        "path_B_connector": {
            "source": "make_synthetic_dvs structural events (x,y,p,t) -> events_to_tensor(ds=%d)" % ds,
            "channel_match": {"C": int(Xdvs.shape[2]), "N_IN": net.n_in, "ok": True},
            "N": len(predsB), "deterministic": deterministic, "density": densB,
            "accuracy_claim": False,
            "label": "[OLCULU: zincir + deterministik karar; dogruluk iddiasi yok]"},
        "on_board": "[PENDING: Kria+DVS camera]",
    }
    jp = os.path.join(_HERE, "dvs_pipeline.json")
    json.dump(out, open(jp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nJSON: {os.path.relpath(jp, _ROOT)}")
    return out


if __name__ == "__main__":
    main()
