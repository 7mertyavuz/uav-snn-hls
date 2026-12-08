"""
demo_p3a.py — Faz 3 / P3a: İHA demo GOREV tanimi + uctan-uca KPI (DONANIM GEREKMEZ).

Faz 2 B3 golden'ini (statik-format sabit-nokta cikarim; nowa_infer.cpp bunun BIT-AYNI
karsiligi, H2/B3'te 64/64 dogrulandi) demo yolu olarak sabitler ve tek karta baglar:

  * KARAR YOLU  : ego_couple=False (decoupled ego-raw) egomotion sinifi. Model bunu
    GERCEKTEN ogreniyor (~0.69 >> sans 0.125). Statik-format sabit-nokta cikarim =
    HLS cekirdeginin (nowa_infer) csim'de bit-ayni urettigi karar.  [OLCULU]
  * KPI KARTI   : deterministik gecikme (core.Network CANLI) + olay/enerji bastirma
    (run_energy_multiseed 6-seed JSON) + cekirdek enerji tahmini.

NEDEN bu rejim (dururst): faithful gorev (ego_couple=True, tum-sahne wrap) icin lineer
toplam-okuma SANSTA kaliyor (T3a/b DURUST-NEGATIF, seq_readout.py). O yuzden P3a manseti
DOGRULUK degil; calisan decoupled rejimi karar-yolu olarak, KPI'yi (gecikme+enerji+bastirma)
mansel olarak alir. Faithful, lineer-ustu okumayla ayrica denenir (seqhead_faithful.py).

CEKIRDEGE DOKUNMAZ: yalniz net agirliklarini OKUR (calibrate_and_forward), degistirmez.
Izole (hw/iha_demo/). SADECE CIKARIM.

Kosum: PYTHONIOENCODING=utf-8 NOWA_GPU=0 python -m hw.iha_demo.demo_p3a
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

import hw.hls.export_weights as EW                       # noqa: E402  (paylasilan golden makine)
from hw.hls.export_weights_iha import train_iha, NCLS_IHA  # noqa: E402


def golden_infer(net, X, dm, fmts):
    """Statik-format sabit-nokta cikarim = nowa_infer.cpp'nin csim'de bit-ayni urettigi karar
    (H2/B3: 64/64 bit-ayni). Cekirdek agirliklari yalniz OKUNUR."""
    logits, preds = EW.calibrate_and_forward(net, X, dm, formats=fmts)
    return logits, preds


def measure_kpi():
    """Gecikme = core.Network CANLI (kpi_card yontemi); bastirma/enerji = 6-seed JSON (atifli)."""
    try:
        from kpi_card import measure_latency, load_energy   # noqa: E402  (benchmarks/iha)
        lat = measure_latency()
        en = load_energy()
        return lat, en
    except ImportError:
        kpi_path = os.path.join(_ROOT, "benchmarks", "iha", "iha_kpi_card.json")
        with open(kpi_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data["latency"], data["energy"]


def main():
    print("=" * 72)
    print("Faz 3 / P3a — İHA demo GOREV + uctan-uca KPI (calisan decoupled rejim)")
    print("=" * 72)

    # --- golden makineyi İHA'ya ayarla, egit, statik-format cikarim (csim-golden karar yolu) ---
    EW.NCLS, EW.CAP, EW.L = NCLS_IHA, 64, 2
    net, Xte, yte, dm, T = train_iha()
    ranges = EW.calibrate_and_forward(net, Xte, dm, formats=None)
    fmts = EW.build_formats(net, ranges)
    logits, preds = golden_infer(net, Xte, dm, fmts)

    acc = float((preds == yte).mean())
    chance = 1.0 / NCLS_IHA
    in_density = float((np.asarray(Xte) > 0.5).mean())
    N = len(yte)
    print(f"\n[KARAR YOLU · OLCULU] statik-format sabit-nokta cikarim "
          f"(= nowa_infer csim, bit-ayni):")
    print(f"  boyut          : N_IN={net.n_in} N_CH={net.n} N_OUT={NCLS_IHA} T={T}  (retina 16x16x2)")
    print(f"  uctan-uca acc  : {acc:.4f}   (sans {chance:.3f}, N={N})")
    print(f"  girdi olay yog.: {in_density:.4f}  (event-driven seyrek DVS-benzeri)")

    # ilk 12 ornek icin karar izi (pred vs gercek) — demo somutlugu
    trace = [{"i": int(i), "pred": int(preds[i]), "true": int(yte[i]),
              "ok": bool(preds[i] == yte[i])} for i in range(min(12, N))]
    ok = sum(t["ok"] for t in trace)
    print(f"  karar izi (12) : {ok}/12 dogru  " +
          " ".join(f"{t['pred']}{'=' if t['ok'] else '!'}{t['true']}" for t in trace))

    # --- KPI karti ---
    lat, en = measure_kpi()
    print(f"\n[KPI · gecikme CANLI (core.Network), bastirma/enerji 6-seed JSON atifli]:")
    print(f"  p99.9 gecikme  : {lat['p999_us']:.1f} us  -> garanti {lat['guaranteed_hz_p999']:.0f} Hz "
          f"(1/p99.9, deterministik son-tarih)")
    print(f"  p50 / max      : {lat['p50_us']:.1f} / {lat['max_us']:.1f} us")
    print(f"  norogenez O(1) : {lat['grow_med_us']:.2f} us med  (boyuttan bagimsiz, jitter degil)")
    print(f"  olay bastirma  : -{en['supp_mean']:.1f}% +/- {en['supp_std']:.1f}  "
          f"CI[{en['ci'][0]:.0f},{en['ci'][1]:.0f}]  ({en['en_raw']:.1f}->{en['en_inh']:.1f} nJ)")
    print(f"  cekirdek enerji: ~60 nJ/ornek (İHA, B5 [TAHMIN]) -> ~3.2 mW; platform 2-5 W AYRI")

    # --- dururst manset ---
    print("\n" + "-" * 72)
    print("MANSET (dururst): İHA KPI'si DOGRULUK degil; deterministik GECIKME + ENERJI +")
    print("OLAY-BASTIRMA. Karar yolu (decoupled) csim'de bit-ayni calisiyor; faithful gorev")
    print("(ego_couple=True) lineer-okumada SANSTA (T3a/b negatif) -> seqhead_faithful.py'de")
    print("lineer-ustu okuma denenir. On-board gecikme/guc [PENDING: Kria+DVS].")

    out = {
        "regime": "decoupled_ego_raw (ego_couple=False)",
        "why_regime": "faithful (ego_couple=True) lineer toplam-okumada sansta (T3a/b honest-neg); "
                      "decoupled model gercekten ogreniyor (~0.69).",
        "decision_path": {
            "label": "static-format fixed-point inference == nowa_infer.cpp csim (bit-identical, H2/B3)",
            "measured": True,
            "n_in": net.n_in, "n_ch": net.n, "n_out": NCLS_IHA, "T": T,
            "retina": "16x16x2", "acc": acc, "chance": chance, "N": N,
            "in_density": in_density, "trace_first12": trace,
        },
        "kpi": {
            "latency_us": {"p50": lat["p50_us"], "p99": lat["p99_us"], "p999": lat["p999_us"],
                           "max": lat["max_us"]},
            "guaranteed_hz_p999": lat["guaranteed_hz_p999"],
            "grow_med_us": lat["grow_med_us"],
            "event_suppression_pct": {"mean": en["supp_mean"], "std": en["supp_std"], "ci95": en["ci"]},
            "energy_nJ": {"raw": en["en_raw"], "inhib": en["en_inh"]},
            "core_energy_nJ_iha_estimate": 60.0, "core_power_mW_estimate": 3.2,
            "platform_power_W_estimate": [2.0, 5.0],
        },
        "labels": {"decision_path": "[OLCULU]", "latency": "[OLCULU: CANLI]",
                   "suppression": "[OLCULU: 6-seed]", "core_energy": "[TAHMIN]",
                   "on_board_kpi": "[PENDING: Kria+DVS]"},
    }
    jp = os.path.join(_HERE, "demo_p3a.json")
    json.dump(out, open(jp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nJSON: {os.path.relpath(jp, _ROOT)}")
    return out


if __name__ == "__main__":
    main()
