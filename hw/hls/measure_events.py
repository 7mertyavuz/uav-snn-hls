"""
measure_events.py — Faz 2 / B4: GERCEK olay (spike) yogunlugunu OLC (varsayim yerine).

estimate_resources.py event-gated SynOps'u sabit bir SPIKE_RATE=0.2968 varsayimiyla hesapliyordu.
Bu script golden statik-format ileri-gecisten blok-basi GERCEK spike yogunlugunu olcer ve olculen
seyreklikle SynOps/enerji tabanini uretir. Ayrica dinamik spike-kuyrugu (Yol b) icin dururst not:
olculen yogunluk kuyrugun teorik kazancini verir; II-bozma maliyeti csynth'te (gelecek is).

Kosum: PYTHONIOENCODING=utf-8 NOWA_GPU=0 python -m hw.hls.measure_events [iha]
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
import hw.hls.export_weights as EW              # noqa: E402


def measure(which="temporal"):
    if which == "iha":
        from hw.hls.export_weights_iha import train_iha, NCLS_IHA
        EW.NCLS, EW.CAP, EW.L = NCLS_IHA, 64, 2
        net, Xte, yte, dm, T = train_iha()
    else:
        net, Xte, yte, dm, T = EW.train_model()
    ranges = EW.calibrate_and_forward(net, Xte, dm, formats=None)
    fmts = EW.build_formats(net, ranges)
    dens = []
    logits, preds = EW.calibrate_and_forward(net, Xte, dm, formats=fmts, spike_density=dens)
    acc = float((preds == yte).mean())
    in_density = float((np.asarray(Xte) > 0.5).mean())
    return {
        "which": which, "acc": acc, "n_in": net.n_in, "n_ch": net.n, "n_out": EW.NCLS,
        "T": T, "in_density": in_density, "block_spike_density": dens,
        "mean_spike_density": float(np.mean(dens)),
    }


def synops(m):
    """Olculen yogunlukla ornek-basi SynOps (event-gated) — estimate ile ayni yapi, gercek densite."""
    nin, nch, nout, T = m["n_in"], m["n_ch"], m["n_out"], m["T"]
    ind = m["in_density"]
    d0, d1 = m["block_spike_density"][0], m["block_spike_density"][1]
    b0 = T * (ind * nin) * nch                 # aktif girdi olayi x fan-out
    b1 = T * (d0 * nch) * nch                  # blok0 olaylari x fan-out (OLCULEN d0)
    decay = T * nch * 4
    readout = nout * nch
    gated = b0 + b1 + decay + readout
    dense = T * nch * nin + T * nch * nch + decay + readout
    return {"gated": gated, "dense": dense, "sparsity_gain": dense / max(gated, 1),
            "b0": b0, "b1": b1, "d0": d0, "d1": d1}


def main():
    which = "iha" if (len(sys.argv) > 1 and "iha" in sys.argv[1].lower()) else "temporal"
    m = measure(which)
    so = synops(m)
    print("=" * 72)
    print(f"B4 · OLCULEN olay yogunlugu ({which}) — golden statik-format ileri-gecis")
    print("=" * 72)
    print(f"  n_in={m['n_in']} n_ch={m['n_ch']} T={m['T']} acc={m['acc']:.4f}")
    print(f"  girdi olay yogunlugu       : {m['in_density']:.4f}")
    print(f"  blok0 spike yogunlugu      : {m['block_spike_density'][0]:.4f}  "
          f"(estimate varsayimi 0.2968)")
    print(f"  blok1 spike yogunlugu      : {m['block_spike_density'][1]:.4f}")
    print(f"  OLCULEN SynOps/ornek       : {so['gated']:,.0f}  (dense {so['dense']:,.0f})")
    print(f"  OLCULEN seyreklik kazanci  : x{so['sparsity_gain']:.1f}")
    print("\n  DURUST NOT: bu yogunluk dinamik spike-kuyrugunun (Yol b) TEORIK kazancidir;")
    print("  kuyruk II'yi bozar (veri-bagimli latency) -> gercek kazanc csynth/cosim'de (gelecek is).")
    out = {**m, "synops": so}
    fn = "measured_events_iha.json" if which == "iha" else "measured_events.json"
    json.dump(out, open(os.path.join(_HERE, fn), "w"), indent=2)
    return out


if __name__ == "__main__":
    main()
