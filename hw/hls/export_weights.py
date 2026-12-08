"""
export_weights.py — Faz 2 / H1 destek: Faz 1 sabit-nokta modelini STATIK HLS formatina dondur.

Faz 1 (hw/fixedpoint) DINAMIK per-tensor us (block-floating-point) kullandi: ikili-nokta veriden
secilir. Donanim streaming cekirdegi ise ikili-noktalari DERLEME-ZAMANI sabitlemek zorunda
(ap_fixed<W,I> statik). Bu script:
  1. Faz 1 temporal arenasindaki modeli (seed0, cap48, L2, 6 sinif) egitir (deterministik).
  2. Kalibrasyon verisinden her tensor sinifi icin SABIT kesir-biti (frac) secer -> ap_fixed<W,I>.
  3. Agirliklari tamsayi-kod + sabit olcek olarak C++ header'a yazar (nowa_weights.hpp).
  4. Test vektorlerini + ALTIN referans (bu statik formatlarla hesaplanan logit/pred) yazar
     (nowa_test_vectors.hpp) — HLS csim bunlara karsi dogrulanir (bit-ayni hedef).

Float cekirdege DOKUNMAZ (spiking_ssm2 import edilir). SADECE CIKARIM.

Kosum: PYTHONIOENCODING=utf-8 NOWA_GPU=0 python -m hw.hls.export_weights
"""
import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import nowa_env as _nowa_env  # noqa: F401,E402
import os
import sys

import numpy as np

os.environ.setdefault("NOWA_GPU", "0")
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.normpath(os.path.join(_HERE, "..", ".."))
_BENCH = os.path.join(_ROOT, "benchmarks")
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

from temporal_task import make_temporal      # noqa: E402
from spiking_ssm2 import SpikingSSM2          # noqa: E402
from ssm_core import onehot                   # noqa: E402
from hw.fixedpoint.fxp import FxpFormat, choose_format   # noqa: E402

# --- Asimetrik format (Faz 1 muhafazakar secim: W8 / V16 / decay18) ---
W_BITS = 8
V_BITS = 16
DECAY_BITS = 18
THR_BITS = 16
LN_Q = 2.0 ** -14      # LN g/b + b_out sabit-nokta izgarasi (ap_fixed<.,2> frac=14); header ile ayni
NCLS = 6
CAP = 48
L = 2


def train_model():
    Xtr, ytr = make_temporal(n_classes=NCLS, per_class=120, seed=0)
    Xte, yte = make_temporal(n_classes=NCLS, per_class=40, seed=100)
    T = Xtr.shape[1]
    dm = np.zeros(T, np.float32); dm[int(T * 0.6):] = 1.0
    Ytr = onehot(ytr, NCLS)
    net = SpikingSSM2(n_in=Xtr.shape[2], n_out=NCLS, capacity=CAP, n_blocks=L,
                      thr=1.0, lr=3e-3, seed=0, w_in_gain=2.0, scan="parallel")
    net.grow(CAP)
    rng = np.random.default_rng(0)
    for _ in range(10):
        o = rng.permutation(len(Xtr))
        for i in range(0, len(o), 64):
            b = o[i:i + 64]
            net.run(Xtr[b], Ytr[b], dm, learn=True, loss="ce")
    return net, Xte, yte, dm, T


def _ln(z, g, b, eps=1e-5):
    mu = z.mean(-1, keepdims=True)
    zc = z - mu
    var = (zc * zc).mean(-1, keepdims=True)
    return g * (zc / np.sqrt(var + eps)) + b


def calibrate_and_forward(net, X, dm, formats=None, spike_density=None):
    """STATIK formatlarla sabit-nokta ileri-gecis. formats=None ise kalibrasyon (aralik topla)
    modunda calisir ve formatlari dondurur; verilirse golden logit uretir.
    spike_density: verilirse (liste) her blogun ORTALAMA spike (olay) yogunlugu eklenir — B4
    olculen seyreklik icin (varsayilan SPIKE_RATE yerine gercek olcum)."""
    X = np.asarray(X, dtype=np.float64)
    dm = np.asarray(dm, dtype=np.float64)
    B, T, _ = X.shape
    n = net.n
    thr = float(net.thr)
    calib = formats is None
    ranges = {"q": [[] for _ in range(L)], "h": [[] for _ in range(L)], "u": [[] for _ in range(L)]}

    cur = np.transpose(X, (1, 0, 2))
    for i, blk in enumerate(net.blocks):
        m_eff = net.n_in if i == 0 else n
        Win = np.asarray(net.blocks[i]["W_in"], dtype=np.float64)[:m_eff, :n]
        use_ln = bool(blk["use_ln"])
        if use_ln:
            # LN g/b, header'da 2^-14 izgarasina yuvarlanip saklanir -> golden de ayni izgarayi kullanmali
            g = np.round(np.asarray(blk["ln_g"], dtype=np.float64)[:m_eff] / LN_Q) * LN_Q
            bb = np.round(np.asarray(blk["ln_b"], dtype=np.float64)[:m_eff] / LN_Q) * LN_Q
            u = _ln(cur, g, bb)
            if calib:
                ranges["u"][i].append(float(np.max(np.abs(u))))
            else:
                u = formats["u"][i].quantize(u)
        else:
            u = cur
        # agirlik nicemle
        if calib:
            Win_q = Win
        else:
            Win_q = formats["W"][i].quantize(Win)
        q = np.einsum("tbm,mn->tbn", u, Win_q)
        if calib:
            ranges["q"][i].append(float(np.max(np.abs(q))))
        else:
            q = formats["q"][i].quantize(q)
        rho = np.asarray(blk["rho"], dtype=np.float64)[:n]
        a = np.exp(-np.exp(rho)); sc = 1.0 - a
        if not calib:
            a = formats["decay"].quantize(a); sc = formats["decay"].quantize(sc)
        # sirali recurrence
        h = np.empty((T, B, n), dtype=np.float64)
        prev = np.zeros((B, n), dtype=np.float64)
        for t in range(T):
            acc = a * prev + sc * q[t]
            if not calib:
                acc = formats["h"][i].quantize(acc)
            prev = acc
            h[t] = prev
        if calib:
            ranges["h"][i].append(float(np.max(np.abs(h))))
        thr_q = thr if calib else formats["thr"].quantize(thr)
        s = (h > thr_q).astype(np.float64)
        if spike_density is not None:
            spike_density.append(float(s.mean()))   # blok i ortalama olay yogunlugu
        cur = s

    S = np.einsum("tbn,t->bn", cur, dm)
    Wo = np.asarray(net.heads[0], dtype=np.float64)[:, :n]
    # b_out da 2^-14 izgarasina yuvarlanir (header ile ayni)
    b_out = np.round(np.asarray(net.b_out[0], dtype=np.float64) / LN_Q) * LN_Q
    if not calib:
        Wo = formats["Wo"].quantize(Wo)
    logits = S @ Wo.T + b_out
    if calib:
        return ranges
    return logits, np.argmax(logits, axis=1)


def build_formats(net, ranges):
    """Kalibrasyon aralarindan STATIK ap_fixed<W,I> formatlari (sabit frac) uret."""
    n = net.n
    fmts = {"W": [], "q": [], "h": [], "u": [None, None]}
    for i in range(L):
        m_eff = net.n_in if i == 0 else n
        Win = np.asarray(net.blocks[i]["W_in"], dtype=np.float64)[:m_eff, :n]
        fmts["W"].append(choose_format(Win, W_BITS, signed=True))
        qmax = max(ranges["q"][i]) if ranges["q"][i] else 1.0
        fmts["q"].append(choose_format(np.array([qmax]), V_BITS, signed=True, headroom=1))
        hmax = max(ranges["h"][i]) if ranges["h"][i] else 1.0
        fmts["h"].append(choose_format(np.array([hmax]), V_BITS, signed=True, headroom=1))
        if net.blocks[i]["use_ln"]:
            umax = max(ranges["u"][i]) if ranges["u"][i] else 1.0
            fmts["u"][i] = choose_format(np.array([umax]), V_BITS, signed=True, headroom=1)
    fmts["decay"] = FxpFormat(DECAY_BITS, DECAY_BITS, signed=False)   # [0,1) -> frac=18
    fmts["thr"] = choose_format(np.array([float(net.thr)]), THR_BITS, signed=True, headroom=1)
    Wo = np.asarray(net.heads[0], dtype=np.float64)[:, :net.n]
    fmts["Wo"] = choose_format(Wo, W_BITS, signed=True)
    return fmts


# ---------------------------------------------------------------------------
# C++ header emisyonu
# ---------------------------------------------------------------------------
def _iap(fmt):
    """ap_fixed<W,I> icin I (isaret+tamsayi biti) = total - frac."""
    return fmt.total_bits - fmt.frac_bits


def _emit_int_array(name, codes, dtype="int8_t"):
    flat = np.asarray(codes).ravel().astype(np.int64)
    vals = ",".join(str(int(v)) for v in flat)
    return f"static const {dtype} {name}[{flat.size}] = {{{vals}}};\n"


def emit_weights_header(net, fmts, path, T_STEPS):
    n = net.n
    lines = ["// OTOMATIK URETILDI — export_weights.py (Faz 2 / H1). ELLE DUZENLEME.\n",
             "// Faz 1 sabit-nokta modeli (temporal, W8/V16/decay18) STATIK ap_fixed formatinda.\n",
             "#ifndef NOWA_WEIGHTS_HPP\n#define NOWA_WEIGHTS_HPP\n#include <cstdint>\n\n",
             "namespace nowa {\n\n",
             f"static const int N_IN   = {net.n_in};\n",
             f"static const int N_CH   = {n};\n",
             f"static const int N_OUT  = {NCLS};\n",
             f"static const int N_BLK  = {L};\n",
             f"static const int T_STEPS = {T_STEPS};\n\n",
             "// ap_fixed<W,I> statik formatlar (I = isaret+tamsayi biti; frac = W-I)\n"]
    # format sabitleri
    for i in range(L):
        lines.append(f"// blok {i}\n")
        lines.append(f"static const int W{i}_W={fmts['W'][i].total_bits}, W{i}_I={_iap(fmts['W'][i])};\n")
        lines.append(f"static const int Q{i}_W={fmts['q'][i].total_bits}, Q{i}_I={_iap(fmts['q'][i])};\n")
        lines.append(f"static const int H{i}_W={fmts['h'][i].total_bits}, H{i}_I={_iap(fmts['h'][i])};\n")
        if fmts["u"][i] is not None:
            lines.append(f"static const int U{i}_W={fmts['u'][i].total_bits}, U{i}_I={_iap(fmts['u'][i])};\n")
    lines.append(f"static const int DEC_W={DECAY_BITS}, DEC_I=0;\n")
    lines.append(f"static const int THR_W={fmts['thr'].total_bits}, THR_I={_iap(fmts['thr'])};\n")
    lines.append(f"static const int WO_W={fmts['Wo'].total_bits}, WO_I={_iap(fmts['Wo'])};\n\n")

    # olcekler (scale = 2^-frac) — kod*scale = gercek deger
    def sc(fmt):
        return f"{fmt.scale:.12e}"
    for i in range(L):
        lines.append(f"static const double W{i}_SCALE={sc(fmts['W'][i])};\n")
        lines.append(f"static const double Q{i}_SCALE={sc(fmts['q'][i])};\n")
        lines.append(f"static const double H{i}_SCALE={sc(fmts['h'][i])};\n")
        if fmts["u"][i] is not None:
            lines.append(f"static const double U{i}_SCALE={sc(fmts['u'][i])};\n")
    lines.append(f"static const double DEC_SCALE={sc(fmts['decay'])};\n")
    lines.append(f"static const double THR_SCALE={sc(fmts['thr'])};\n")
    lines.append(f"static const double WO_SCALE={sc(fmts['Wo'])};\n\n")

    # agirlik kodlari (int)
    for i in range(L):
        m_eff = net.n_in if i == 0 else n
        Win = np.asarray(net.blocks[i]["W_in"], dtype=np.float64)[:m_eff, :n]
        codes = fmts["W"][i].to_code(Win)   # (m_eff, n)
        lines.append(f"// W_in[{i}] : {m_eff} x {n}\n")
        lines.append(_emit_int_array(f"W_in_{i}", codes, "int16_t"))
        rho = np.asarray(net.blocks[i]["rho"], dtype=np.float64)[:n]
        a = np.exp(-np.exp(rho)); scc = 1.0 - a
        lines.append(_emit_int_array(f"A_dec_{i}", fmts["decay"].to_code(a), "int32_t"))
        lines.append(_emit_int_array(f"SC_dec_{i}", fmts["decay"].to_code(scc), "int32_t"))
        if net.blocks[i]["use_ln"]:
            g = np.asarray(net.blocks[i]["ln_g"], dtype=np.float64)[:m_eff]
            bb = np.asarray(net.blocks[i]["ln_b"], dtype=np.float64)[:m_eff]
            lines.append(_emit_int_array(f"LN_G_{i}", (g / (2.0 ** -14)).round(), "int32_t"))
            lines.append(_emit_int_array(f"LN_B_{i}", (bb / (2.0 ** -14)).round(), "int32_t"))
    Wo = np.asarray(net.heads[0], dtype=np.float64)[:, :n]
    lines.append(_emit_int_array("W_out", fmts["Wo"].to_code(Wo), "int16_t"))
    b_out = np.asarray(net.b_out[0], dtype=np.float64)
    lines.append(_emit_int_array("B_out", (b_out / (2.0 ** -14)).round(), "int32_t"))
    lines.append("static const double LN_SCALE=6.103515625e-05;  // 2^-14 (LN g/b, b_out)\n")
    lines.append("\n}  // namespace nowa\n#endif\n")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def emit_test_vectors(X, dm, logits, preds, ytrue, path, n_vec=64):
    B, T, C = X.shape
    n_vec = min(n_vec, B)
    Xi = (np.asarray(X)[:n_vec] > 0.5).astype(np.int64)
    lines = ["// OTOMATIK URETILDI — export_weights.py. HLS csim golden referans.\n",
             "#ifndef NOWA_TEST_VECTORS_HPP\n#define NOWA_TEST_VECTORS_HPP\n#include <cstdint>\n\n",
             "namespace nowa {\n\n",
             f"static const int TV_N={n_vec}, TV_T={T}, TV_C={C};\n"]
    dmv = ",".join(str(int(v)) for v in np.asarray(dm).astype(np.int64))
    lines.append(f"static const int8_t TV_DM[{T}]={{{dmv}}};\n")
    # girdi: (n_vec, T, C) 0/1, bit-paketlemeden duz int8 (csim basitligi)
    lines.append(_emit_int_array("TV_X", Xi, "int8_t"))
    lines.append(_emit_int_array("TV_PRED", preds[:n_vec], "int32_t"))
    lines.append(_emit_int_array("TV_TRUE", np.asarray(ytrue)[:n_vec], "int32_t"))
    lg = ",".join(f"{float(v):.9e}" for v in np.asarray(logits)[:n_vec].ravel())
    lines.append(f"static const double TV_LOGIT[{n_vec*logits.shape[1]}]={{{lg}}};\n")
    lines.append(f"static const int TV_NOUT={logits.shape[1]};\n")
    lines.append("\n}  // namespace nowa\n#endif\n")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def main():
    print("=" * 72)
    print("Faz 2 / H1 export — Faz 1 modeli -> STATIK ap_fixed HLS header")
    print("=" * 72)
    net, Xte, yte, dm, T = train_model()
    ranges = calibrate_and_forward(net, Xte, dm, formats=None)
    fmts = build_formats(net, ranges)
    logits, preds = calibrate_and_forward(net, Xte, dm, formats=fmts)
    acc = float((preds == yte).mean())
    print(f"Statik-format sabit-nokta cikarim dogrulugu (temporal): {acc:.4f} "
          f"(sans {1/NCLS:.3f}, N={len(Xte)})")
    print("Statik formatlar (ap_fixed<W,I>):")
    for i in range(L):
        print(f"  blok{i}: W<{fmts['W'][i].total_bits},{_iap(fmts['W'][i])}> "
              f"q<{fmts['q'][i].total_bits},{_iap(fmts['q'][i])}> "
              f"h<{fmts['h'][i].total_bits},{_iap(fmts['h'][i])}>"
              + (f" u<{fmts['u'][i].total_bits},{_iap(fmts['u'][i])}>" if fmts['u'][i] else ""))
    print(f"  decay<{DECAY_BITS},0> thr<{fmts['thr'].total_bits},{_iap(fmts['thr'])}> "
          f"Wo<{fmts['Wo'].total_bits},{_iap(fmts['Wo'])}>")

    wdir = os.path.join(_HERE, "weights")
    os.makedirs(wdir, exist_ok=True)
    emit_weights_header(net, fmts, os.path.join(wdir, "nowa_weights.hpp"), T)
    emit_test_vectors(Xte, dm, logits, preds, yte, os.path.join(wdir, "nowa_test_vectors.hpp"))
    print(f"\nYazildi: {os.path.relpath(os.path.join(wdir,'nowa_weights.hpp'), _ROOT)}")
    print(f"Yazildi: {os.path.relpath(os.path.join(wdir,'nowa_test_vectors.hpp'), _ROOT)}")
    # golden ozet JSON (rapor icin)
    import json
    in_density = float((np.asarray(Xte) > 0.5).mean())
    dec_steps = int(np.asarray(dm).sum())
    json.dump({"acc": acc, "n_vec": min(64, len(Xte)), "n_ch": net.n, "n_in": net.n_in,
               "n_out": NCLS, "L": L, "T": T, "in_density": in_density, "dec_steps": dec_steps,
               "format": {"W": W_BITS, "V": V_BITS, "decay": DECAY_BITS}},
              open(os.path.join(_HERE, "export_summary.json"), "w"), indent=2)
    return acc


if __name__ == "__main__":
    main()
