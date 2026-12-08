"""
dsp_check.py — F1d: DSP48E2 (18x27 + 48-bit akumulator) eslemesi dogrulamasi.

DSP48E2 tek imzali carpim: bir operand <=18-bit (B), digeri <=27-bit (A); urun 48-bit
akumulatore (P) birikir. Kritik carpimlar bu sinirlara OTURMALI (aksi -> ekstra DSP/LUT).

Kritik carpimlar (spiking_ssm2 cikarim):
  (1) state x decay :  h (V-bit imzali)  x  a (decay-bit isaretsiz)
        eslme: h -> B(18-bit imzali), a -> A(27-bit)  (a isaretsiz, A'da bol yer)
        recurrence yalniz 2 carpim toplar (a*h + sc*q) -> akumulator rahat.
  (2) W x aktivasyon:  W (w-bit imzali)  x  u (blok0: 0/1 spike; blok>0: V-bit aktiv.)
        eslme: W -> B(18-bit), u -> A(27-bit); projeksiyon m_in terim toplar
        -> akumulator = sum_{m_in} (W_code * u_code), 48-bit'e sigmali (esas risk).

DOGRULAMA: (a) operand kodlari 18/27-bit imzali araliga sigar; (b) en-kotu akumulator
< 2^47 (48-bit imzali); (c) tasma DOYGUN (saturating) ele alinir, sessiz sarma YOK.

Kosum: PYTHONIOENCODING=utf-8 NOWA_GPU=0 python -m hw.fixedpoint.dsp_check
"""
import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import nowa_env as _nowa_env  # noqa: F401,E402
import os
import sys

import numpy as np

os.environ.setdefault("NOWA_GPU", "0")
_HERE = os.path.dirname(os.path.abspath(__file__))
_BENCH = os.path.normpath(os.path.join(_HERE, "..", "..", "benchmarks"))
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

from .fxp import FxpFormat, DSP_A_BITS, DSP_B_BITS, DSP_ACC_BITS   # noqa: E402
from .infer_fxp import QuantConfig, forward_fxp                    # noqa: E402


def _bits_signed(code_mag):
    """|code| degerini tutmak icin gereken IMZALI bit sayisi (isaret dahil)."""
    if code_mag <= 0:
        return 1
    return int(np.ceil(np.log2(code_mag + 1))) + 1


def _train_model():
    from temporal_task import make_temporal
    from spiking_ssm2 import SpikingSSM2
    from ssm_core import onehot
    NCLS = 6
    Xtr, ytr = make_temporal(n_classes=NCLS, per_class=100, seed=0)
    Xte, _ = make_temporal(n_classes=NCLS, per_class=30, seed=100)
    T = Xtr.shape[1]
    dm = np.zeros(T, np.float32); dm[int(T * 0.6):] = 1.0
    Ytr = onehot(ytr, NCLS)
    net = SpikingSSM2(n_in=Xtr.shape[2], n_out=NCLS, capacity=48, n_blocks=2,
                      thr=1.0, lr=3e-3, seed=0, w_in_gain=2.0, scan="parallel")
    net.grow(48)
    rng = np.random.default_rng(0)
    for _ in range(8):
        o = rng.permutation(len(Xtr))
        for i in range(0, len(o), 64):
            b = o[i:i + 64]
            net.run(Xtr[b], Ytr[b], dm, learn=True, loss="ce")
    return net, Xte, dm


def _self_test() -> bool:
    ok = True
    print(f"DSP48E2 sinirlari: A={DSP_A_BITS}-bit, B={DSP_B_BITS}-bit imzali, "
          f"akumulator={DSP_ACC_BITS}-bit")
    net, Xte, dm = _train_model()
    cfg = QuantConfig(w_bits=8, v_bits=16, decay_bits=18, thr_bits=16)   # muhafazakar hedef
    _, _, st = forward_fxp(net, Xte[:128], dm, cfg=cfg, collect_stats=True)

    w_code, act_code = st["w_code"], st["act_code"]
    state_code, decay_code = st["state_code"], st["decay_code"]
    wb = _bits_signed(w_code); ab = _bits_signed(act_code)
    sb = _bits_signed(state_code); db = _bits_signed(decay_code)
    print(f"\nOlculen maks operand kodlari (gercek ileri-gecis):")
    print(f"  W (agirlik)   : |kod|<={w_code:>7}  -> {wb:>2}-bit imzali")
    print(f"  u (aktivasyon): |kod|<={act_code:>7}  -> {ab:>2}-bit imzali")
    print(f"  h (state)     : |kod|<={state_code:>7}  -> {sb:>2}-bit imzali")
    print(f"  a (decay)     : |kod|<={decay_code:>7}  -> {db:>2}-bit imzali (isaretsiz {cfg.decay_bits}-bit)")

    # (1) state x decay: h -> B(18), a -> A(27)
    t1 = (sb <= DSP_B_BITS) and (db <= DSP_A_BITS)
    print(f"\n[{'PASS' if t1 else 'FAIL'}] (1) state x decay: h={sb}-bit -> B({DSP_B_BITS}), "
          f"a={db}-bit -> A({DSP_A_BITS})  {'sigar' if t1 else 'SIGMAZ'}")
    ok &= t1

    # (2) W x aktivasyon: W -> B(18), u -> A(27)
    t2 = (wb <= DSP_B_BITS) and (ab <= DSP_A_BITS)
    print(f"[{'PASS' if t2 else 'FAIL'}] (2) W x aktiv.: W={wb}-bit -> B({DSP_B_BITS}), "
          f"u={ab}-bit -> A({DSP_A_BITS})  {'sigar' if t2 else 'SIGMAZ'}")
    ok &= t2

    # (3) projeksiyon akumulatoru: sum_{m_in}(W_code * u_code) < 2^47
    m_in = max(net.n_in, net.n)                       # en-kotu fan-in
    acc_proj = m_in * w_code * max(act_code, 1)       # en-kotu tamsayi akumulator
    acc_proj_bits = _bits_signed(acc_proj)
    t3 = acc_proj_bits <= DSP_ACC_BITS
    print(f"[{'PASS' if t3 else 'FAIL'}] (3) projeksiyon akum.: m_in={m_in} x {w_code} x {max(act_code,1)} "
          f"= {acc_proj:,} -> {acc_proj_bits}-bit (<= {DSP_ACC_BITS})  "
          f"pay={DSP_ACC_BITS-acc_proj_bits} bit")
    ok &= t3

    # (4) recurrence akumulatoru: a*h + sc*q (2 terim), decay-frac hizalamasiyla
    #     her terim <= decay_code * state_code; 2 terim toplami
    acc_rec = 2 * decay_code * state_code
    acc_rec_bits = _bits_signed(acc_rec)
    t4 = acc_rec_bits <= DSP_ACC_BITS
    print(f"[{'PASS' if t4 else 'FAIL'}] (4) recurrence akum.: 2 x {decay_code} x {state_code} "
          f"= {acc_rec:,} -> {acc_rec_bits}-bit (<= {DSP_ACC_BITS})  "
          f"pay={DSP_ACC_BITS-acc_rec_bits} bit")
    ok &= t4

    # (5) decay 18-bit ISARETSIZ, DSP B 18-bit IMZALI'ya sigmaz; A(27)'ye yonlendirme SART
    decay_unsigned_bits = cfg.decay_bits
    fits_B_signed = decay_unsigned_bits <= DSP_B_BITS - 1
    t5 = (not fits_B_signed) and (decay_unsigned_bits <= DSP_A_BITS)
    print(f"[{'PASS' if t5 else 'FAIL'}] (5) decay {decay_unsigned_bits}-bit isaretsiz: "
          f"B({DSP_B_BITS}-imzali)'ya {'sigar' if fits_B_signed else 'SIGMAZ'} "
          f"-> A({DSP_A_BITS})'ye yonlendir (dogru esleme)")
    ok &= t5

    # (6) tasma DOYGUN (saturating), sessiz SARMA yok — 48-bit store testi
    fmt = FxpFormat(total_bits=16, frac_bits=8, signed=True)   # aralik ~[-128,127.996]
    over = np.array([1e6, -1e6, 50.0])
    q = fmt.quantize(over)
    t6 = (q[0] == fmt.max_val) and (q[1] == fmt.min_val) and (q[2] == 50.0)
    print(f"[{'PASS' if t6 else 'FAIL'}] (6) tasma saturating: {over} -> {q} "
          f"(kenetlendi, sarmadi)")
    ok &= t6

    return bool(ok)


if __name__ == "__main__":
    print("=" * 72)
    print("dsp_check.py — DSP48E2 18x27 + 48-bit akumulator eslemesi (F1d)")
    print("=" * 72)
    passed = _self_test()
    print("-" * 72)
    print("DSP ESLEME DOGRULANDI" if passed else "DSP ESLEME BASARISIZ")
    print("=" * 72)
    raise SystemExit(0 if passed else 1)
