"""
infer_fxp.py — nicemlenmis (sabit-nokta) spiking_ssm2 ileri-gecis (SADECE CIKARIM).

Float cekirdegi (benchmarks/spiking_ssm2.py) IMPORT eder, DEGISTIRMEZ. Egitilmis bir
SpikingSSM2 ornegini alir, agirliklarini ondan okur, sinif-basi bit-genisligiyle nicemler
ve ileri-gecisi ADIM ADIM (float _forward ile ozdes sira) taklit eder. e-prop/ogrenme YOK.

Nicemlenen degisken siniflari (bkz. prompt bolum 2):
  W (W_in, head Wo)      : agirlik  -> w_bits (int8/6/4)         [DSP 18-bit tarafi]
  V (membran h, aktiv. u): state    -> v_bits (16/12), ic akum. genis
  decay a, sc=(1-a)      : carpan   -> decay_bits (18/16/12, yuksek kesir)
  thr (esik)             : karsilas.-> thr_bits (16)
  girdi spike            : 0/1      -> 1-bit (nicemleme yok, tam)

Membran birikme hatasini FAITHFUL olcmek icin recurrence SIRALI kosar (paralel-tarama
degil): h_t = quant_state( a*h_{t-1} + sc*q_t ). Ic akumulator genis (float64 ~ 48-bit);
store 16-bit'e DOYGUN (saturating) yuvarlanir. cfg=None -> saf float referans (ayni yol).

Sadece sel_dt=False (sabit-Delta baseline) + reset="A" (soft, reset-yok) yolu emule edilir
— egitilmis modeller bu varsayilan rejimde. Diger rejimler bu turun disi (dururst kapsam).
"""
import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import nowa_env as _nowa_env  # noqa: F401,E402
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_BENCH = os.path.normpath(os.path.join(_HERE, "..", "..", "benchmarks"))
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

from snn_gpu import to_np                    # noqa: E402  (backend->numpy)
from .fxp import FxpFormat, choose_format    # noqa: E402


class QuantConfig:
    """Sinif-basi bit-genisligi (asimetrik nicemleme). None -> saf float referans."""

    def __init__(self, w_bits=8, v_bits=16, decay_bits=18, thr_bits=16, act_bits=None):
        self.w_bits = w_bits
        self.v_bits = v_bits
        self.decay_bits = decay_bits
        self.thr_bits = thr_bits
        # aktivasyon (post-LN u) store'u; verilmezse state (v_bits) ile ayni
        self.act_bits = act_bits if act_bits is not None else v_bits

    def tag(self):
        return f"W{self.w_bits}_V{self.v_bits}_D{self.decay_bits}"

    def __repr__(self):
        return (f"QuantConfig(W={self.w_bits}, V={self.v_bits}, "
                f"decay={self.decay_bits}, thr={self.thr_bits}, act={self.act_bits})")


def _layernorm(z, g, b, eps=1e-5):
    """spiking_ssm2.layernorm_fwd ile ayni matematik (float; donanimda yuksek-hassas rsqrt)."""
    mu = z.mean(-1, keepdims=True)
    zc = z - mu
    var = (zc * zc).mean(-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    return g * (zc * inv) + b


def _q(fmt, x):
    return fmt.quantize(x) if fmt is not None else x


def forward_fxp(net, X, dec_mask, cfg=None, head_id=0, collect_stats=False):
    """Nicemlenmis ileri-gecis. Doner: (logits, pred, stats).

    cfg=None ise saf float (sıralı) referans — ayni kod yolu, nicemleme kapali.
    stats: DSP48E2 sinir dogrulamasi (dsp_check) icin maksimum tamsayi-kod buyuklukleri.
    """
    X = np.asarray(to_np(X), dtype=np.float64)
    dm = np.asarray(to_np(dec_mask), dtype=np.float64)
    B, T, _ = X.shape
    n = net.n
    thr = float(net.thr)

    # --- formatlar (per-tensor, ilgili sinif bit-genisligiyle) ---
    if cfg is not None:
        thr_fmt = choose_format(np.array([thr]), cfg.thr_bits, signed=False, headroom=1)
    else:
        thr_fmt = None

    stats = {"w_code": 0, "act_code": 0, "state_code": 0, "decay_code": 0,
             "acc_max": 0.0, "sat_state": 0.0, "sat_acc": 0.0,
             "decay_fmt": None, "state_fmt": None, "w_fmt": None} if collect_stats else None

    cur = np.transpose(X, (1, 0, 2))            # (T,B,m0) — blok-0 girdisi (0/1 spike)
    for i, blk in enumerate(net.blocks):
        m_eff = net.n_in if i == 0 else n
        Win = np.asarray(to_np(blk["W_in"]), dtype=np.float64)[:m_eff, :n]
        use_ln = bool(blk["use_ln"])

        # 1) LayerNorm (i>=1) -> aktivasyon u. blok-0: cur zaten 0/1 spike (1-bit, tam).
        if use_ln:
            g = np.asarray(to_np(blk["ln_g"]), dtype=np.float64)[:m_eff]
            bb = np.asarray(to_np(blk["ln_b"]), dtype=np.float64)[:m_eff]
            u = _layernorm(cur, g, bb)
            act_fmt = choose_format(u, cfg.act_bits, signed=True, headroom=1) if cfg else None
            u = _q(act_fmt, u)
        else:
            u = cur                              # 0/1 spike; nicemleme gereksiz
            act_fmt = None

        # 2) agirlik nicemle + matmul (W x u); urun genis akumulatorde birikir -> q store
        if cfg is not None:
            w_fmt = choose_format(Win, cfg.w_bits, signed=True, headroom=0)
            Win_q = w_fmt.quantize(Win)
        else:
            w_fmt = None
            Win_q = Win
        q = np.einsum("tbm,mn->tbn", u, Win_q)   # (T,B,n)  — akumulator (genis)
        # q store'u state formatinda (accumulator -> V-bit doygun yuvarla)
        q_fmt = choose_format(q, cfg.v_bits, signed=True, headroom=1) if cfg else None
        q = _q(q_fmt, q)

        # 3) decay a = exp(-exp(rho)), sc = 1-a  -> decay formati (yuksek kesir-bit)
        rho = np.asarray(to_np(blk["rho"]), dtype=np.float64)[:n]
        a = np.exp(-np.exp(rho))                 # (n,) in (0,1)
        sc = 1.0 - a
        if cfg is not None:
            # a,sc icin ORTAK format: [0,1] araligi -> isaretsiz, tum bit kesire
            decay_fmt = FxpFormat(cfg.decay_bits, cfg.decay_bits, signed=False)
            a = decay_fmt.quantize(a)
            sc = decay_fmt.quantize(sc)
        else:
            decay_fmt = None

        # 4) SIRALI recurrence (membran birikme hatasini FAITHFUL olcmek icin):
        #    h_t = quant_state( a*h_{t-1} + sc*q_t ). Membran store formati, membranin
        #    GERCEK araligindan (float on-tarama) boyutlanir → V-biti kestikce KESIR-biti
        #    acligiyla birikme hatasi ortaya cikar (esas nokta, prompt tuzak 1). Ic
        #    akumulator genis (float64 ~ 48-bit); store DOYGUN yuvarlanir.
        if cfg is not None:
            hf = np.empty((T, B, n), dtype=np.float64)   # float on-tarama (yalniz aralik icin)
            pf = np.zeros((B, n), dtype=np.float64)
            af = np.exp(-np.exp(rho)); scf = 1.0 - af
            for t in range(T):
                pf = af * pf + scf * np.einsum("bm,mn->bn", u[t], Win_q)
                hf[t] = pf
            mem_fmt = choose_format(hf, cfg.v_bits, signed=True, headroom=1)
        else:
            mem_fmt = None

        h = np.empty((T, B, n), dtype=np.float64)
        prev = np.zeros((B, n), dtype=np.float64)
        for t in range(T):
            acc = a * prev + sc * q[t]           # genis akumulator (48-bit vekili)
            if mem_fmt is not None:
                prev = mem_fmt.quantize(acc)     # V-bit'e doygun yuvarla (membran store)
            else:
                prev = acc
            h[t] = prev

        # 5) spike okuma: s = (h > thr) — thr nicemli, h state formatinda
        thr_q = thr_fmt.quantize(thr) if thr_fmt is not None else thr
        s = (h > thr_q).astype(np.float64)       # 0/1

        # DSP istatistikleri
        if collect_stats and cfg is not None:
            stats["w_code"] = max(stats["w_code"], int(np.max(np.abs(w_fmt.to_code(Win)))))
            if act_fmt is not None:
                stats["act_code"] = max(stats["act_code"], int(np.max(np.abs(act_fmt.to_code(_layernorm(cur, g, bb))))))
            stats["state_code"] = max(stats["state_code"], int(np.max(np.abs(mem_fmt.to_code(h)))))
            stats["decay_code"] = max(stats["decay_code"], int(np.max(np.abs(decay_fmt.to_code(a)))))
            # state x decay akumulator: |a*h + sc*q| gercek-degeri (48-bit'e kod)
            acc_real = np.max(np.abs(a * h[:-1] + sc * q[1:])) if T > 1 else np.max(np.abs(sc * q))
            stats["acc_max"] = max(stats["acc_max"], float(acc_real))
            stats["decay_fmt"] = decay_fmt
            stats["state_fmt"] = mem_fmt
            stats["w_fmt"] = w_fmt

        cur = s

    # --- karar penceresi toplami + head ---
    if collect_stats and stats is not None:
        ndec = float(dm.sum())
        stats["spike_rate"] = float((cur * dm[:, None, None]).sum()
                                    / (B * n * max(ndec, 1)))   # son-blok karar-penceresi yogunlugu
    S = np.einsum("tbn,t->bn", cur, dm)          # (B,n) — spike sayimi (tamsayi)
    Wo = np.asarray(to_np(net.heads[head_id]), dtype=np.float64)[:, :n]
    b_out = np.asarray(to_np(net.b_out[head_id]), dtype=np.float64)
    if cfg is not None:
        wo_fmt = choose_format(Wo, cfg.w_bits, signed=True, headroom=0)
        Wo = wo_fmt.quantize(Wo)
    logits = S @ Wo.T + b_out
    pred = np.argmax(logits, axis=1)
    return logits, pred, stats


def spike_rate_fxp(net, X, dec_mask, cfg=None, head_id=0, batch=256):
    """Nicemlenmis cikarimda son-blok karar-penceresi spike (olay) yogunlugu.
    cfg=None -> float referans. Enerji/olay korunumu A/B'si icin (fxp vs float)."""
    tot, cnt = 0.0, 0
    for i in range(0, len(X), batch):
        _, _, st = forward_fxp(net, X[i:i + batch], dec_mask, cfg, head_id, collect_stats=True)
        b = len(X[i:i + batch])
        tot += st["spike_rate"] * b
        cnt += b
    return tot / max(cnt, 1)


def accuracy_fxp(net, X, Y, dec_mask, cfg=None, head_id=0, batch=256):
    """Nicemlenmis cikarim dogrulugu (Y one-hot). cfg=None -> float referans."""
    Y = np.asarray(to_np(Y))
    true = np.argmax(Y, axis=1)
    hits, tot = 0, 0
    for i in range(0, len(X), batch):
        _, pred, _ = forward_fxp(net, X[i:i + batch], dec_mask, cfg, head_id)
        hits += int((pred == true[i:i + batch]).sum())
        tot += len(pred)
    return hits / max(tot, 1)


# ----------------------------------------------------------------------------
# Self-test: `python -m hw.fixedpoint.infer_fxp` — F1a kabul: yuksek-bit ~0 fark
# ----------------------------------------------------------------------------
def _self_test() -> bool:
    os.environ.setdefault("NOWA_GPU", "0")
    import numpy as _np
    from temporal_task import make_temporal
    from spiking_ssm2 import SpikingSSM2
    from ssm_core import onehot

    ok = True
    NCLS = 5
    Xtr, ytr = make_temporal(n_classes=NCLS, per_class=80, seed=0)
    Xte, yte = make_temporal(n_classes=NCLS, per_class=30, seed=100)
    T = Xtr.shape[1]
    dm = _np.zeros(T, _np.float32); dm[int(T * 0.6):] = 1.0
    Ytr = onehot(ytr, NCLS); Yte = onehot(yte, NCLS)
    net = SpikingSSM2(n_in=Xtr.shape[2], n_out=NCLS, capacity=40, n_blocks=2,
                      thr=1.0, lr=3e-3, seed=0, w_in_gain=2.0, scan="parallel")
    net.grow(40)
    rng = _np.random.default_rng(0)
    for ep in range(8):
        o = rng.permutation(len(Xtr))
        for i in range(0, len(o), 64):
            b = o[i:i + 64]
            net.run(Xtr[b], Ytr[b], dm, learn=True, loss="ce")

    acc_float_core = net.acc(Xte, Yte, dm)                       # cekirdek (paralel-tarama)
    acc_ref = accuracy_fxp(net, Xte, Yte, dm, cfg=None)         # emulator float (sirali)
    cfg32 = QuantConfig(w_bits=32, v_bits=32, decay_bits=32, thr_bits=32)
    acc_32 = accuracy_fxp(net, Xte, Yte, dm, cfg=cfg32)         # 32-bit fxp

    # emulator sirali-float, cekirdek paralel-taramaya ~esit (repo: rel<1e-4)
    t1 = abs(acc_ref - acc_float_core) < 0.02
    print(f"  [{'PASS' if t1 else 'FAIL'}] emulator-float == cekirdek "
          f"({acc_ref:.3f} vs {acc_float_core:.3f})")
    ok &= t1

    # F1a KABUL: 32-bit fxp, float referansla ~0 fark
    t2 = abs(acc_32 - acc_ref) < 1e-6
    print(f"  [{'PASS' if t2 else 'FAIL'}] 32-bit fxp == float-referans "
          f"({acc_32:.4f} vs {acc_ref:.4f}, |d|={abs(acc_32-acc_ref):.2e})")
    ok &= t2

    # cikti-duzeyi ~0 fark (dogruluk degil, ham logit)
    lg_ref, _, _ = forward_fxp(net, Xte[:64], dm, cfg=None)
    lg_32, _, _ = forward_fxp(net, Xte[:64], dm, cfg=cfg32)
    rel = float(_np.max(_np.abs(lg_32 - lg_ref)) / (_np.max(_np.abs(lg_ref)) + 1e-9))
    t3 = rel < 1e-4
    print(f"  [{'PASS' if t3 else 'FAIL'}] 32-bit logit max-rel-fark = {rel:.2e} (< 1e-4)")
    ok &= t3

    # 8-bit agirlik gercekten farkli sonuc uretmeli (nicemleme aktif — trivially-0 degil)
    cfg8 = QuantConfig(w_bits=8, v_bits=16, decay_bits=18, thr_bits=16)
    lg_8, _, _ = forward_fxp(net, Xte[:64], dm, cfg=cfg8)
    d8 = float(_np.max(_np.abs(lg_8 - lg_ref)))
    t4 = d8 > 1e-6
    print(f"  [{'PASS' if t4 else 'FAIL'}] W8/V16/D18 nicemleme aktif (logit sapmasi={d8:.3e} > 0)")
    ok &= t4

    return bool(ok)


if __name__ == "__main__":
    print("=" * 66)
    print("infer_fxp.py — nicemlenmis cikarim emulatoru self-test (F1a)")
    print("=" * 66)
    passed = _self_test()
    print("-" * 66)
    print("INFER_FXP SELF-TEST GECTI" if passed else "INFER_FXP SELF-TEST BASARISIZ")
    print("=" * 66)
    raise SystemExit(0 if passed else 1)
