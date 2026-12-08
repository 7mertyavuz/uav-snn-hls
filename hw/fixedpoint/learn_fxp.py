"""
learn_fxp.py — Faz 4 / P4a: sabit-nokta e-prop OGRENME emulatoru (cihazda ogrenme).

Faz 1 `infer_fxp.py` CIKARIM emulatorunun OGRENME muadili. Float e-prop cekirdegini
(`spiking_ssm2.run(learn=True)`) IMPORT eder ve AYNA'lar, DEGISTIRMEZ. e-prop geri-yolunu
donanim-dostu **ileri uygunluk-izi (forward eligibility)** biciminde kurar ve **sabit-noktada**
nicemler: uygunluk izi + agirlik guncellemesi asimetrik formatta.

--- Neden ileri-eligibility (donanim-dururstlugu) ---
Bellec 2020 e-prop: dW_ij = Σ_t L_j(t)·ē_ij(t). Bu modelde (diagonal-SSM, sel_dt=False, reset=A,
blok-0 LN'siz) recurrence LINEER:  h_j(t) = a_j·h_j(t-1) + sc_j·q_j(t),  q_j = Σ_i u_i·W_in[i,j].
  * Ileri uygunluk izi:  e_ij(t) = a_j·e_ij(t-1) + sc_j·u_i(t)   (SINAPS-yerel, ileri-zaman)
  * Ogrenme sinyali   :  L_j(t) = d_out_j(t)·psi_j(t)            (readout hatasi × pseudo-turev)
  * Gradyan           :  dW_in[i,j] = Σ_t L_j(t)·e_ij(t)
Bu, cekirdegin ADJOINT (ters-zaman) gradyaniyla MATEMATIKSEL OZDES (self-test kanitlar), ama
BPTT-graf yok → canli/buyuyen aga uyumlu, on-chip. **e_ij izi sinaps-basi 1 deger** → F1c'nin
"eligibility kapasiteyi ~yariya boler" maliyeti tam bu dizidir (P4b olcer).

--- Nicemlenen yeni degiskenler (cikarim uzeri) ---
  elig_bits : uygunluk izi e_ij      -> YENI KRITIK degisken (iz-birikim hatasi; V'nin ogrenme muadili)
  dw_bits   : agirlik guncellemesi Δw -> gradyan/guncelleme datapath cozunurlugu
  w_bits/v_bits/decay_bits/thr_bits : ileri-yol (Faz 1 ile ayni anlam)
rho (decay, O(n)) gradyani ucuz adjoint ile; O(n^2) W_in eligibility ile (bellek-baskin kalem).

Float cekirdek DOKUNULMAZ (spiking_ssm2 yalniz import+okuma). Izole (hw/fixedpoint/).
Kosum: PYTHONIOENCODING=utf-8 NOWA_GPU=0 python -m hw.fixedpoint.learn_fxp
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

from .fxp import FxpFormat, choose_format          # noqa: E402

HI = 24   # izolasyon taramasinda "yuksek/etkisiz" bit-genisligi


class LearnConfig:
    """Ogrenme datapath'i bit-genisligi. Alan None -> o eksen float (nicemleme kapali)."""

    def __init__(self, w_bits=8, v_bits=16, decay_bits=18, thr_bits=16,
                 elig_bits=16, dw_bits=16):
        self.w_bits = w_bits
        self.v_bits = v_bits
        self.decay_bits = decay_bits
        self.thr_bits = thr_bits
        self.elig_bits = elig_bits      # uygunluk izi (YENI kritik)
        self.dw_bits = dw_bits          # agirlik guncellemesi Δw

    def tag(self):
        return f"W{self.w_bits}/V{self.v_bits}/D{self.decay_bits}/E{self.elig_bits}/dW{self.dw_bits}"

    def __repr__(self):
        return f"LearnConfig({self.tag()})"


def _qfmt(x, bits, signed=True, headroom=1):
    return choose_format(np.asarray(x), bits, signed=signed, headroom=headroom) if bits else None


def _q(fmt, x):
    return fmt.quantize(x) if fmt is not None else x


# ---------------------------------------------------------------------------
# Adam (cekirdegin _adam ile OZDES: b1=0.9,b2=0.999,eps=1e-8, clip yok)
# ---------------------------------------------------------------------------
class _Adam:
    def __init__(self, shape):
        self.m = np.zeros(shape, np.float64)
        self.v = np.zeros(shape, np.float64)
        self.t = 0

    def step(self, w, g, lr):
        self.t += 1
        b1, b2, e = 0.9, 0.999, 1e-8
        self.m[:] = b1 * self.m + (1 - b1) * g
        self.v[:] = b2 * self.v + (1 - b2) * (g * g)
        w -= lr * (self.m / (1 - b1 ** self.t)) / (np.sqrt(self.v / (1 - b2 ** self.t)) + e)
        return w


class FxpLearner:
    """Tek-blok diagonal-SSM + readout icin sabit-nokta e-prop ogrenme emulatoru.
    Bir SpikingSSM2(n_blocks=1) baslangic agirliklarindan (post-grow) baslar; cfg=None -> float
    ayna (cekirdek run() ile ~ozdes yorunge). Cekirdek DEGISMEZ; yalniz init agirliklar okunur."""

    def __init__(self, init, thr=1.0, gamma=0.3, lr=3e-3, cfg=None):
        self.W_in = np.array(init["W_in"], np.float64)     # (M, n)
        self.rho = np.array(init["rho"], np.float64)       # (n,)
        self.Wo = np.array(init["Wo"], np.float64)         # (NOUT, n)
        self.b_out = np.array(init["b_out"], np.float64)   # (NOUT,)
        self.M, self.n = self.W_in.shape
        self.thr, self.gamma, self.lr = float(thr), float(gamma), lr
        self.cfg = cfg
        self.aW = _Adam(self.W_in.shape); self.aR = _Adam(self.rho.shape)
        self.aO = _Adam(self.Wo.shape); self.aB = _Adam(self.b_out.shape)
        # sabit formatlar (aralik-bagimsiz): decay [0,1], thr; agirlik/eligibility calisma-aninda
        if cfg is not None:
            self.decay_fmt = FxpFormat(cfg.decay_bits, cfg.decay_bits, signed=False) if cfg.decay_bits else None
            self.thr_fmt = _qfmt([thr], cfg.thr_bits, signed=False, headroom=1) if cfg.thr_bits else None
        else:
            self.decay_fmt = self.thr_fmt = None
        self._quantize_weights()

    def _quantize_weights(self):
        if self.cfg is None:
            return
        wf = _qfmt(self.W_in, self.cfg.w_bits, signed=True, headroom=0) if self.cfg.w_bits else None
        of = _qfmt(self.Wo, self.cfg.w_bits, signed=True, headroom=0) if self.cfg.w_bits else None
        self.W_in = _q(wf, self.W_in); self.Wo = _q(of, self.Wo)

    # -- ileri-yol (nicemli): h, s, psi + gerekli ara degerler --
    def _forward(self, X, dm):
        cfg = self.cfg
        u = np.transpose(np.asarray(X, np.float64), (1, 0, 2))   # (T,B,M) blok-0 girdi 0/1
        T, B, _ = u.shape
        a = np.exp(-np.exp(self.rho)); sc = 1.0 - a
        if self.decay_fmt is not None:
            a = self.decay_fmt.quantize(a); sc = self.decay_fmt.quantize(sc)
        q = np.einsum("tbm,mn->tbn", u, self.W_in)
        if cfg is not None and cfg.v_bits:
            q = _q(_qfmt(q, cfg.v_bits, signed=True, headroom=1), q)
        # membran store formati (float on-tarama araligindan) — Faz 1 infer_fxp deseni
        mem_fmt = None
        if cfg is not None and cfg.v_bits:
            hf = np.empty((T, B, self.n)); pf = np.zeros((B, self.n))
            for t in range(T):
                pf = a * pf + sc * q[t]; hf[t] = pf
            mem_fmt = choose_format(hf, cfg.v_bits, signed=True, headroom=1)
        h = np.empty((T, B, self.n)); prev = np.zeros((B, self.n))
        for t in range(T):
            acc = a * prev + sc * q[t]
            prev = mem_fmt.quantize(acc) if mem_fmt is not None else acc
            h[t] = prev
        thr_q = self.thr_fmt.quantize(self.thr) if self.thr_fmt is not None else self.thr
        s = (h > thr_q).astype(np.float64)
        psi = (self.gamma / self.thr) * np.clip(1 - np.abs(h - thr_q) / self.thr, 0, None)
        return u, q, a, sc, h, s, psi

    def logits(self, X, dm):
        _, _, _, _, _, s, _ = self._forward(X, dm)
        S = np.einsum("tbn,t->bn", s, dm)
        return S @ self.Wo.T + self.b_out

    def accuracy(self, X, Y, dm, batch=256):
        true = np.argmax(np.asarray(Y), 1); hits = 0
        for i in range(0, len(X), batch):
            lg = self.logits(X[i:i + batch], dm)
            hits += int((np.argmax(lg, 1) == true[i:i + batch]).sum())
        return hits / len(X)

    # -- bir mini-batch e-prop guncellemesi (ileri-eligibility, nicemli) --
    def train_batch(self, X, Y, dm):
        cfg = self.cfg
        u, q, a, sc, h, s, psi = self._forward(X, dm)
        T, B, _ = u.shape
        S = np.einsum("tbn,t->bn", s, dm)
        logits = S @ self.Wo.T + self.b_out
        z = logits - logits.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        dlog = (p - np.asarray(Y, np.float64)) / B
        dWo = dlog.T @ S; db = dlog.sum(0)
        dS = dlog @ self.Wo                                   # (B,n)
        d_out = dm[:, None, None] * dS[None, :, :]            # (T,B,n) ogrenme sinyali
        dh_up = d_out * psi                                   # L_j(t)

        # --- W_in gradyani: ILERI UYGUNLUK IZI (nicemli e), donanim-dostu ---
        elig_fmt = None
        if cfg is not None and cfg.elig_bits:
            # e_ij (blok-0 u>=0) araligi [0,1] -> isaretsiz, tum-kesir; headroom 1 (guvenli)
            elig_fmt = FxpFormat(cfg.elig_bits, cfg.elig_bits - 1, signed=False)
        e = np.zeros((B, self.M, self.n))
        dW_in = np.zeros((self.M, self.n))
        for t in range(T):
            e = a[None, None, :] * e + sc[None, None, :] * u[t][:, :, None]
            if elig_fmt is not None:
                e = elig_fmt.quantize(e)                      # <-- UYGUNLUK IZI nicemleme (kritik)
            dW_in += (e * dh_up[t][:, None, :]).sum(0)

        # --- rho gradyani: adjoint (O(n) ucuz; float/decay hassas) ---
        g = np.zeros((B, self.n)); gseq = np.empty((T, B, self.n))
        for t in range(T - 1, -1, -1):
            g = dh_up[t] + a * g; gseq[t] = g
        h_prev = np.concatenate([np.zeros((1, B, self.n)), h[:-1]], 0)
        drho = (gseq * (h_prev - q)).sum((0, 1)) * (a * np.log(np.clip(a, 1e-12, None)))

        # --- Δw datapath nicemleme (dw_bits): uygulanan agirlik-guncelleme cozunurlugu ---
        W_old = self.W_in.copy()
        self.aW.step(self.W_in, dW_in, self.lr)
        if cfg is not None and cfg.dw_bits:
            delta = self.W_in - W_old
            dwf = choose_format(delta, cfg.dw_bits, signed=True, headroom=1)
            self.W_in = W_old + dwf.quantize(delta)          # Δw izgarasina nicemle
        self.aR.step(self.rho, drho, self.lr)
        self.aO.step(self.Wo, dWo, self.lr)
        self.aB.step(self.b_out, db, self.lr)
        # store agirliklari w_bits izgarasina (donanim store)
        self._quantize_weights()
        return float((np.argmax(logits, 1) == np.argmax(np.asarray(Y), 1)).mean())


# ---------------------------------------------------------------------------
# egitim surumleri (ayni init + ayni batch sirasi → adil fxp-vs-float)
# ---------------------------------------------------------------------------
def _snapshot_init(net):
    return {"W_in": np.array(net.blocks[0]["W_in"][:net.n_in, :net.n]),
            "rho": np.array(net.blocks[0]["rho"][:net.n]),
            "Wo": np.array(net.heads[0][:, :net.n]),
            "b_out": np.array(net.b_out[0])}


def train_learner(init, Xtr, Ytr, Xte, Yte, dm, cfg, epochs=20, lr=3e-3, seed=0,
                  thr=1.0, gamma=0.3, batch=64):
    """FxpLearner'i (cfg=None float ayna / cfg fxp) egit; test acc yorungesi dondur."""
    lrn = FxpLearner(init, thr=thr, gamma=gamma, lr=lr, cfg=cfg)
    rng = np.random.default_rng(seed)
    traj = [lrn.accuracy(Xte, Yte, dm)]
    for ep in range(epochs):
        o = rng.permutation(len(Xtr))
        for i in range(0, len(o), batch):
            b = o[i:i + batch]
            lrn.train_batch(Xtr[b], Ytr[b], dm)
        traj.append(lrn.accuracy(Xte, Yte, dm))
    return lrn, traj


# ---------------------------------------------------------------------------
# Self-test: eligibility == adjoint (matematik) + float-ayna ogreniyor
# ---------------------------------------------------------------------------
def _self_test():
    from temporal_task import make_temporal
    from spiking_ssm2 import SpikingSSM2
    from ssm_core import onehot
    ok = True
    NCLS, n = 5, 40
    Xtr, ytr = make_temporal(n_classes=NCLS, n_ch=64, T=40, per_class=40, seed=0)
    Xte, yte = make_temporal(n_classes=NCLS, n_ch=64, T=40, per_class=20, seed=100)
    T = Xtr.shape[1]
    dm = np.zeros(T); dm[int(T * 0.6):] = 1.0
    Ytr = onehot(ytr, NCLS); Yte = onehot(yte, NCLS)

    net = SpikingSSM2(n_in=Xtr.shape[2], n_out=NCLS, capacity=n, n_blocks=1,
                      thr=1.0, lr=3e-3, seed=0, w_in_gain=2.0, scan="parallel")
    net.grow(n)
    init = _snapshot_init(net)

    # 1) eligibility gradyani == cekirdek adjoint gradyani (tek batch, float)
    lrn = FxpLearner(init, cfg=None, lr=3e-3)
    Xb, Yb = Xtr[:32], Ytr[:32]
    u, q, a, sc, h, s, psi = lrn._forward(Xb, dm)
    Tt, B, _ = u.shape
    S = np.einsum("tbn,t->bn", s, dm)
    logits = S @ lrn.Wo.T + lrn.b_out
    z = logits - logits.max(1, keepdims=True); pp = np.exp(z); pp /= pp.sum(1, keepdims=True)
    dlog = (pp - Yb) / B
    d_out = dm[:, None, None] * (dlog @ lrn.Wo)[None, :, :]; dh_up = d_out * psi
    e = np.zeros((B, lrn.M, lrn.n)); dW_elig = np.zeros((lrn.M, lrn.n))
    for t in range(Tt):
        e = a[None, None, :] * e + sc[None, None, :] * u[t][:, :, None]
        dW_elig += (e * dh_up[t][:, None, :]).sum(0)
    g = np.zeros((B, lrn.n)); gseq = np.empty((Tt, B, lrn.n))
    for t in range(Tt - 1, -1, -1):
        g = dh_up[t] + a * g; gseq[t] = g
    dW_adj = np.einsum("tbm,tbn->mn", u, gseq * sc)
    rel = float(np.max(np.abs(dW_elig - dW_adj)) / (np.max(np.abs(dW_adj)) + 1e-12))
    t1 = rel < 1e-9
    print(f"  [{'PASS' if t1 else 'FAIL'}] eligibility gradyani == adjoint (rel-fark {rel:.2e} < 1e-9)")
    ok &= t1

    # 2) float-ayna ogreniyor (temporal'i sans ustune) + cekirdek run() ile yakin
    _, traj = train_learner(init, Xtr, Ytr, Xte, Yte, dm, cfg=None, epochs=18, seed=0)
    acc_fx_float = traj[-1]
    rng = np.random.default_rng(0)
    for _ in range(18):
        o = rng.permutation(len(Xtr))
        for i in range(0, len(o), 64):
            b = o[i:i + 64]
            net.run(Xtr[b], Ytr[b], dm, learn=True, loss="ce")
    acc_core = net.acc(Xte, Yte, dm)
    t2 = acc_fx_float > 0.6 and abs(acc_fx_float - acc_core) < 0.15
    print(f"  [{'PASS' if t2 else 'FAIL'}] float-ayna ogreniyor ({acc_fx_float:.3f}) ~ cekirdek run() "
          f"({acc_core:.3f})  (sans {1/NCLS:.2f})")
    ok &= t2
    return bool(ok)


if __name__ == "__main__":
    print("=" * 70)
    print("learn_fxp.py — sabit-nokta e-prop ogrenme emulatoru self-test (P4a)")
    print("=" * 70)
    passed = _self_test()
    print("-" * 70)
    print("LEARN_FXP SELF-TEST GECTI" if passed else "LEARN_FXP SELF-TEST BASARISIZ")
    print("=" * 70)
    raise SystemExit(0 if passed else 1)
