"""
snn_gpu — backend-agnostik ScaledSNN (CuPy GPU ya da NumPy fallback).

T7 (docs/history/GELISTIRME_PLANI_v3.md): gerçek SHD/DVS ölçeğinde CPU yetersiz (probe_shd:
augmentation'lı büyük ağ CPU'da öğrenemedi — darboğaz compute). Two-pass e-prop
tümüyle matmul-ağırlıklı (uygunluk-izi tensörü kurulmaz), bu yüzden GPU'ya neredeyse
bire bir taşınır: `np` yerine `xp` (cupy varsa cupy, yoksa numpy).

Tasarım kararları (CuPy risklerini azaltmak için):
  - RNG HOST'ta (numpy): ağırlık init + permütasyon numpy ile, sonra xp'ye taşınır.
    Böylece cupy.random API farklarına bağımlılık yok; matematik CPU/GPU'da özdeş.
  - Ağır iş (matmul, elementwise, iki-geçiş) xp'de → GPU'da.
  - `snn_scaled.ScaledSNN` ile AYNI matematik (tests_equiv oradaki CPU çekirdeğini
    doğruluyor); bu port onu xp ile birebir tekrar eder. numpy-fallback modunda
    davranış ScaledSNN ile aynı olmalı.

Kullanım:
    NOWA_GPU=1 python train_shd_gpu.py   # cupy dener; yoksa otomatik numpy'a düşer
    NOWA_GPU=0 python ...                # zorla numpy (doğrulama/CPU)
"""
import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
import os

import numpy as np

_WANT_GPU = os.environ.get("NOWA_GPU", "1") != "0"
try:
    if not _WANT_GPU:
        raise ImportError
    import cupy as xp
    _GPU = True
except Exception:
    import numpy as xp
    _GPU = False

F = xp.float32


def backend_name():
    return "cupy(GPU)" if _GPU else "numpy(CPU)"


def to_xp(a):
    """NumPy dizisini aktif backend'e taşı (cupy'de GPU'ya kopyalar)."""
    return xp.asarray(a, dtype=F)


def to_np(a):
    """Aktif backend dizisini NumPy'a getir (sonuç/kayıt için)."""
    return xp.asnumpy(a) if _GPU else np.asarray(a)


def relu(x):
    return xp.maximum(x, F(0.0))


class ScaledSNNGPU:
    """ScaledSNN'in backend-agnostik hali (bkz. snn_scaled.ScaledSNN)."""

    def __init__(self, n_in, n_out, capacity, n_heads=1,
                 tau_m=20.0, tau_out=20.0, thr=0.6, gamma=0.3, lr=5e-3, seed=0,
                 w_in_gain=1.0, w_rec_gain=0.2):
        self.gin, self.grec = w_in_gain, w_rec_gain
        self.n_in, self.n_out, self.cap = n_in, n_out, capacity
        self.alpha = F(np.exp(-1 / tau_m))
        self.kappa = F(np.exp(-1 / tau_out))
        self.thr, self.gamma, self.lr = F(thr), F(gamma), lr
        self.rng = np.random.default_rng(seed)          # HOST rng
        npre = n_in + capacity
        self.W = xp.zeros((capacity, npre), dtype=F)
        self.heads = [xp.zeros((n_out, capacity), dtype=F) for _ in range(n_heads)]
        self.mW = xp.zeros_like(self.W); self.vW = xp.zeros_like(self.W)
        self.mH = [xp.zeros_like(h) for h in self.heads]
        self.vH = [xp.zeros_like(h) for h in self.heads]
        self.tW = 0
        self.tH = [0] * n_heads
        self.n = 0

    def grow(self, k, n_frozen=0):
        for _ in range(k):
            if self.n >= self.cap:
                break
            idx = self.n
            n_now = idx + 1
            s_in = self.gin / np.sqrt(self.n_in)
            s_rec = self.grec / np.sqrt(max(self.cap, 1))
            # HOST'ta üret, xp'ye taşı
            self.W[idx, :self.n_in] = to_xp(self.rng.normal(0, s_in, self.n_in))
            self.W[idx, self.n_in:self.n_in + n_now] = to_xp(
                self.rng.normal(0, s_rec, n_now))
            self.W[:n_now, self.n_in + idx] = to_xp(self.rng.normal(0, s_rec, n_now))
            if n_frozen > 0:
                self.W[:n_frozen, self.n_in + idx] = 0.0
            self.W[idx, self.n_in + idx] = 0.0
            for h in self.heads:
                h[:, idx] = 0.0
            self.n = n_now

    def _adam(self, w, g, m, v, t):
        b1, b2, e = F(0.9), F(0.999), F(1e-8)
        m[:] = b1 * m + (1 - b1) * g
        v[:] = b2 * v + (1 - b2) * (g * g)
        w -= F(self.lr) * (m / (1 - b1 ** t)) / (xp.sqrt(v / (1 - b2 ** t)) + e)

    def run(self, X, target, dec_mask, head_id=0, learn=True, n_frozen=0,
            head_only=False, loss="mse"):
        X = xp.asarray(X, dtype=F)
        target = xp.asarray(target, dtype=F)
        B, T, _ = X.shape
        n, nin = self.n, self.n_in
        a, k, thr, g = self.alpha, self.kappa, self.thr, self.gamma
        Wact = self.W[:n, :nin + n]
        Wo = self.heads[head_id][:, :n]

        v = xp.zeros((B, n), dtype=F); z = xp.zeros((B, n), dtype=F)
        y = xp.zeros((B, self.n_out), dtype=F)
        zbar = xp.zeros((B, nin + n), dtype=F)
        zbo = xp.zeros((B, n), dtype=F)
        yacc = xp.zeros((B, self.n_out), dtype=F)

        psi_s = xp.empty((T, B, n), dtype=F) if learn else None
        zbar_s = xp.empty((T, B, nin + n), dtype=F) if learn else None
        err_s = xp.empty((T, B, self.n_out), dtype=F) if learn else None
        zbo_s = xp.empty((T, B, n), dtype=F) if learn else None
        dWo = xp.zeros((self.n_out, n), dtype=F)

        for t in range(T):
            pre = xp.concatenate([X[:, t, :], z], axis=1)
            v = a * v + pre @ Wact.T - z * thr
            z = (v > thr).astype(F)
            zbar = a * zbar + pre
            y = k * y + z @ Wo.T
            m = dec_mask[t]
            if m:
                yacc += y
            if learn:
                psi_s[t] = (g / thr) * relu(1 - xp.abs(v - thr) / thr)
                zbar_s[t] = zbar
                zbo = k * zbo + z
                zbo_s[t] = zbo
                if loss != "ce":
                    err = (y - target) * F(m)
                    err_s[t] = err
                    dWo += err.T @ zbo

        if learn:
            if loss == "ce":
                p = xp.exp(yacc - yacc.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                err_read = (p - target)
                for t in range(T):
                    e = err_read * F(dec_mask[t])
                    err_s[t] = e
                    if dec_mask[t]:
                        dWo += e.T @ zbo_s[t]
            if not head_only:
                dW = xp.zeros((n, nin + n), dtype=F)
                G = xp.zeros((B, n), dtype=F)
                for t in range(T - 1, -1, -1):
                    G = err_s[t] @ Wo + k * G
                    dW += (G * psi_s[t]).T @ zbar_s[t]
                dW /= F(B)
                if n_frozen > 0:
                    dW[:n_frozen, :] = 0.0
                dW[xp.arange(n), nin + xp.arange(n)] = 0.0
                self.tW += 1
                self._adam(self.W[:n, :nin + n], dW,
                           self.mW[:n, :nin + n], self.vW[:n, :nin + n], self.tW)
            dWo /= F(B)
            self.tH[head_id] += 1
            self._adam(self.heads[head_id][:, :n], dWo,
                       self.mH[head_id][:, :n], self.vH[head_id][:, :n],
                       self.tH[head_id])

        pred = xp.argmax(yacc, axis=1)
        true = xp.argmax(target, axis=1)
        return float((pred == true).mean()), pred

    def features(self, X, dec_mask):
        X = xp.asarray(X, dtype=F)
        B, T, _ = X.shape
        n, nin = self.n, self.n_in
        a, k, thr = self.alpha, self.kappa, self.thr
        Wact = self.W[:n, :nin + n]
        v = xp.zeros((B, n), dtype=F); z = xp.zeros((B, n), dtype=F)
        zbo = xp.zeros((B, n), dtype=F); f = xp.zeros((B, n), dtype=F)
        for t in range(T):
            pre = xp.concatenate([X[:, t, :], z], axis=1)
            v = a * v + pre @ Wact.T - z * thr
            z = (v > thr).astype(F)
            zbo = k * zbo + z
            if dec_mask[t]:
                f += zbo
        return f

    def prune(self, dead_idx):
        """Apoptoz: verilen (host int dizi) nöronları sustur (head + rec-çıkış 0)."""
        if len(dead_idx) == 0:
            return
        d = xp.asarray(np.asarray(dead_idx, dtype=np.int64))
        self.W[d, :] = 0.0
        self.W[:self.n, self.n_in + d] = 0.0
        for h in self.heads:
            h[:, d] = 0.0

    def acc(self, X, target, dec_mask, head_id=0, batch=500):
        hits, tot = 0, 0
        for i in range(0, len(X), batch):
            a, _ = self.run(X[i:i + batch], target[i:i + batch], dec_mask,
                            head_id, learn=False)
            hits += a * len(X[i:i + batch]); tot += len(X[i:i + batch])
        return hits / tot
