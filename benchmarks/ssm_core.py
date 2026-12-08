"""
ssm_core — Yol 2 / M0: diagonal LİNEER SSM çekirdeği (spike YOK).

Amaç (docs/history/YOL2_SPIKING_SSM_TASARIM.md, M0): recurrence'ı diagonal, lineer, sürekli-zaman
parametrizasyonlu bir state yapmak. Lineer state → gradyan KESİN ve KARARLI (naif-BPTT'nin
patlayan/sönen gradyanının aksine). Spike + reset ayrı bir çıktı-nonlineritesi olarak M1'de
eklenecek; burada saf lineer çekirdek doğrulanır.

Matematik (kanal-başı sürekli-zaman kutbu, S4D/S5 çizgisi):
    sürekli:  h'(t) = λ·h(t) + x(t),      λ ∈ ℝ⁻   (reel-diagonal basitleştirme)
    ayrık:    h_t   = a·h_{t-1} + x_t,     a = exp(Δ·λ) ∈ (0,1)
    girdi:    x_t   = W_in · u_t                    (kanallar-arası mixing burada)
    okuma:    logits = (Σ_{t∈karar} h_t) · W_out    (lineer head, CE ile)

Parametrizasyon: a = exp(-exp(ρ)),  ρ = log(-ln a) öğrenilir (log-uzayı).
  → a her zaman (0,1) içinde (kararlı), ρ serbest. Çok-zaman-ölçekli init: a değerleri
  [a_min .. a_max] arasına düzgün (log) yayılır → farklı bellek ufukları (LIF tek-τ'suna üstünlük).

Backward: lineer recurrence'ın KESİN adjoint'i (a<1 → sönümlü, patlamaz):
    g_t = dH_t + a·g_{t+1}        (dH_t = karar penceresinde dH, dışında 0)
    dW_in += Σ_t u_t^T g_t
    dρ_c  += (Σ_t g_{t,c}·h_{t-1,c}) · da/dρ,   da/dρ = -a·exp(ρ) = a·ln a
    dW_out = H^T dLogits,  dH = dLogits W_out^T

Tarama: hem sıralı (referans) hem asosiyatif/paralel (Hillis-Steele, O(log T) derinlik).
İkisi bit-yakın eşit olmalı (unit test). GPU'da paralel tarama sıralı-adım darboğazını kırar.
"""
import numpy as np

from snn_gpu import xp, _GPU, F


def onehot(y, k):
    o = np.zeros((len(y), k), np.float32)
    o[np.arange(len(y)), y] = 1.0
    return o


def _scan_sequential(a, x):
    """h_t = a⊙h_{t-1} + x_t. a:(C,), x:(T,B,C) → h:(T,B,C). Referans (sıralı)."""
    T = x.shape[0]
    h = xp.empty_like(x)
    prev = xp.zeros(x.shape[1:], dtype=F)
    for t in range(T):
        prev = a * prev + x[t]
        h[t] = prev
    return h


def _scan_parallel(a, x):
    """Aynı lineer recurrence'ın asosiyatif (Hillis-Steele) taraması, O(log T) derinlik.

    Her adım eleman-çifti (A,B) taşır: h = A·h_prev + B. Birleştirme:
      (A_i,B_i) ∘ (A_j,B_j) = (A_i·A_j,  A_j·B_i + B_j)   (i, j'den önce)
    Kapsayıcı tarama → kümülatif h_t. a zamanla sabit olduğundan A_t = a (her t).
    """
    T = x.shape[0]
    A = xp.broadcast_to(a, x.shape).copy()   # (T,B,C) her adımın çarpanı = a
    B = x.copy()
    shift = 1
    while shift < T:
        A_prev = A[:-shift]
        B_prev = B[:-shift]
        A_cur = A[shift:]
        B_cur = B[shift:]
        newB = A_cur * B_prev + B_cur
        newA = A_cur * A_prev
        B = xp.concatenate([B[:shift], newB], axis=0)
        A = xp.concatenate([A[:shift], newA], axis=0)
        shift *= 2
    return B   # B artık kümülatif h_t


def _scan_sequential_tv(A, x):
    """Zaman-DEĞİŞKEN diagonal recurrence: h_t = A_t⊙h_{t-1} + x_t.
    A:(T,B,C), x:(T,B,C) → h:(T,B,C). Referans (sıralı). Selective-Δ (Mamba/S6) için:
    A_t artık girdiye bağlı (a_t = exp(-exp(ρ)·Δ_t)) ama recurrence hâlâ diagonal-lineer."""
    T = x.shape[0]
    h = xp.empty_like(x)
    prev = xp.zeros(x.shape[1:], dtype=F)
    for t in range(T):
        prev = A[t] * prev + x[t]
        h[t] = prev
    return h


def _scan_parallel_tv(A, x):
    """Zaman-değişken diagonal lineer recurrence'ın asosiyatif (Hillis-Steele) taraması,
    O(log T) derinlik. Mamba'nın selective-scan'i ile ÖZDEŞ yapı: A zamanla değişse de
    (h_t = A_t·h_{t-1}+x_t) birleştirme asosiyatif kalır → paralelleşir:
      (A_i,B_i) ∘ (A_j,B_j) = (A_i·A_j,  A_j·B_i + B_j)   (i, j'den önce).
    _scan_parallel'in tek farkı: A sabit değil, (T,B,C) verilir."""
    T = x.shape[0]
    A = A.copy()
    B = x.copy()
    shift = 1
    while shift < T:
        A_prev = A[:-shift]; B_prev = B[:-shift]
        A_cur = A[shift:];   B_cur = B[shift:]
        newB = A_cur * B_prev + B_cur
        newA = A_cur * A_prev
        B = xp.concatenate([B[:shift], newB], axis=0)
        A = xp.concatenate([A[:shift], newA], axis=0)
        shift *= 2
    return B   # B artık kümülatif h_t


class SSMCore:
    """Diagonal lineer SSM + lineer okuma head. Saf lineer (M0), CE sınıflandırma."""

    def __init__(self, n_in, n_out, d_state, lr=3e-3, seed=0,
                 a_min=0.5, a_max=0.999, w_in_gain=1.0, scan="parallel"):
        self.n_in, self.n_out, self.d = n_in, n_out, d_state
        self.lr = lr
        self.scan = scan
        rng = np.random.default_rng(seed)
        # çok-zaman-ölçekli init: a değerleri log-uzayda [a_min,a_max] arası düzgün
        avals = np.exp(np.linspace(np.log(a_min), np.log(a_max), d_state)).astype(np.float32)
        rho0 = np.log(-np.log(avals)).astype(np.float32)          # ρ = log(-ln a)
        self.rho = xp.asarray(rho0)
        s_in = w_in_gain / np.sqrt(n_in)
        self.W_in = xp.asarray(rng.normal(0, s_in, (n_in, d_state)).astype(np.float32))
        self.W_out = xp.zeros((d_state, n_out), dtype=F)
        self.b_out = xp.zeros((n_out,), dtype=F)
        # Adam state
        self._m = {}; self._v = {}; self._t = 0
        for k, w in self._params().items():
            self._m[k] = xp.zeros_like(w); self._v[k] = xp.zeros_like(w)

    def _params(self):
        return {"rho": self.rho, "W_in": self.W_in, "W_out": self.W_out, "b_out": self.b_out}

    def _a(self):
        return xp.exp(-xp.exp(self.rho))          # a = exp(-exp(ρ)) ∈ (0,1)

    # ---- forward ----
    def _forward(self, X, dec_mask):
        """X:(B,T,n_in) → h:(T,B,d), H:(B,d), logits:(B,n_out). dec_mask:(T,) 0/1."""
        X = xp.asarray(X, dtype=F)
        B, T, _ = X.shape
        a = self._a()
        x = xp.einsum("bti,id->tbd", X, self.W_in)         # (T,B,d) girdi projeksiyonu
        h = _scan_parallel(a, x) if self.scan == "parallel" else _scan_sequential(a, x)
        dm = xp.asarray(np.asarray(dec_mask, np.float32))   # (T,)
        H = xp.einsum("tbd,t->bd", h, dm)                   # karar penceresi toplamı
        logits = H @ self.W_out + self.b_out
        return x, h, H, logits, a, dm

    def run(self, X, y, dec_mask, learn=True):
        """Bir batch: forward + (learn ise) kesin-lineer backward + Adam. (acc, loss) döner."""
        B = len(X)
        x, h, H, logits, a, dm = self._forward(X, dec_mask)
        # softmax CE
        z = logits - logits.max(1, keepdims=True)
        p = xp.exp(z); p /= p.sum(1, keepdims=True)
        Y = xp.asarray(onehot(np.asarray(y), self.n_out))
        loss = float((-xp.log(p + 1e-9) * Y).sum(1).mean())
        acc = float((xp.argmax(logits, 1) == xp.asarray(np.asarray(y))).mean())
        if not learn:
            return acc, loss
        dlog = (p - Y) / B                                   # (B,n_out)
        dW_out = H.T @ dlog
        db_out = dlog.sum(0)
        dH = dlog @ self.W_out.T                             # (B,d)
        # recurrence adjoint (kesin, kararlı): g_t = dH_t + a g_{t+1}
        T = x.shape[0]
        dW_in = xp.zeros_like(self.W_in)
        drho_acc = xp.zeros_like(self.rho)
        g = xp.zeros((B, self.d), dtype=F)
        Xx = xp.asarray(X, dtype=F)
        for t in range(T - 1, -1, -1):
            g = dH * dm[t] + a * g                           # (B,d)
            dW_in += Xx[:, t, :].T @ g                       # (n_in,d)
            h_prev = h[t - 1] if t > 0 else xp.zeros((B, self.d), dtype=F)
            drho_acc += (g * h_prev).sum(0)                  # dLoss/da (kanal)
        # da/dρ = -a·exp(ρ) = a·ln a
        drho = drho_acc * (a * xp.log(a))
        self._step({"rho": drho, "W_in": dW_in, "W_out": dW_out, "b_out": db_out})
        return acc, loss

    def _step(self, grads):
        b1, b2, e = F(0.9), F(0.999), F(1e-8)
        self._t += 1
        for k, g in grads.items():
            w = self._params()[k]
            m, v = self._m[k], self._v[k]
            m[:] = b1 * m + (1 - b1) * g
            v[:] = b2 * v + (1 - b2) * (g * g)
            w -= F(self.lr) * (m / (1 - b1 ** self._t)) / (xp.sqrt(v / (1 - b2 ** self._t)) + e)

    def acc(self, X, y, dec_mask, batch=500):
        h = 0
        for i in range(0, len(X), batch):
            a, _ = self.run(X[i:i + batch], y[i:i + batch], dec_mask, learn=False)
            h += a * len(X[i:i + batch])
        return h / len(X)


# --------- self-test: gradyan kontrol + tarama eşitliği + make_temporal ---------
if __name__ == "__main__":
    import sys, time
    print(f"backend={('cupy(GPU)' if _GPU else 'numpy(CPU)')}", flush=True)
    rng = np.random.default_rng(0)

    # 1) asosiyatif tarama == sıralı tarama
    T, B, C = 37, 4, 8
    a = xp.asarray(rng.uniform(0.5, 0.99, C).astype(np.float32))
    x = xp.asarray(rng.standard_normal((T, B, C)).astype(np.float32))
    h_seq = _scan_sequential(a, x); h_par = _scan_parallel(a, x)
    rel = float(xp.abs(h_seq - h_par).max() / (xp.abs(h_seq).max() + 1e-9))
    print(f"[tarama] sıralı vs paralel max-rel-fark = {rel:.2e}", flush=True)
    assert rel < 1e-4, "tarama uyuşmuyor"

    # 2) sonlu-fark gradyan kontrolü (analitik backward doğru mu)
    net = SSMCore(n_in=6, n_out=3, d_state=5, seed=1, scan="sequential")
    net.W_out = xp.asarray(rng.standard_normal((5, 3)).astype(np.float32) * 0.3)
    Xg = rng.standard_normal((10, 12, 6)).astype(np.float32)
    yg = rng.integers(0, 3, 10)
    dm = np.zeros(12, np.float32); dm[7:] = 1.0

    def loss_of(net):
        _, _, _, logits, _, _ = net._forward(Xg, dm)
        z = logits - logits.max(1, keepdims=True)
        p = xp.exp(z); p /= p.sum(1, keepdims=True)
        Y = xp.asarray(onehot(yg, 3))
        return float((-xp.log(p + 1e-9) * Y).sum(1).mean())

    # analitik grad (W_in) — Adam bypass, ham grad
    x_, h_, H_, logits_, a_, dm_ = net._forward(Xg, dm)
    zt = logits_ - logits_.max(1, keepdims=True); pt = xp.exp(zt); pt /= pt.sum(1, keepdims=True)
    Yt = xp.asarray(onehot(yg, 3))
    dlog = (pt - Yt) / len(Xg); dH = dlog @ net.W_out.T
    Xx = xp.asarray(Xg, F)
    dWin_an = xp.zeros_like(net.W_in); g = xp.zeros((len(Xg), net.d), dtype=F)
    for t in range(11, -1, -1):
        g = dH * dm_[t] + a_ * g
        dWin_an += Xx[:, t, :].T @ g
    eps = 1e-3; fd = []
    for (i, j) in [(0, 0), (2, 3), (5, 1)]:
        old = float(net.W_in[i, j])
        net.W_in[i, j] = old + eps; lp = loss_of(net)
        net.W_in[i, j] = old - eps; lm = loss_of(net)
        net.W_in[i, j] = old
        fd.append(((lp - lm) / (2 * eps), float(dWin_an[i, j])))
    print("[grad] (sonlu-fark, analitik) W_in:", [f"({p:.4f},{q:.4f})" for p, q in fd], flush=True)
    print(f"[grad] eşleşme: {'OK' if all(abs(p-q)<1e-2 for p,q in fd) else 'FAIL'}", flush=True)

    # 3) make_temporal — sınıflandırma öğreniyor mu, gradyan kararlı mı
    from temporal_task import make_temporal
    NCLS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    Xtr, ytr = make_temporal(n_classes=NCLS, per_class=300, seed=0)
    Xte, yte = make_temporal(n_classes=NCLS, per_class=100, seed=100)
    Tt = Xtr.shape[1]; dmt = np.zeros(Tt, np.float32); dmt[int(Tt * 0.6):] = 1.0
    net = SSMCore(n_in=Xtr.shape[2], n_out=NCLS, d_state=128, lr=3e-3, seed=0,
                  w_in_gain=2.0, scan="parallel")
    t0 = time.time()
    for ep in range(15):
        o = rng.permutation(len(Xtr))
        losses = []
        for i in range(0, len(o), 128):
            bidx = o[i:i + 128]
            _, l = net.run(Xtr[bidx], ytr[bidx], dmt, learn=True)
            losses.append(l)
        if ep % 3 == 2:
            print(f"  ep{ep} loss={np.mean(losses):.3f} test={net.acc(Xte,yte,dmt):.3f} "
                  f"t={time.time()-t0:.0f}s", flush=True)
    print(f"RESULT make_temporal({NCLS}cls) SSMCore test={net.acc(Xte,yte,dmt):.3f} "
          f"şans={1/NCLS:.3f}", flush=True)
