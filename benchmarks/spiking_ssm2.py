"""
spiking_ssm2 — Yol 2 / M2-M4: çok-blok spiking-SSM yığını (LayerNorm + derinlik).
Diagonal lineer SSM state (asosiyatif tarama + kesin/kararlı gradyan) + spike okuma.
Girdi normalizasyonu b=(1-a) (yoğun-girdi doygunluğunu keser). ScaledSNNGPU drop-in
arayüz (grow/run/features/prune/acc), n_frozen görev-izolasyonu, tam-kapasite Adam
moment buffer'ları (büyümeyle tutarlı → moat).
"""
import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nowa_env as _nowa_env  # noqa: F401,E402
import os
import _console_utf8  # noqa: F401  (cp1254 konsol UTF-8 guard)
import numpy as np

from snn_gpu import xp, _GPU, F, to_np  # to_np re-export (region_ssm import eder)
from ssm_core import (_scan_parallel, _scan_sequential,
                      _scan_parallel_tv, _scan_sequential_tv, onehot)

# softplus^{-1}(1) — seçici-Δ b_dt init'i: Δ≈1 ⇒ a_t = exp(-exp(ρ)) (sabit-Δ baseline'a EŞ başlar)
_DT_B0 = float(np.log(np.exp(1.0) - 1.0))


def relu(x):
    return xp.maximum(x, F(0.0))


def softplus(x):
    """log(1+e^x), sayısal-kararlı: max(x,0) + log1p(e^{-|x|})."""
    return xp.maximum(x, F(0.0)) + xp.log1p(xp.exp(-xp.abs(x)))


def sigmoid(x):
    return F(1.0) / (F(1.0) + xp.exp(-x))


def layernorm_fwd(z, g, b, eps=1e-5):
    mu = z.mean(-1, keepdims=True)
    zc = z - mu
    var = (zc * zc).mean(-1, keepdims=True)
    inv = 1.0 / xp.sqrt(var + eps)
    zhat = zc * inv
    y = g * zhat + b
    return y, (zhat, inv, g)


def layernorm_bwd(dy, cache):
    zhat, inv, g = cache
    dzhat = dy * g
    mean_dzhat = dzhat.mean(-1, keepdims=True)
    mean_dzhat_zhat = (dzhat * zhat).mean(-1, keepdims=True)
    dz = inv * (dzhat - mean_dzhat - zhat * mean_dzhat_zhat)
    ax = tuple(range(dy.ndim - 1))
    dg = (dy * zhat).sum(ax)
    db = dy.sum(ax)
    return dz, dg, db


class SpikingSSM2:
    def __init__(self, n_in, n_out, capacity, n_heads=1, n_blocks=None,
                 thr=1.0, gamma=0.3, lr=3e-3, seed=0, clip=0.0,
                 a_min=0.5, a_max=0.999, w_in_gain=1.0, scan="parallel", sel_dt=None,
                 init_scale=None):
        self.n_in, self.n_out, self.cap = n_in, n_out, capacity
        # --- K1b: INIT ÖLÇEĞİ REFERANSI (NOWA_INIT_SCALE=pool|ref) ----------------
        # NOT (init ölçeği): blok i>0'ın fan-in'i
        # `m_in = capacity` (ÖN-TAHSİS havuzu) alınıyor ve init `s_in = gin/√m_in`
        # oradan geliyor. Sonuç: AYNI mimari, farklı havuz → farklı başlangıç ölçeği
        # (adaptive cap=768 vs fixed cap≈512 → %22,5 fark; √(768/512)=1.225). Havuz
        # bir MUHASEBE parametresidir, modelin bir özelliği değil — ölçeğe girmemeli.
        #   "pool" (VARSAYILAN, geriye uyumlu): eski davranış. Tüm geçmiş sayılar bu
        #           modda üretildi; değiştirmek onları kaydırır.
        #   "ref"  : i>0 ölçeği havuzdan BAĞIMSIZ sabit bir referansa bağlanır
        #           (`NOWA_INIT_REF`, varsayılan `NOWA_GROW_CAP`=128 — görev-başı blok
        #           boyutu). Blok 0 her iki modda da n_in kullanır: orası GERÇEK fan-in.
        # ⚠ Mod değiştirmek TÜM sayıları kaydırır → yalnız YENİ koşumlarda kullanın ve
        #   hangi sayının hangi modda üretildiğini yazın (EVIDENCE.md §C3 K1b).
        self.init_scale = (init_scale or os.environ.get("NOWA_INIT_SCALE", "pool")).lower()
        if self.init_scale not in ("pool", "ref"):
            raise ValueError(f"NOWA_INIT_SCALE 'pool' ya da 'ref' olmalı, verilen: {self.init_scale}")
        self.init_ref = int(os.environ.get("NOWA_INIT_REF",
                                           os.environ.get("NOWA_GROW_CAP", "128")))
        self.L = n_blocks if n_blocks is not None else int(os.environ.get("NOWA_BLOCKS", "2"))
        self.thr, self.gamma, self.lr = F(thr), F(gamma), lr
        self.clip = float(clip)
        self.gin = w_in_gain
        self.a_min, self.a_max = a_min, a_max
        self.scan = scan
        # SEÇİCİ-Δ (Mamba/S6 ablasyonu): decay girdiye bağlı olur → a_t = exp(-exp(ρ)·Δ_t),
        # Δ_t = softplus(u_t·W_dt + b_dt). ρ (=A) ÖĞRENİLİR ama kanal-sabit (diagonal-sabit A →
        # nöromorfik donanım eşlemesi + enerji hikâyesi korunur); yalnız adım Δ seçici olur.
        # Recurrence hâlâ asosiyatif-tarama'lanabilir (zaman-değişken diagonal-lineer).
        if sel_dt is None:
            sel_dt = os.environ.get("NOWA_SELECTIVE_DT", "0") == "1"
        self.sel_dt = bool(sel_dt)
        # reset seçeneği: "A" = soft/reset-yok (varsayılan, tam-lineer + paralel);
        # "B" = SPikE-SSM refractory-nöron ("gerçek LIF"e yakın). NOWA_RESET ile.
        self.reset = os.environ.get("NOWA_RESET", "A").upper()
        # E-1 enerji-seyrekleştirme: blok i>0'da post-LN u YOĞUN olur (LN spike'ı
        # gerçek-değere çevirir) → q=u@Win yoğun matmul, ssm2 SynOps'unun asıl maliyeti.
        # topk_inter ∈ (0,1]: her (t,b) için |u|'nun yalnız en büyük frac'ını tut, gerisi 0
        # → projeksiyon olay-tetikli/seyrek kalır. None = kapalı (mevcut davranış). Çıkarım-anı
        # gate (post-hoc Pareto); STE ile eğitim-anı de mümkün (gelecek iş). NOWA_TOPK_INTER ile.
        _tk = os.environ.get("NOWA_TOPK_INTER", "")
        self.topk_inter = float(_tk) if _tk else None
        self.ref_decay = F(float(os.environ.get("NOWA_REF_DECAY", "0.5")))  # refractory sönüm
        self.ref_eta = F(float(os.environ.get("NOWA_REF_ETA", "0.5")))      # refractory gücü
        self.rng = np.random.default_rng(seed)
        self.n = 0
        self.blocks = []
        for i in range(self.L):
            m_in = n_in if i == 0 else capacity
            blk = {
                "m_in": m_in,
                "rho": xp.zeros((capacity,), dtype=F),
                "W_in": xp.zeros((m_in, capacity), dtype=F),
                "ln_g": xp.ones((m_in,), dtype=F),
                "ln_b": xp.zeros((m_in,), dtype=F),
                "use_ln": i >= 1,
                "mW": xp.zeros((m_in, capacity), dtype=F), "vW": xp.zeros((m_in, capacity), dtype=F),
                "mR": xp.zeros((capacity,), dtype=F), "vR": xp.zeros((capacity,), dtype=F),
                "mlg": xp.zeros((m_in,), dtype=F), "vlg": xp.zeros((m_in,), dtype=F),
                "mlb": xp.zeros((m_in,), dtype=F), "vlb": xp.zeros((m_in,), dtype=F),
            }
            if self.sel_dt:
                # seçici-Δ projeksiyonu (blok başına): Δ_t = softplus(u_t·W_dt + b_dt)
                # W_dt sıfır-init + b_dt = softplus^{-1}(1) ⇒ Δ≡1 ⇒ sabit-Δ baseline'a
                # BİT-EŞ başlar; girdi-bağımlılığı sıfırdan öğrenilir (temiz ablasyon).
                blk.update({
                    "W_dt": xp.zeros((m_in, capacity), dtype=F),
                    "b_dt": xp.full((capacity,), F(_DT_B0), dtype=F),
                    "mWdt": xp.zeros((m_in, capacity), dtype=F), "vWdt": xp.zeros((m_in, capacity), dtype=F),
                    "mbd": xp.zeros((capacity,), dtype=F), "vbd": xp.zeros((capacity,), dtype=F),
                })
            self.blocks.append(blk)
        self.heads = [xp.zeros((n_out, capacity), dtype=F) for _ in range(n_heads)]
        self.b_out = [xp.zeros((n_out,), dtype=F) for _ in range(n_heads)]
        self.mH = [xp.zeros_like(h) for h in self.heads]; self.vH = [xp.zeros_like(h) for h in self.heads]
        self.mB = [xp.zeros_like(b) for b in self.b_out]; self.vB = [xp.zeros_like(b) for b in self.b_out]
        self._t = {}

    def init_sigma(self, i):
        """Blok i'nin yeni-kanal init standart sapması (K1b). `pool` modunda
        ön-tahsis havuzuna (`m_in`), `ref` modunda havuzdan BAĞIMSIZ `init_ref`'e
        bağlıdır. Blok 0 her iki modda da gerçek fan-in (n_in) kullanır.
        `tests/test_init_scale.py` bu fonksiyonu çivi olarak kullanır."""
        m = self.blocks[i]["m_in"]
        if i > 0 and self.init_scale == "ref":
            m = max(1, self.init_ref)
        return self.gin / np.sqrt(m)

    def grow(self, k, n_frozen=0):
        """k yeni kanal (tüm bloklar). Görev izolasyonu: i>0'da yeni girdi-satırı idx →
        eski/donuk çıktı-kanalları (<n_frozen) = 0 (donuk kanal yeni-görevi okumaz)."""
        for _ in range(k):
            if self.n >= self.cap:
                break
            idx = self.n
            for i, blk in enumerate(self.blocks):
                a0 = float(np.exp(self.rng.uniform(np.log(self.a_min), np.log(self.a_max))))
                blk["rho"][idx] = F(np.log(-np.log(a0)))
                s_in = self.init_sigma(i)          # K1b: pool|ref (bkz. __init__)
                blk["W_in"][:, idx] = xp.asarray(self.rng.normal(0, s_in, blk["m_in"]), F)
                if i > 0 and n_frozen > 0:
                    blk["W_in"][idx, :n_frozen] = 0.0
                if self.sel_dt:
                    # yeni kanal: W_dt sütunu 0 (Δ girdi-bağımlılığı sıfırdan), b_dt = softplus^{-1}(1)
                    blk["W_dt"][:, idx] = 0.0
                    blk["b_dt"][idx] = F(_DT_B0)
                    if i > 0 and n_frozen > 0:      # izolasyon: yeni→eski Δ-sürüşü de 0
                        blk["W_dt"][idx, :n_frozen] = 0.0
            for h in self.heads:
                h[:, idx] = 0.0
            self.n = idx + 1

    def prune(self, dead_idx):
        """Apoptoz: kanalı TÜM bloklarda sustur (çıkarımdan tümüyle kalkar)."""
        if len(dead_idx) == 0:
            return
        d = xp.asarray(np.asarray(dead_idx, dtype=np.int64))
        for blk in self.blocks:
            blk["W_in"][:, d] = 0.0
            blk["rho"][d] = F(np.log(-np.log(self.a_min)))
            if self.sel_dt:
                blk["W_dt"][:, d] = 0.0
                blk["b_dt"][d] = F(_DT_B0)
        for h in self.heads:
            h[:, d] = 0.0

    def _a(self, blk):
        return xp.exp(-xp.exp(blk["rho"][:self.n]))

    def _spike(self, h):
        s = (h > self.thr).astype(F)
        psi = (self.gamma / self.thr) * relu(1 - xp.abs(h - self.thr) / self.thr)
        return s, psi

    def _spike_refractory(self, h):
        """Seçenek B: SPikE-SSM refractory-nöron. Zar h (lineer paralel-scan) DEĞİŞMEZ;
        spike, geçmiş spike'lardan biriken refractory rf ile bastırılmış v_eff=h−η·rf
        üstünde okunur. rf DETACHED (dinamik-eşik gibi) → gradyan h üstünden akar,
        backward yapısı A ile ÖZDEŞ (psi yalnız v_eff'te merkezlenir). Membran taraması
        PARALEL kalır; sadece ince skaler refractory-okuma sıralı (matmul yok).
        Yaklaşım (dürüst): rf→s→rf geri-besleme yolu gradyanda ihmal edilir (rf detach)."""
        T, B, n = h.shape[0], h.shape[1], h.shape[2]
        thr = self.thr
        rf = xp.zeros((B, n), dtype=F)
        s = xp.empty_like(h); psi = xp.empty_like(h)
        for t in range(T):
            v = h[t] - self.ref_eta * rf
            s_t = (v > thr).astype(F)
            psi[t] = (self.gamma / thr) * relu(1 - xp.abs(v - thr) / thr)
            s[t] = s_t
            rf = self.ref_decay * rf + s_t          # refractory: sonraki adımı bastırır
        return s, psi

    def _forward(self, X, dec_mask, want_cache=False):
        X = xp.asarray(X, dtype=F)
        B, T, _ = X.shape
        n = self.n
        cur = xp.transpose(X, (1, 0, 2))
        cache = []
        for i, blk in enumerate(self.blocks):
            m_eff = self.n_in if i == 0 else n
            Win = blk["W_in"][:m_eff, :n]
            if blk["use_ln"]:
                g = blk["ln_g"][:m_eff]; bb = blk["ln_b"][:m_eff]
                u, ln_c = layernorm_fwd(cur, g, bb)
            else:
                u, ln_c = cur, None
            # E-1: inter-blok top-k gate — post-LN u'yu (t,b) başına en büyük frac'a seyrekleştir.
            if self.topk_inter is not None and i > 0 and blk["use_ln"]:
                k = max(1, int(round(self.topk_inter * m_eff)))
                if k < m_eff:
                    # kesin top-k (argpartition; tie'ları keyfî kırar → density = tam k/m_eff)
                    au = xp.abs(u)
                    kth = xp.argpartition(au, m_eff - k, axis=2)[:, :, m_eff - k][:, :, None]
                    thr_k = xp.take_along_axis(au, kth, axis=2)
                    mask = (au > thr_k).astype(F)
                    # eşik değerine EŞİT olanlardan k-toplamı tamamlayacak kadarını ekle
                    need = k - mask.sum(2, keepdims=True)
                    ties = (au == thr_k).astype(F)
                    tie_cum = xp.cumsum(ties, axis=2)
                    mask = mask + ties * (tie_cum <= xp.maximum(need, 0)).astype(F)
                    u = u * mask
                    self._last_inter_density = float(mask.mean())
            q = xp.einsum("tbm,mn->tbn", u, Win)
            if self.sel_dt:
                # SEÇİCİ-Δ: adım girdiye bağlı → a_t = exp(-exp(ρ)·Δ_t), Δ_t=softplus(u·W_dt+b_dt)
                lam = xp.exp(blk["rho"][:n])                      # (n,) = exp(ρ)=A>0, kanal-sabit
                Wdt = blk["W_dt"][:m_eff, :n]; bdt = blk["b_dt"][:n]
                pre = xp.einsum("tbm,mn->tbn", u, Wdt) + bdt      # (T,B,n)
                dt = softplus(pre)                                # (T,B,n) > 0
                loga = -lam * dt                                  # (T,B,n) = ln a_t (kararlı)
                a = xp.exp(loga)                                  # (T,B,n) zaman-değişken decay
                sc = 1.0 - a                                      # (T,B,n) girdi-norm b=(1-a_t)
                p = sc * q
                h = (_scan_parallel_tv(a, p) if self.scan == "parallel"
                     else _scan_sequential_tv(a, p))
            else:
                a = self._a(blk)                                  # (n,) sabit-Δ baseline
                sc = (1.0 - a)
                p = sc * q
                h = _scan_parallel(a, p) if self.scan == "parallel" else _scan_sequential(a, p)
            s, psi = self._spike_refractory(h) if self.reset == "B" else self._spike(h)
            if want_cache:
                entry = {"u": u, "ln_c": ln_c, "a": a, "h": h, "psi": psi,
                         "Win": Win, "q": q, "sc": sc, "m_eff": m_eff}
                if self.sel_dt:
                    entry.update({"lam": lam, "dt": dt, "loga": loga,
                                  "Wdt": Wdt, "pre": pre})
                cache.append(entry)
            cur = s
        dm = xp.asarray(np.asarray(dec_mask, np.float32))
        S = xp.einsum("tbn,t->bn", cur, dm)
        return S, dm, cache, cur

    def run(self, X, target, dec_mask, head_id=0, learn=True, n_frozen=0,
            head_only=False, loss="ce", freeze_ln=False, return_dX=False):
        # return_dX: G1 front-end için dL/dX (B,T,n_in) döndür (öğrenilebilir girdi-temsili).
        S, dm, cache, s_last = self._forward(X, dec_mask, want_cache=learn and not head_only)
        n = self.n
        Wo = self.heads[head_id][:, :n]
        logits = S @ Wo.T + self.b_out[head_id]
        target = xp.asarray(target, dtype=F)
        z = logits - logits.max(1, keepdims=True)
        p = xp.exp(z); p /= p.sum(1, keepdims=True)
        pred = xp.argmax(logits, 1); true = xp.argmax(target, 1)
        acc = float((pred == true).mean())
        if not learn:
            return acc, pred
        B = len(X)
        dlog = (p - target) / B
        dWo = dlog.T @ S
        db = dlog.sum(0)
        self._adam(f"h{head_id}", self.heads[head_id][:, :n], dWo,
                   self.mH[head_id][:, :n], self.vH[head_id][:, :n])
        self._adam(f"b{head_id}", self.b_out[head_id], db, self.mB[head_id], self.vB[head_id])
        if head_only:
            return acc, pred
        dS = dlog @ Wo
        T = cache[0]["h"].shape[0]
        d_out = dm[:, None, None] * dS[None, :, :]
        for i in range(self.L - 1, -1, -1):
            c = cache[i]
            a = c["a"]; psi = c["psi"]; Win = c["Win"]; m_eff = c["m_eff"]
            u = c["u"]; q = c["q"]; sc = c["sc"]
            dh_up = d_out * psi
            h = c["h"]
            h_prev = xp.concatenate([xp.zeros((1,) + h.shape[1:], dtype=F), h[:-1]], axis=0)
            blk = self.blocks[i]
            if self.sel_dt:
                # zaman-değişken adjoint: g_t = dh_up_t + a_{t+1}·g_{t+1} (a zamanla değişir)
                g = xp.zeros((d_out.shape[1], self.n), dtype=F)
                gseq = xp.empty_like(dh_up)
                for t in range(T - 1, -1, -1):
                    g = dh_up[t] + (a[t + 1] * g if t < T - 1 else 0.0)
                    gseq[t] = g
                # da_t = ∂L/∂a_t = g_t·h_{t-1} (recurrence) + g_t·(-q_t) (sc_t=1-a_t yolu)
                da = gseq * (h_prev - q)                          # (T,B,n)
                dq = gseq * sc                                    # dp=gseq, dq=dp·sc_t
                dW_in = xp.einsum("tbm,tbn->mn", u, dq)
                # ρ yolu: ∂a_t/∂ρ = a_t·ln a_t (sabit-Δ ile aynı biçim, zaman-içinde toplanır)
                drho = (da * a * c["loga"]).sum((0, 1))
                # Δ yolu: ∂a_t/∂Δ_t = -exp(ρ)·a_t = -lam·a_t ; Δ=softplus(pre), ∂Δ/∂pre=σ(pre)
                d_dt = da * (-c["lam"] * a)                       # (T,B,n)
                dpre = d_dt * sigmoid(c["pre"])                   # (T,B,n)
                Wdt = c["Wdt"]
                dWdt = xp.einsum("tbm,tbn->mn", u, dpre)
                dbdt = dpre.sum((0, 1))
                du = (xp.einsum("tbn,mn->tbm", dq, Win)
                      + xp.einsum("tbn,mn->tbm", dpre, Wdt))       # iki yol girdiye akar
                if n_frozen > 0:
                    dW_in[:, :n_frozen] = 0.0; drho[:n_frozen] = 0.0
                    dWdt[:, :n_frozen] = 0.0; dbdt[:n_frozen] = 0.0
                self._adam(f"Wdt{i}", blk["W_dt"][:m_eff, :n], dWdt,
                           blk["mWdt"][:m_eff, :n], blk["vWdt"][:m_eff, :n])
                self._adam(f"bd{i}", blk["b_dt"][:n], dbdt, blk["mbd"][:n], blk["vbd"][:n])
            else:
                g = xp.zeros((d_out.shape[1], self.n), dtype=F)
                gseq = xp.empty_like(dh_up)
                for t in range(T - 1, -1, -1):
                    g = dh_up[t] + a * g
                    gseq[t] = g
                dq = gseq * sc
                dW_in = xp.einsum("tbm,tbn->mn", u, dq)
                drho_acc = (gseq * (h_prev - q)).sum((0, 1))
                drho = drho_acc * (a * xp.log(a))
                du = xp.einsum("tbn,mn->tbm", dq, Win)
                if n_frozen > 0:
                    dW_in[:, :n_frozen] = 0.0
                    drho[:n_frozen] = 0.0
            self._adam(f"W{i}", blk["W_in"][:m_eff, :n], dW_in,
                       blk["mW"][:m_eff, :n], blk["vW"][:m_eff, :n])
            self._adam(f"R{i}", blk["rho"][:n], drho, blk["mR"][:n], blk["vR"][:n])
            if blk["use_ln"]:
                dz, dg, dbb = layernorm_bwd(du, c["ln_c"])
                if not freeze_ln:   # RegionSSM: bölge-0 sonrası LN sabit (paylaşımlı
                    # normalize edici; donmazsa eski bölgelerin çıktısı kayar → izolasyon)
                    self._adam(f"lg{i}", blk["ln_g"][:m_eff], dg, blk["mlg"][:m_eff], blk["vlg"][:m_eff])
                    self._adam(f"lb{i}", blk["ln_b"][:m_eff], dbb, blk["mlb"][:m_eff], blk["vlb"][:m_eff])
                d_out = dz
            else:
                d_out = du
        if return_dX:
            # d_out = blok-0 girdi-gradyanı (T,B,n_in) → (B,T,n_in)
            return acc, pred, xp.transpose(d_out, (1, 0, 2))
        return acc, pred

    def _adam(self, key, w, grad, m, v):
        if self.clip:
            gn = float(xp.sqrt((grad * grad).sum()))
            if gn > self.clip:
                grad = grad * F(self.clip / (gn + 1e-12))
        t = self._t.get(key, 0) + 1
        self._t[key] = t
        b1, b2, e = F(0.9), F(0.999), F(1e-8)
        m[:] = b1 * m + (1 - b1) * grad
        v[:] = b2 * v + (1 - b2) * (grad * grad)
        w -= F(self.lr) * (m / (1 - b1 ** t)) / (xp.sqrt(v / (1 - b2 ** t)) + e)

    def features(self, X, dec_mask):
        S, _, _, _ = self._forward(X, dec_mask, want_cache=False)
        return S

    def acc(self, X, target, dec_mask, head_id=0, batch=500):
        hits, tot = 0, 0
        for i in range(0, len(X), batch):
            a, _ = self.run(X[i:i + batch], target[i:i + batch], dec_mask, head_id, learn=False)
            hits += a * len(X[i:i + batch]); tot += len(X[i:i + batch])
        return hits / tot

    def spike_rate(self, X, dec_mask):
        _, dm, _, s_last = self._forward(X, dec_mask, want_cache=False)
        ndec = float(dm.sum())
        return float((s_last * dm[:, None, None]).sum() / (len(X) * self.n * ndec + 1e-9))


if __name__ == "__main__":
    import sys, time
    print(f"backend={('cupy(GPU)' if _GPU else 'numpy(CPU)')}", flush=True)
    rng = np.random.default_rng(0)
    # LayerNorm backward FD
    z = xp.asarray(rng.standard_normal((4, 5, 7)).astype(np.float32))
    g = xp.asarray((rng.standard_normal(7) * 0.5 + 1).astype(np.float32))
    b = xp.asarray((rng.standard_normal(7) * 0.1).astype(np.float32))
    y, cache = layernorm_fwd(z, g, b)
    dy = xp.asarray(rng.standard_normal((4, 5, 7)).astype(np.float32))
    dz, dg, db = layernorm_bwd(dy, cache)
    eps = 1e-3; oks = []
    for idx in [(0, 0, 0), (2, 3, 4), (3, 4, 6)]:
        old = float(z[idx])
        z[idx] = old + eps; lp = float((layernorm_fwd(z, g, b)[0] * dy).sum())
        z[idx] = old - eps; lm = float((layernorm_fwd(z, g, b)[0] * dy).sum())
        z[idx] = old
        oks.append(abs((lp - lm) / (2 * eps) - float(dz[idx])) < 1e-2)
    print(f"[LN grad] FD eşleşme: {'OK' if all(oks) else 'FAIL'} ({sum(oks)}/{len(oks)})", flush=True)

    # --- zaman-değişken (selective-Δ) tarama: sıralı == paralel (asosiyatiflik) ---
    At = xp.asarray(rng.uniform(0.3, 0.95, (11, 4, 6)).astype(np.float32))
    xt = xp.asarray(rng.standard_normal((11, 4, 6)).astype(np.float32))
    hts = _scan_sequential_tv(At, xt); htp = _scan_parallel_tv(At, xt)
    relt = float(xp.abs(hts - htp).max() / (xp.abs(hts).max() + 1e-9))
    print(f"[tv-tarama] sıralı vs paralel max-rel = {relt:.2e} "
          f"({'OK' if relt < 1e-4 else 'FAIL'})", flush=True)

    # --- seçici-Δ backward: sonlu-fark gradyan kontrolü (W_dt,b_dt,ρ,W_in) ---
    def _fd_selective():
        r = np.random.default_rng(3)
        nin, nc, cap, Tt, Bb = 5, 3, 6, 9, 4
        net = SpikingSSM2(nin, nc, cap, n_blocks=2, seed=1, w_in_gain=2.0,
                          scan="sequential", sel_dt=True)
        net.grow(cap)
        for blk in net.blocks:                       # grad ~0 olmasın diye rastgele parametre
            blk["W_dt"][:] = xp.asarray(r.normal(0, 0.3, blk["W_dt"].shape), F)
            blk["b_dt"][:] = xp.asarray(r.normal(_DT_B0, 0.2, blk["b_dt"].shape), F)
            blk["rho"][:] = xp.asarray(r.normal(0.0, 0.3, blk["rho"].shape), F)
            blk["W_in"][:] = xp.asarray(r.normal(0, 0.3, blk["W_in"].shape), F)
        for h in net.heads:
            h[:] = xp.asarray(r.normal(0, 0.3, h.shape), F)
        X = (r.random((Bb, Tt, nin)) < 0.3).astype(np.float32)
        yv = r.integers(0, nc, Bb); Yv = xp.asarray(onehot(yv, nc), F)
        dm = np.zeros(Tt, np.float32); dm[Tt // 2:] = 1.0
        grads = {}; orig = net._adam
        net._adam = lambda key, w, grad, m, v: grads.__setitem__(key, to_np(grad).copy())
        net.run(X, Yv, dm, learn=True)               # ham grad'ları yakala (Adam bypass)
        net._adam = orig

        def loss_of():
            S, _, _, _ = net._forward(X, dm, want_cache=False)
            Wo = net.heads[0][:, :net.n]; logits = S @ Wo.T + net.b_out[0]
            z = logits - logits.max(1, keepdims=True); p = xp.exp(z); p /= p.sum(1, keepdims=True)
            return float((-xp.log(p + 1e-9) * Yv).sum(1).mean())

        eps = 2e-3; checks = []
        tests = [("Wdt0", net.blocks[0]["W_dt"], [(0, 1), (2, 3)]),
                 ("bd0", net.blocks[0]["b_dt"], [(1,), (3,)]),
                 ("R0", net.blocks[0]["rho"], [(0,), (2,)]),
                 ("W0", net.blocks[0]["W_in"], [(1, 2), (3, 4)]),
                 ("Wdt1", net.blocks[1]["W_dt"], [(0, 0), (2, 1)]),
                 ("R1", net.blocks[1]["rho"], [(1,), (3,)])]
        for key, mat, idxs in tests:
            for idx in idxs:
                old = float(mat[idx])
                mat[idx] = old + eps; lp = loss_of()
                mat[idx] = old - eps; lm = loss_of()
                mat[idx] = old
                fd = (lp - lm) / (2 * eps); an = float(grads[key][idx])
                ok = abs(fd - an) < 3e-2 * (1 + abs(an))
                checks.append(ok)
                if not ok:
                    print(f"    MISS {key}{idx}: fd={fd:.5f} an={an:.5f}", flush=True)
        print(f"[sel-Δ grad] FD eşleşme: {'OK' if all(checks) else 'FAIL'} "
              f"({sum(checks)}/{len(checks)})", flush=True)
    _fd_selective()

    from temporal_task import make_temporal
    NCLS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    CAP = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    LB = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    Xtr, ytr = make_temporal(n_classes=NCLS, per_class=300, seed=0)
    Xte, yte = make_temporal(n_classes=NCLS, per_class=100, seed=100)
    Tt = Xtr.shape[1]; dmt = np.zeros(Tt, np.float32); dmt[int(Tt * 0.6):] = 1.0
    Ytr = onehot(ytr, NCLS); Yte = onehot(yte, NCLS)
    net = SpikingSSM2(n_in=Xtr.shape[2], n_out=NCLS, capacity=CAP, n_blocks=LB,
                      thr=1.0, lr=3e-3, seed=0, w_in_gain=2.0, scan="parallel")
    net.grow(CAP)
    t0 = time.time()
    for ep in range(15):
        o = rng.permutation(len(Xtr))
        for i in range(0, len(o), 128):
            bb = o[i:i + 128]
            net.run(Xtr[bb], Ytr[bb], dmt, learn=True, loss="ce")
        if ep % 3 == 2:
            print(f"  ep{ep} test={net.acc(Xte,Yte,dmt):.3f} spike={net.spike_rate(Xte[:200],dmt):.3f} t={time.time()-t0:.0f}s", flush=True)
    print(f"RESULT make_temporal({NCLS}cls,cap{CAP},L{LB}) test={net.acc(Xte,Yte,dmt):.3f} spike={net.spike_rate(Xte[:200],dmt):.3f}", flush=True)
