"""
mem_budget.py — F1c: on-chip bellek ayak izi + Kria K26 (26.6 Mb) kapasite zarfi.

Secilen asimetrik bit-genisligiyle spiking_ssm2 CIKARIM modelinin toplam on-chip bellegi:
  agirlik-biti (W_in + rho/decay + LN + head) + state-biti (membran h).
Sonuc 26.6 Mb (Kria K26) zarfina oranlanir; verilen (blok, fan-in) icin MAKS kanal
kapasitesi cikarilir. Eligibility (e-prop izi) EKLENIRSE etkisi ayrica raporlanir (Faz 4).

Bellek modeli (spiking_ssm2, L blok, n kanal, sel_dt=False):
  W_in[0]   : n_in x n          (agirlik, w_bits)
  W_in[i>0] : n x n   (yogun)   (agirlik, w_bits)   <- n^2 ile buyuyen BASKIN kalem
  rho[i]    : n                 (decay,  decay_bits)
  ln_g/b[i>0]: 2 x n            (LN,     ln_bits)
  head      : n_out x n         (agirlik, w_bits)
  --- state (cikarim, streaming): membran h[i]: n  (state, v_bits) x L  (KUCUK)

Kaynak: Kria K26 / Zynq UltraScale+ DS891 — BRAM 144x36Kb (~5.1 Mb) + URAM 64x288Kb
(~18.0 Mb) + dagitik RAM => toplam ~26.6 Mb on-chip zarf.

Kosum: PYTHONIOENCODING=utf-8 python -m hw.fixedpoint.mem_budget
"""
import os

# --- Kria K26 on-chip zarf (tek kaynak) ---
MB = 2 ** 20                     # 1 Mb = 2^20 bit (Mibit konvansiyonu)
ON_CHIP_MB = 26.6                # DS891 toplam on-chip zarf (BRAM+URAM+dagitik)
BRAM_MB = 5.06                   # 144 x 36 Kb
URAM_MB = 18.0                   # 64 x 288 Kb (4k x 72-bit)
URAM_BLOCK_BITS = 288 * 1024     # tek URAM blogu = 288 Kb


def footprint(n_in, n_out, n, L, w_bits=8, v_bits=16, decay_bits=18, ln_bits=16,
              with_elig=False):
    """Bir cikarim konfigurasyonunun on-chip bellek ayak izi (bit + Mb)."""
    w_params = 0
    decay_params = 0
    ln_params = 0
    for i in range(L):
        m_in = n_in if i == 0 else n
        w_params += m_in * n                     # W_in
        decay_params += n                        # rho (decay)
        if i >= 1:
            ln_params += 2 * n                   # ln_g + ln_b
    w_params += n_out * n                        # head
    head_bias = n_out                            # b_out (kucuk, w_bits)

    weight_bits = (w_params + head_bias) * w_bits + decay_params * decay_bits \
        + ln_params * ln_bits
    # state (streaming cikarim): her blokta bir membran vektoru h (n), v_bits
    state_bits = L * n * v_bits

    total_bits = weight_bits + state_bits
    out = {
        "n_in": n_in, "n_out": n_out, "n": n, "L": L,
        "w_bits": w_bits, "v_bits": v_bits, "decay_bits": decay_bits,
        "w_params": w_params + head_bias, "decay_params": decay_params,
        "ln_params": ln_params, "state_elems": L * n,
        "weight_mb": weight_bits / MB, "state_mb": state_bits / MB,
        "total_mb": total_bits / MB,
        "frac_envelope": total_bits / MB / ON_CHIP_MB,
    }
    if with_elig:
        # Eligibility (e-prop): her SINAPS icin 1 iz-degeri (v_bits) ~ agirlik sayisi kadar
        elig_bits = w_params * v_bits
        out["elig_mb"] = elig_bits / MB
        out["total_with_elig_mb"] = (total_bits + elig_bits) / MB
        out["frac_envelope_elig"] = (total_bits + elig_bits) / MB / ON_CHIP_MB
    return out


def max_capacity(n_in, n_out, L, w_bits=8, v_bits=16, decay_bits=18, ln_bits=16,
                 budget_mb=ON_CHIP_MB, with_elig=False):
    """Verilen zarf icine sigan MAKS kanal sayisi n (ikili arama; n^2 baskin)."""
    lo, hi = 1, 1
    while footprint(n_in, n_out, hi, L, w_bits, v_bits, decay_bits, ln_bits,
                    with_elig).get("total_with_elig_mb" if with_elig else "total_mb") < budget_mb:
        hi *= 2
        if hi > 10 ** 7:
            break
    while lo < hi:
        mid = (lo + hi + 1) // 2
        fp = footprint(n_in, n_out, mid, L, w_bits, v_bits, decay_bits, ln_bits, with_elig)
        used = fp["total_with_elig_mb"] if with_elig else fp["total_mb"]
        if used <= budget_mb:
            lo = mid
        else:
            hi = mid - 1
    fp = footprint(n_in, n_out, lo, L, w_bits, v_bits, decay_bits, ln_bits, with_elig)
    fp["synapses"] = fp["w_params"]
    return fp


def uram_bram_split(fp):
    """Kaba yerlesim tahmini: buyuk yogun agirlik dizileri (W_in) -> URAM;
    state + kucuk parametreler -> BRAM/dagitik. (Sentez-oncesi TAHMIN, Faz 2 dogrular.)"""
    weight_mb = fp["weight_mb"]
    state_mb = fp["state_mb"]
    # W_in yogun bloklari URAM'a (18 Mb), tasarsa BRAM'a dokulur; state BRAM'da
    uram_used = min(weight_mb, URAM_MB)
    bram_used = max(0.0, weight_mb - URAM_MB) + state_mb
    return {"uram_mb": uram_used, "uram_cap": URAM_MB,
            "bram_mb": bram_used, "bram_cap": BRAM_MB,
            "uram_over": uram_used > URAM_MB, "bram_over": bram_used > BRAM_MB}


def _fmt_row(label, fp):
    return (f"  {label:<26} n={fp['n']:<5} agirlik={fp['weight_mb']:7.3f}Mb "
            f"state={fp['state_mb']:6.4f}Mb  toplam={fp['total_mb']:7.3f}Mb "
            f"({fp['frac_envelope']*100:5.1f}% / 26.6Mb)")


def main():
    print("=" * 78)
    print("F1c · on-chip bellek ayak izi + Kria K26 (26.6 Mb) kapasite zarfi")
    print("=" * 78)
    print(f"Zarf: {ON_CHIP_MB} Mb  (BRAM ~{BRAM_MB} Mb + URAM ~{URAM_MB} Mb + dagitik)")

    # 1) Egitilen arena modelleri (sweep ile ayni konfig): temporal n_in=100, iha n_in=512
    print("\n[1] Egitilen model ayak izleri (asimetrik format W8/V16/decay18):")
    configs = [
        ("temporal (n_in=100,L2,cap48)", dict(n_in=100, n_out=6, n=48, L=2)),
        ("iha (n_in=512,L2,cap64)",      dict(n_in=512, n_out=8, n=64, L=2)),
    ]
    for label, kw in configs:
        fp = footprint(**kw, w_bits=8, v_bits=16, decay_bits=18)
        print(_fmt_row(label, fp))

    # 2) Asimetrik format karsilastirmasi (iha modeli uzerinde)
    print("\n[2] Format karsilastirmasi (iha modeli n_in=512,L2,cap64):")
    for tag, kw in [
        ("float32 (referans)", dict(w_bits=32, v_bits=32, decay_bits=32)),
        ("W8 / V16 / decay18 (muhafazakar)", dict(w_bits=8, v_bits=16, decay_bits=18)),
        ("W4 / V8 / decay8 (olculen taban)", dict(w_bits=4, v_bits=8, decay_bits=8)),
    ]:
        fp = footprint(n_in=512, n_out=8, n=64, L=2, **kw)
        print(f"  {tag:<34} toplam={fp['total_mb']:7.3f}Mb "
              f"({fp['frac_envelope']*100:4.1f}% / 26.6Mb)  "
              f"agirlik={fp['weight_mb']:.3f}Mb")

    # 3) Maksimum kapasite (26.6 Mb zarfi) — kac kanal siga?
    print("\n[3] Maksimum kanal kapasitesi (26.6 Mb zarfi, n_in=512, n_out=8, L=2):")
    for tag, kw in [
        ("float32", dict(w_bits=32, v_bits=32, decay_bits=32)),
        ("W8/V16/decay18", dict(w_bits=8, v_bits=16, decay_bits=18)),
        ("W4/V8/decay8", dict(w_bits=4, v_bits=8, decay_bits=8)),
    ]:
        mc = max_capacity(n_in=512, n_out=8, L=2, **kw)
        sp = uram_bram_split(mc)
        print(f"  {tag:<16} n_max={mc['n']:<6} sinaps~{mc['synapses']:>10,} "
              f"(URAM {sp['uram_mb']:.1f}/{URAM_MB}Mb, BRAM {sp['bram_mb']:.2f}/{BRAM_MB}Mb)")

    # 4) Eligibility (e-prop) etkisi — Faz 4 notu: ~yariya iner
    print("\n[4] Eligibility (e-prop izi) eklenirse (Faz 4 notu; bu tur SADECE cikarim):")
    fp_inf = footprint(n_in=512, n_out=8, n=64, L=2, w_bits=8, v_bits=16, decay_bits=18)
    fp_el = footprint(n_in=512, n_out=8, n=64, L=2, w_bits=8, v_bits=16, decay_bits=18,
                      with_elig=True)
    print(f"  cikarim-only : toplam={fp_inf['total_mb']:.3f}Mb")
    print(f"  +eligibility : toplam={fp_el['total_with_elig_mb']:.3f}Mb "
          f"(elig={fp_el['elig_mb']:.3f}Mb, {fp_el['elig_mb']/fp_inf['total_mb']*100:.0f}% ek)")
    mc_inf = max_capacity(n_in=512, n_out=8, L=2, w_bits=8, v_bits=16, decay_bits=18)
    mc_el = max_capacity(n_in=512, n_out=8, L=2, w_bits=8, v_bits=16, decay_bits=18,
                         with_elig=True)
    print(f"  n_max cikarim={mc_inf['n']} -> +eligibility n_max={mc_el['n']} "
          f"(kapasite x{mc_el['n']/mc_inf['n']:.2f}: ~yariya iner)")

    print("\nNOT: URAM/BRAM ayrimi sentez-oncesi TAHMIN (yogun W_in -> URAM); Faz 2 (HLS) dogrular.")
    return True


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    main()
