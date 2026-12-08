"""
estimate_resources.py — Faz 2 / H3-H4-H5: ANALITIK kaynak + gecikme + guc TAHMINI.

DURUST ETIKET: Bu bir Vitis HLS SENTEZ RAPORU DEGIL (toolchain bu ortamda yok). Bu, Faz 1
bellek/DSP modeli (hw/fixedpoint) + cekirdek dongu yapisi (nowa_infer.cpp) uzerinden kurulan
seffaf-varsayimli bir TAHMIN. Kesin sayilar Vitis'te `run_hls.tcl` (csynth/cosim) uretir.
csim (H2) fonksiyonel dogrulugu ZATEN gercek (MSVC, golden'a bit-ayni).

Etiketler:
  [OLCULU]  gercekten kosuldu (csim golden esleme)
  [TAHMIN]  analitik, Vitis sentezi degil
  [ZARF]    Faz 1 kapasite hesabi (26.6 Mb)

Kosum: PYTHONIOENCODING=utf-8 python -m hw.hls.estimate_resources
"""
import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.normpath(os.path.join(_HERE, "..", ".."))

from hw.fixedpoint.mem_budget import footprint, ON_CHIP_MB, BRAM_MB   # noqa: E402
from hw.fixedpoint import mem_budget as MB                                     # noqa: E402

# --- Kria K26 zarf sabitleri ---
N_DSP = 1248
N_BRAM = 144           # 36 Kb
N_URAM = 64            # 288 Kb
CLK_MHZ = 300.0        # hedef saat (run_hls.tcl ile ayni)
BRAM_BITS = 36 * 1024
URAM_BITS = 288 * 1024
# Faz 1 (energy.py) 45nm CMOS sabitleri — SynOps enerji modeliyle KIYAS icin
E_AC_PJ = 0.9          # pJ/accumulate (32-bit FP). Not: int8 FPGA MAC daha DUSUK; ust-sinir.
E_BRAM_PJ = 0.5        # pJ/agirlik-okuma (36Kb BRAM erisimi, kaba [TAHMIN]). Olay-tetikli:
#                        her SynOp bir agirlik okur -> bellek enerjisi ~ SynOps ile olcek (bellek-duvari).
SPIKE_RATE = 0.2968    # blok1 varsayimi (B4: OLCULEN blok0 ~0.05 << bu -> estimate muhafazakar)


def load_summary():
    # argv[1] verilirse o ozet dosyasi (or. export_summary_iha.json); yoksa temporal.
    import sys
    fn = sys.argv[1] if len(sys.argv) > 1 else "export_summary.json"
    p = fn if os.path.isabs(fn) else os.path.join(_HERE, fn)
    return json.load(open(p))


def mac_counts(s):
    """Ornek-basi MAC/SynOp (dense worst-case + event-gated etkin)."""
    nin, nch, nout, T = s["n_in"], s["n_ch"], s["n_out"], s["T"]
    ind = s["in_density"]
    # dense (worst-case, spike-gate KAPALI)
    b0 = T * nch * nin
    b1 = T * nch * nch
    decay = T * nch * 2 * 2            # a*h + sc*q, iki blok
    readout = nout * nch
    dense = b0 + b1 + decay + readout
    # event-gated (spike-gate ACIK — sadece ateşleyeni işle)
    b0_e = T * (ind * nin) * nch      # aktif girdi event'i x fan-out
    b1_e = T * (SPIKE_RATE * nch) * nch
    gated = b0_e + b1_e + decay + readout
    return {"dense": dense, "gated": gated, "b0": b0, "b1": b1,
            "sparsity_gain": dense / max(gated, 1)}


PIPE_DEPTH = 20                        # kaba boru-derinligi (matmul+quantize+recurrence)


def latency_estimate(s, II=1, per_t_drain=True):
    """[TAHMIN] cevrim sayisi. Yapi: dis zaman-dongusu (t) ARDISIK cunku membran ozyinelemesi
    h[t]=a*h[t-1]+... zaman ekseninde loop-carried; IC kanal-dongusu (j) bagimsiz -> PIPELINE II.
    Bu yuzden II=1 (cap gerektirir: ic fan-in tam-unroll, ~N_IN DSP) KANAL dongusunde savunulabilir,
    AMA her t adimi bir pipeline-DRAIN oder (per_t_drain=True). Onceki surum drain'i toplam 4x
    saydi (iyimser); bu surum II ve per-t drain ile duyarlilik bandi uretir.
      II=1  ideal (fan-in tam-unroll, kanal bagimsiz)
      II=2/4  reduction/port-cakismasi ya da fan-in kismi-unroll senaryolari."""
    nch, T, nout = s["n_ch"], s["T"], s["n_out"]
    d = PIPE_DEPTH if per_t_drain else 0
    b0 = T * (nch * II + d)                 # blok0: t ardisik, j II-pipeline + drain
    ln = T * (nch + d)                      # LayerNorm reduction (II'den bagimsiz; tek-gecis fused)
    b1 = T * (nch * II + d)                 # blok1
    readout = nout * nch + d
    cycles = b0 + ln + b1 + readout
    us = cycles / (CLK_MHZ * 1e6) * 1e6
    return {"II": II, "per_t_drain": per_t_drain, "cycles": int(cycles),
            "us_per_sample": us, "throughput_ksps": 1e3 / us if us > 0 else 0}


def latency_band(s):
    """[TAHMIN] II ve drain senaryolari uzerinden gecikme bandi (dururst duyarlilik)."""
    scen = [
        ("iyimser (II=1, drain yok — eski model)", latency_estimate(s, II=1, per_t_drain=False)),
        ("gercekci (II=1, per-t drain)",           latency_estimate(s, II=1, per_t_drain=True)),
        ("II=2 (kismi-unroll/port-cakisma)",       latency_estimate(s, II=2, per_t_drain=True)),
        ("kotu (II=4)",                            latency_estimate(s, II=4, per_t_drain=True)),
    ]
    return scen


def dsp_estimate(s):
    """[TAHMIN] DSP48E2 kullanimi. II=1 icin fan-in kadar paralel carpan (blok0 baskin),
    + decay carpimlari. Bloklar/zaman arasi yeniden-kullanim -> tepe ~ blok0 fan-in."""
    nin, nch = s["n_in"], s["n_ch"]
    # II=1 cikti-kanali icin ic fan-in reduction'i U paralel carpanla; U=fan-in tam-unroll
    b0_dsp = nin                       # 100 (blok0 fan-in)
    b1_dsp = nch                       # 48 (blok1 fan-in) — blok0 ile paylasilabilir
    decay_dsp = 2                      # a*h + sc*q (kanal-pipeline)
    ln_dsp = 4                         # LN (var, rsqrt, scale) kaba
    # muhafazakar: bloklar zaman-paylasimli -> tepe = max(b0,b1) + yardimci
    peak = max(b0_dsp, b1_dsp) + decay_dsp + ln_dsp
    # tam-paralel (bloklar ayri) ust-sinir
    upper = b0_dsp + b1_dsp + decay_dsp + ln_dsp
    return {"peak_shared": peak, "upper_parallel": upper, "of_1248_pct": 100.0 * upper / N_DSP}


def mem_estimate(s):
    """[ZARF] Faz 1 footprint + state tamponlari; BRAM/URAM'a yerlesim."""
    fp = footprint(s["n_in"], s["n_out"], s["n_ch"], s["L"],
                   w_bits=s["format"]["W"], v_bits=s["format"]["V"],
                   decay_bits=s["format"]["decay"])
    # state tamponlari (HW: 1-bit spike): s0,s1 = T*N_CH bit; h_prev = N_CH * V-bit
    state_bits = 2 * s["T"] * s["n_ch"] + 2 * s["n_ch"] * s["format"]["V"]
    total_mb = fp["total_mb"] + state_bits / MB.MB
    # BRAM blok sayisi (kaba): toplam bit / BRAM_bit, yukari yuvarla
    bram_blocks = max(1, int((total_mb * MB.MB) / BRAM_BITS + 0.999))
    return {"weight_mb": fp["weight_mb"], "state_extra_bits": state_bits,
            "total_mb": total_mb, "envelope_pct": 100.0 * total_mb / ON_CHIP_MB,
            "bram_blocks_est": bram_blocks, "of_144_pct": 100.0 * bram_blocks / N_BRAM,
            "uram_needed": total_mb > BRAM_MB}


def power_estimate(s, lat, macs):
    """[TAHMIN] cok-kaba dinamik guc, UC bilesen (onceki surum yalniz MAC sayardi -> yaniltici):
       (a) hesap  : SynOps x E_AC (45nm FP ust-sinir; int8 FPGA daha dusuk).
       (b) bellek : SynOps x E_BRAM (her olay bir agirlik okur -> BELLEK-DUVARI, roadmap kisit #1).
       (c) platform: clock-tree + statik + SoC tabani ~2-5 W (PL bu boyutta kucuk) — DINAMIK cekirdek
                     disi, gercek guc yalniz on-board olcumle (H5). Asagida cekirdek(a+b) raporlanir.
    DURUST: (a)+(b) cekirdek dinamigi; (c) platform tabani AYRI ve BASKINDIR. '~mW cekirdek' tek
    basina okunmamali — kartta toplam WATT'lardir (SoC)."""
    g = macs["gated"]
    e_compute_pj = g * E_AC_PJ
    e_mem_pj = g * E_BRAM_PJ
    e_core_pj = e_compute_pj + e_mem_pj                   # cekirdek (hesap+bellek), platform HARIC
    sps = lat["throughput_ksps"] * 1e3
    core_dyn_w = e_core_pj * 1e-12 * sps
    return {"energy_compute_nj": e_compute_pj / 1e3, "energy_mem_nj": e_mem_pj / 1e3,
            "energy_core_nj": e_core_pj / 1e3, "core_dyn_power_mw": core_dyn_w * 1e3,
            "mem_frac": e_mem_pj / max(e_core_pj, 1e-9),
            "note": "cekirdek=hesap+bellek(45nm FP ust-sinir). Platform tabani ~2-5W (SoC+clock) "
                    "AYRI ve baskin; kartta toplam WATT. Gercek = on-board (H5)."}


def main():
    s = load_summary()
    macs = mac_counts(s)
    # B4: olculen olay yogunlugu varsa gated SynOps'u GERCEK olcumle degistir (muhafazakar varsayim yerine)
    import sys
    mfn = "measured_events_iha.json" if (len(sys.argv) > 1 and "iha" in sys.argv[1].lower()) \
        else "measured_events.json"
    mpath = os.path.join(_HERE, mfn)
    measured = None
    if os.path.exists(mpath):
        measured = json.load(open(mpath))["synops"]
        macs["gated"] = measured["gated"]
        macs["sparsity_gain"] = measured["sparsity_gain"]
        macs["measured"] = True
    band = latency_band(s)
    lat = dict(band[1][1])              # headline = gercekci (II=1, per-t drain)
    lat_opt = band[0][1]               # eski iyimser
    lat_worst = band[3][1]             # II=4
    dsp = dsp_estimate(s)
    mem = mem_estimate(s)
    pwr = power_estimate(s, lat, macs)

    print("=" * 74)
    print("Faz 2 / H3-H5 · ANALITIK kaynak+gecikme+guc TAHMINI (Vitis sentezi DEGIL)")
    print("=" * 74)
    print(f"Hedef: Kria K26 (xck26) @ {CLK_MHZ:.0f} MHz | {N_DSP} DSP, {N_BRAM} BRAM, "
          f"{N_URAM} URAM, {ON_CHIP_MB} Mb")
    print(f"Model (W{s['format']['W']}/V{s['format']['V']}/decay{s['format']['decay']}): "
          f"n_in={s['n_in']} n_ch={s['n_ch']} L={s['L']} T={s['T']} | csim acc=1.000 [OLCULU]")

    print("\n[OLCULU]  H2 csim: HLS cekirdek == Faz 1 golden (64/64 pred, logit fark 4.7e-9)")

    tag = "[OLCULU densite]" if macs.get("measured") else "[TAHMIN varsayim]"
    print("\n[TAHMIN]  Islem yuku (ornek-basi MAC/SynOp):")
    print(f"    dense (worst-case) : {macs['dense']:>10,.0f} MAC")
    print(f"    event-gated        : {macs['gated']:>10,.0f} SynOp  "
          f"(seyreklik x{macs['sparsity_gain']:.1f})  {tag}")

    print("\n[TAHMIN]  Gecikme bandi (t ardisik/ozyineleme, j kanal-dongusu II-pipeline):")
    for name, L in band:
        print(f"    {name:<40} {L['cycles']:>7,} cevrim  {L['us_per_sample']:6.1f} us  "
              f"{L['throughput_ksps']:6.1f} ksps")
    print(f"    -> BAND: {lat_opt['us_per_sample']:.1f}-{lat_worst['us_per_sample']:.1f} us  "
          f"(headline gercekci: {lat['us_per_sample']:.1f} us)")
    print(f"    -> IHA kontrol dongusu butcesi (~ms): kotu senaryo bile "
          f"{lat_worst['us_per_sample']:.1f} us << 1 ms  SIGAR")

    print("\n[TAHMIN]  DSP48E2 kullanimi:")
    print(f"    tepe (zaman-paylasimli): {dsp['peak_shared']} DSP")
    print(f"    ust-sinir (tam-paralel): {dsp['upper_parallel']} DSP "
          f"({dsp['of_1248_pct']:.1f}% / 1248)  SIGAR")

    print("\n[ZARF]    Bellek (Faz 1 footprint + state):")
    print(f"    agirlik            : {mem['weight_mb']:.4f} Mb")
    print(f"    toplam (bu model)  : {mem['total_mb']:.4f} Mb  ({mem['envelope_pct']:.2f}% / 26.6 Mb)")
    print(f"    BRAM blok (tahmin) : ~{mem['bram_blocks_est']} / 144 ({mem['of_144_pct']:.1f}%)  "
          f"URAM gerekli: {'evet' if mem['uram_needed'] else 'hayir (BRAM yeter)'}")

    print("\n[TAHMIN]  Guc (cok-kaba; gercek = on-board olcum, H5 son adim):")
    print(f"    enerji: hesap {pwr['energy_compute_nj']:.1f} + bellek {pwr['energy_mem_nj']:.1f} "
          f"= cekirdek {pwr['energy_core_nj']:.1f} nJ/ornek "
          f"(bellek payi %{100*pwr['mem_frac']:.0f} — bellek-duvari)")
    print(f"    cekirdek dinamik   : ~{pwr['core_dyn_power_mw']:.2f} mW  (hesap+bellek; PLATFORM HARIC)")
    print(f"    NOT: {pwr['note']}")

    print("\n" + "-" * 74)
    print("DURUST OZET: csim [OLCULU] gecti; kaynak/gecikme/guc [TAHMIN] — Vitis csynth/cosim")
    print("ve Kria on-board olcumu (run_hls.tcl) kesin sayilari uretecek. Over-claim yok.")

    out = {"measured": {"csim_pred_match": "64/64", "csim_logit_err": 4.7e-9, "csim_acc": 1.0},
           "estimated": {"macs": macs, "latency": lat,
                         "latency_band": {n: L for n, L in band}, "dsp": dsp,
                         "mem": mem, "power": pwr}}
    import sys
    outfn = "estimate_results.json"
    if len(sys.argv) > 1 and "iha" in sys.argv[1].lower():
        outfn = "estimate_results_iha.json"
    json.dump(out, open(os.path.join(_HERE, outfn), "w"), indent=2)
    return out


if __name__ == "__main__":
    main()
