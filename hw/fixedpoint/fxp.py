"""
fxp.py — kucuk, test-edilmis sabit-nokta (fixed-point) yardimci katman.

Amac: float degerleri, konfigure edilebilir bit-genisligiyle bir sabit-nokta izgarasina
(grid) nicemleyip, nicemleme hatasini (round + saturate) FAITHFUL emule etmek. Bu bir
"fake-quant": degerler float64 olarak tutulur ama yalnizca 2^-frac katlarinda (izgara
uzerinde) bulunur; her islemden sonra yeniden nicemleyerek gercek donanim aritmetigini
taklit ederiz. Bu, doNANIMA girmeden float->fixed dogruluk degisimini olcmeye yeter;
gercek tamsayi kodlari (to_code) DSP48E2 sinir dogrulamasi (dsp_check) icin de uretilir.

Sabit-nokta modeli: DINAMIK sabit-nokta / paylasimli-us (block floating point).
  Bir tensor icin ortak bir ikili-nokta (binary point) secilir; her eleman
  code * 2^-frac degeriyle temsil edilir. Donanimda: ortak us -> tek kaydirma (shift),
  carpim tamsayidir. Q-format = (signed, n_int, n_frac); toplam bit = signed + n_int + n_frac.
  Simetrik: sifir-noktasi (zero-point) 0 (Dale/spike aritmetigi icin dogal).

Yuvarlama: ROUND-TO-NEAREST (ties away from zero) — truncate'ten dusuk yanli hata.
Tasma: SATURATING (doygun) — sessiz sarma (wrap) YANLIS olurdu (bkz. tuzak 4).
"""
import numpy as np

# --- Kria K26 / DSP48E2 sabit sinirlari (dsp_check + raporlarda tek kaynak) ---
DSP_A_BITS = 27       # DSP48E2 A girisi: 27-bit imzali
DSP_B_BITS = 18       # DSP48E2 B girisi: 18-bit imzali
DSP_ACC_BITS = 48     # 48-bit akumulator (P)


def _int_bits_for(max_abs: float) -> int:
    """max_abs'i kapsamak icin gereken (isaret harici) tamsayi-biti sayisi.
    Negatif olabilir (max_abs<1 ise ikili-noktayi saga iterek kesir-biti kazanir)."""
    if max_abs is None or not np.isfinite(max_abs) or max_abs <= 0:
        return 0
    return int(np.ceil(np.log2(max_abs)))


class FxpFormat:
    """Bir sabit-nokta Q-format: (total_bits, frac_bits, signed).

    - total_bits : toplam bit (isaret dahil)
    - frac_bits  : ikili-noktanin sagindaki bit (kesir); negatif olabilir
    - signed     : imzali mi (spike/agirlik icin genelde True; 0/1 spike icin False)
    """

    def __init__(self, total_bits: int, frac_bits: int, signed: bool = True):
        self.total_bits = int(total_bits)
        self.frac_bits = int(frac_bits)
        self.signed = bool(signed)
        self.scale = 2.0 ** (-self.frac_bits)          # 1 LSB'nin gercek degeri
        if signed:
            self.max_code = 2 ** (self.total_bits - 1) - 1
            self.min_code = -(2 ** (self.total_bits - 1))
        else:
            self.max_code = 2 ** self.total_bits - 1
            self.min_code = 0
        self.max_val = self.max_code * self.scale
        self.min_val = self.min_code * self.scale
        self.last_saturation = 0.0                     # son quantize'da doygunlasan oran

    # --- nicemleme ---
    def to_code(self, x):
        """Gercek degeri tamsayi koda (integer LSB) cevir: round-to-nearest + saturate.
        Donen dizi int64 (DSP48E2 kod sinir kontrolu icin gercek tamsayilar)."""
        x = np.asarray(x, dtype=np.float64)
        code = np.round(x / self.scale)                # ties-away-from-zero (numpy round: half-to-even)
        # half-away-from-zero istiyoruz (donanim yaygini): manuel
        code = np.floor(np.abs(x) / self.scale + 0.5) * np.sign(x)
        sat = (code > self.max_code) | (code < self.min_code)
        self.last_saturation = float(np.mean(sat)) if code.size else 0.0
        code = np.clip(code, self.min_code, self.max_code)
        return code.astype(np.int64)

    def from_code(self, code):
        """Tamsayi kodu gercek degere geri cevir."""
        return np.asarray(code, dtype=np.float64) * self.scale

    def quantize(self, x):
        """Float -> sabit-nokta izgarasina nicemlenmis float (fake-quant)."""
        return self.from_code(self.to_code(x))

    def __repr__(self):
        s = "s" if self.signed else "u"
        return (f"Fxp({s}{self.total_bits}, frac={self.frac_bits}, "
                f"range=[{self.min_val:.4g},{self.max_val:.4g}], lsb={self.scale:.3g})")


def choose_format(x, total_bits: int, signed: bool = True, headroom: int = 0) -> FxpFormat:
    """Bir tensorun aralagina gore ikili-noktayi otomatik sec (per-tensor paylasimli us).

    n_int = ceil(log2(max_abs)) + headroom  (tasmayi onlemek icin headroom bit tampon)
    frac  = (total_bits - signed) - n_int   => kalan tum bit kesire gider (max hassasiyet).
    """
    x = np.asarray(x, dtype=np.float64)
    max_abs = float(np.max(np.abs(x))) if x.size else 0.0
    avail = total_bits - (1 if signed else 0)
    n_int = _int_bits_for(max_abs) + int(headroom)
    frac = avail - n_int
    return FxpFormat(total_bits, frac, signed)


def quantize(x, total_bits: int, signed: bool = True, headroom: int = 0):
    """Kolaylik: bir tensoru otomatik-format ile nicemle (fake-quant float dondurur)."""
    return choose_format(x, total_bits, signed, headroom).quantize(x)


# ----------------------------------------------------------------------------
# Self-test: `python fxp.py` — nicemleme dogrulari
# ----------------------------------------------------------------------------
def _self_test() -> bool:
    ok = True
    rng = np.random.default_rng(0)

    # 1) yuksek bit -> ~0 hata (izgara cok ince)
    x = rng.standard_normal(10000).astype(np.float64) * 3.0
    xq = quantize(x, total_bits=32, signed=True)
    err = float(np.max(np.abs(xq - x)))
    t1 = err < 1e-6
    print(f"  [{'PASS' if t1 else 'FAIL'}] 32-bit fake-quant ~0 hata (max={err:.2e})")
    ok &= t1

    # 2) round-to-nearest: hata <= yarim LSB
    fmt = choose_format(x, total_bits=8, signed=True)
    xq8 = fmt.quantize(x)
    inrange = np.abs(x) <= fmt.max_val
    max_round_err = float(np.max(np.abs(xq8 - x)[inrange]))
    t2 = max_round_err <= 0.5 * fmt.scale + 1e-12
    print(f"  [{'PASS' if t2 else 'FAIL'}] round-to-nearest hata <= 0.5 LSB "
          f"({max_round_err:.4g} <= {0.5*fmt.scale:.4g})")
    ok &= t2

    # 3) saturating: aralik disi deger min/max'a KENETLENIR (sarma YOK)
    fmt2 = FxpFormat(total_bits=8, frac_bits=4, signed=True)   # aralik ~[-8, 7.9375]
    big = np.array([1000.0, -1000.0])
    bq = fmt2.quantize(big)
    t3 = (bq[0] == fmt2.max_val) and (bq[1] == fmt2.min_val)
    print(f"  [{'PASS' if t3 else 'FAIL'}] saturating: {big} -> {bq} "
          f"(kenetlendi, sarmadi); doygun oran={fmt2.last_saturation:.2f}")
    ok &= t3

    # 4) kod round-trip: from_code(to_code(x)) == quantize(x)
    codes = fmt.to_code(x)
    t4 = np.allclose(fmt.from_code(codes), xq8) and codes.dtype == np.int64
    print(f"  [{'PASS' if t4 else 'FAIL'}] tamsayi-kod round-trip tutarli (dtype={codes.dtype})")
    ok &= t4

    # 5) decay lambda->1 hassasiyeti: az kesir-bit leak'i bozar, cok kesir-bit korur
    a = 0.995
    a_lo = FxpFormat(8, 6, signed=False).quantize(a)      # 6 kesir-bit: kaba
    a_hi = FxpFormat(18, 16, signed=False).quantize(a)    # 16 kesir-bit: ince
    t5 = abs(a_hi - a) < abs(a_lo - a) and abs(a_hi - a) < 1e-4
    print(f"  [{'PASS' if t5 else 'FAIL'}] decay a=0.995: 6-frac->{a_lo:.4f} (hata {abs(a_lo-a):.2e}) "
          f"vs 16-frac->{a_hi:.5f} (hata {abs(a_hi-a):.2e})")
    ok &= t5

    return bool(ok)


if __name__ == "__main__":
    print("=" * 66)
    print("fxp.py — sabit-nokta yardimci katman self-test")
    print("=" * 66)
    passed = _self_test()
    print("-" * 66)
    print("FXP SELF-TEST GECTI" if passed else "FXP SELF-TEST BASARISIZ")
    print("=" * 66)
    raise SystemExit(0 if passed else 1)
