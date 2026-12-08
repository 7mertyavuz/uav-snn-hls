"""
NOW-A · FPGA Faz 1 — sabit-nokta (fixed-point) SADECE-CIKARIM referansi.

Bu paket float cekirdegi (core.py, benchmarks/spiking_ssm2.py, ssm_core.py) IMPORT eder,
DEGISTIRMEZ. Float model altin-referans (oracle); sabit-nokta model onun YANINA kurulur
ve ona karsi olculur. Sadece ileri-gecis (cikarim) nicemlenir; e-prop/ogrenme YOK.

Moduller:
  fxp.py        — Q-format sabit-nokta yardimci katman (round-to-nearest + saturating)
  infer_fxp.py  — nicemlenmis spiking_ssm2 ileri-gecis (float cekirdegi import eder)
  sweep_quant.py— asimetrik bit-genisligi taramasi + dogruluk-kaybi egrisi
  mem_budget.py — bellek ayak izi + 26.6 Mb (Kria K26) kapasite zarfi
  dsp_check.py  — DSP48E2 18x27 carpim + 48-bit akumulator eslemesi dogrulamasi
"""
from .fxp import FxpFormat, choose_format, quantize, DSP_A_BITS, DSP_B_BITS, DSP_ACC_BITS

__all__ = [
    "FxpFormat", "choose_format", "quantize",
    "DSP_A_BITS", "DSP_B_BITS", "DSP_ACC_BITS",
]
