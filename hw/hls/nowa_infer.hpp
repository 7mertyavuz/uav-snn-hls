// nowa_infer.hpp — Faz 2 / H1: HLS-dostu NOW-A spiking-SSM2 CIKARIM cekirdegi (bildirim).
//
// Faz 1 sabit-nokta modelini (hw/fixedpoint) STATIK ap_fixed<W,I> formatlarina donusturur
// (weights/nowa_weights.hpp export_weights.py'den). SADECE CIKARIM: sel_dt=False, reset="A",
// L=2 blok, blok1 LayerNorm. e-prop/ogrenme YOK.
//
// Deger-alani sabit-nokta: durum/aktivasyon store noktalari ap_fixed ile quantize edilir;
// genis akumulatorler (matmul toplami, recurrence toplami) DERLEME-yorumunda double lokal
// (Vitis'te ap_fixed<48,..>'e daraltilir — dsp_check.py 48-bit'in yettigini dogruladi).
//
// Iki derleme yolu, AYNI kaynak:
//   * Host csim (MSVC/gcc):  ap_shim.hpp stub  (bu dosya varsayilan)
//   * Vitis HLS         :  -DNOWA_USE_AP_FIXED ile gercek <ap_fixed.h>
#ifndef NOWA_INFER_HPP
#define NOWA_INFER_HPP

#include "ap_shim.hpp"
#include "weights/nowa_weights.hpp"

namespace nowa {

// Store-noktasi quantize yardimcilari (statik format sabitleri header'dan)
template <int W, int I>
inline double qs(double x) {           // imzali ap_fixed<W,I,AP_RND,AP_SAT>
    ap_fixed<W, I, AP_RND, AP_SAT> t = x;
    return (double)t;
}
template <int W, int I>
inline double qu(double x) {           // isaretsiz ap_ufixed<W,I,AP_RND,AP_SAT>
    ap_ufixed<W, I, AP_RND, AP_SAT> t = x;
    return (double)t;
}

// Tek ornek cikarim: x = (T_STEPS x N_IN) 0/1 event tensoru (satir-major),
// dm = (T_STEPS) karar-penceresi maskesi (0/1), logits_out = (N_OUT).
// Donus: tahmin edilen sinif (argmax).
int nowa_infer(const int8_t* x, const int8_t* dm, double* logits_out);

}  // namespace nowa

#endif  // NOWA_INFER_HPP
