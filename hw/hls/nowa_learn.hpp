// nowa_learn.hpp — Faz 4 / P4c: HLS-dostu NOW-A e-prop OGRENME cekirdegi (bildirim).
//
// nowa_infer (Faz 2/H1) cikarim cekirdeginin OGRENME muadili. Tek-blok diagonal-SSM +
// readout icin e-prop geri-yolunu **ileri uygunluk-izi (forward eligibility)** biciminde,
// HLS-dostu (statik dizi, ap_fixed, pragma) kurar. P4a `hw/fixedpoint/learn_fxp.py`
// sabit-nokta emulatorunun DONANIM transkripsiyonu; csim onunla BIT-AYNI hedefler.
//
// e-prop kurali (blok-0 LN'siz, sel_dt=False, reset=A):
//   e_ij(t) = a_j*e_ij(t-1) + sc_j*u_i(t)          // UYGUNLUK IZI (sinaps-basi; URAM-baskin)
//   L_j(t)  = d_out_j(t) * psi_j(t)                // ogrenme sinyali (readout hatasi x pseudo-turev)
//   dW_ij   = sum_t L_j(t) * e_ij(t)               // gradyan (BPTT-adjoint ile OZDES, P4a kanit)
//   W_ij   += -lr * dW_ij                          // (skeleton: sade SGD; Adam host/PS'te)
//
// MERKEZI KISIT (F1c): e_ij dizisi (N_IN x N_CH) sinaps-basi 1 iz-degeri → on-chip bellegi
// ~ikiye boler (eligibility). Cikarimda olmayan bu buffer OGRENME yolunun ana bellek maliyeti.
//
// Iki derleme yolu (nowa_infer ile ayni): host csim (ap_shim stub) / Vitis (-DNOWA_USE_AP_FIXED).
// DURUST: bu gelistirme ortaminda C++ derleyici/Vitis YOK → csim [PENDING]; datapath P4a'da
// (Python) OLCULU + dogrulandi (self-test: eligibility==adjoint, float-ayna==cekirdek run()).
#ifndef NOWA_LEARN_HPP
#define NOWA_LEARN_HPP

#include "ap_shim.hpp"
#include "weights/nowa_weights.hpp"

namespace nowa {

// Store-noktasi quantize yardimcilari nowa_infer.hpp ile ayni (qs/qu). Burada tekrar:
template <int W, int I>
inline double qls(double x) {
    ap_fixed<W, I, AP_RND, AP_SAT> t = x;
    return (double)t;
}

// Tek mini-batch (burada tek-ornek, B=1 skeleton) e-prop guncelleme adimi.
//   x        : (T_STEPS x N_IN) 0/1 event girdi (satir-major)
//   dm       : (T_STEPS) karar-penceresi maskesi (0/1)
//   target   : (N_OUT) one-hot hedef
//   W_in_rw  : (N_IN x N_CH) OKUNUR-YAZILIR agirlik (guncellenir; cagiran saglar)
//   Wo_rw    : (N_OUT x N_CH) OKUNUR-YAZILIR head
//   lr       : ogrenme orani
// Donus: guncelleme-oncesi tahmin (argmax). W_in_rw/Wo_rw yerinde guncellenir.
// ELIG_W/ELIG_I: uygunluk izi ap_fixed formati (P4a elig_bits taramasi -> min saglam secilir).
int nowa_learn_step(const int8_t* x, const int8_t* dm, const double* target,
                    double* W_in_rw, double* Wo_rw, double lr);

}  // namespace nowa

#endif  // NOWA_LEARN_HPP
