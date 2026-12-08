// nowa_learn.cpp — Faz 4 / P4c: HLS-dostu NOW-A e-prop OGRENME cekirdegi (ISKELET).
//
// P4a `hw/fixedpoint/learn_fxp.py` sabit-nokta emulatorunun (OLCULU: eligibility==adjoint,
// float-ayna==cekirdek run()) DONANIM transkripsiyonu. Tek-blok diagonal-SSM + readout,
// B=1 (skeleton). Pragma'lar Vitis'te aktif; host derleyicide zararsizca yok sayilir.
//
// DURUST KAPSAM (P4c): bu ortamda C++ derleyici/Vitis YOK → csim BIT-AYNI dogrulamasi
// [PENDING] (Faz 2 H2'nin nowa_infer icin yaptigi gibi Vitis'li makinede kosar). Datapath
// mantigi P4a'da Python'da OLCULU + self-test'li; buradaki C++ o mantigin dogrudan
// transkripsiyonu. Adam host/PS'te varsayilir (skeleton sade SGD gosterir).
#include "nowa_learn.hpp"
#include <cmath>

namespace nowa {

// --- OGRENME-yolu statik tamponlari (cikarimda YOK; eligibility = URAM-baskin, F1c) ---
static double s_buf[T_STEPS][N_CH];    // spike (0/1)
static double psi_buf[T_STEPS][N_CH];  // pseudo-turev
static double h_buf[T_STEPS][N_CH];    // membran (drho icin; skeleton'da head+W_in yeter)
static double elig[N_IN][N_CH];        // UYGUNLUK IZI e_ij — sinaps-basi 1 iz (bellek-baskin)
static double dW[N_IN][N_CH];          // W_in gradyan biriktirici

int nowa_learn_step(const int8_t* x, const int8_t* dm, const double* target,
                    double* W_in_rw, double* Wo_rw, double lr) {
#pragma HLS INTERFACE m_axi port = x offset = slave bundle = gmem0
#pragma HLS INTERFACE m_axi port = dm offset = slave bundle = gmem1
#pragma HLS INTERFACE m_axi port = W_in_rw offset = slave bundle = gmem2
#pragma HLS INTERFACE m_axi port = Wo_rw offset = slave bundle = gmem3
// eligibility diziler cikis-portu degil, on-chip kalir; URAM'a bankalanir
#pragma HLS BIND_STORAGE variable = elig type = ram_2p impl = uram
#pragma HLS ARRAY_PARTITION variable = s_buf dim = 2 cyclic factor = 8

    const double thr = qls<THR_W, THR_I>(1.0);

    // ===== 1) ILERI-GECIS (blok-0, LN yok) — s, psi, h uret =====
    {
        double h_prev[N_CH];
        for (int j = 0; j < N_CH; ++j) h_prev[j] = 0.0;
        for (int t = 0; t < T_STEPS; ++t) {
            for (int j = 0; j < N_CH; ++j) {
#pragma HLS PIPELINE II = 1
                double acc = 0.0;
                for (int i = 0; i < N_IN; ++i) {
                    int8_t xv = x[t * N_IN + i];
                    if (xv) acc += W_in_rw[i * N_CH + j];         // u=0/1 spike
                }
                double q0 = qls<Q0_W, Q0_I>(acc);
                double a = (double)A_dec_0[j] * DEC_SCALE;
                double sc = (double)SC_dec_0[j] * DEC_SCALE;
                double h = qls<H0_W, H0_I>(a * h_prev[j] + sc * q0);
                h_prev[j] = h; h_buf[t][j] = h;
                s_buf[t][j] = (h > thr) ? 1.0 : 0.0;
                // pseudo-turev psi = (gamma/thr)*relu(1 - |h-thr|/thr), gamma=0.3
                double d = std::fabs(h - thr) / thr;
                psi_buf[t][j] = (d < 1.0) ? (0.3 / thr) * (1.0 - d) : 0.0;
            }
        }
    }

    // ===== 2) READOUT + hata + ogrenme sinyali =====
    double S[N_CH];
    for (int j = 0; j < N_CH; ++j) S[j] = 0.0;
    for (int t = 0; t < T_STEPS; ++t)
        if (dm[t])
            for (int j = 0; j < N_CH; ++j) S[j] += s_buf[t][j];

    double logits[N_OUT], pmax = -1e300;
    int pred = 0;
    for (int o = 0; o < N_OUT; ++o) {
        double acc = (double)B_out[o] * LN_SCALE;
        for (int j = 0; j < N_CH; ++j) acc += S[j] * Wo_rw[o * N_CH + j];
        logits[o] = acc;
        if (acc > pmax) { pmax = acc; pred = o; }
    }
    // softmax
    double denom = 0.0, p[N_OUT];
    for (int o = 0; o < N_OUT; ++o) { p[o] = std::exp(logits[o] - pmax); denom += p[o]; }
    for (int o = 0; o < N_OUT; ++o) p[o] /= denom;
    double dlog[N_OUT];
    for (int o = 0; o < N_OUT; ++o) dlog[o] = p[o] - target[o];   // B=1
    // dS[j] = sum_o dlog[o]*Wo[o][j]  (ogrenme sinyalinin okuma-yolu)
    double dS[N_CH];
    for (int j = 0; j < N_CH; ++j) {
        double acc = 0.0;
        for (int o = 0; o < N_OUT; ++o) acc += dlog[o] * Wo_rw[o * N_CH + j];
        dS[j] = acc;
    }

    // ===== 3) UYGUNLUK IZI ileri-guncelleme + dW biriktirme (e-prop CEKIRDEGI) =====
    for (int i = 0; i < N_IN; ++i)
        for (int j = 0; j < N_CH; ++j) { elig[i][j] = 0.0; dW[i][j] = 0.0; }
    for (int t = 0; t < T_STEPS; ++t) {
        // L_j(t) = d_out_j(t)*psi_j(t) ; d_out_j(t) = dm[t]*dS[j]
        double L[N_CH];
        for (int j = 0; j < N_CH; ++j)
            L[j] = (dm[t] ? dS[j] : 0.0) * psi_buf[t][j];
        for (int i = 0; i < N_IN; ++i) {
#pragma HLS PIPELINE II = 1
            int8_t xv = x[t * N_IN + i];
            for (int j = 0; j < N_CH; ++j) {
                double a = (double)A_dec_0[j] * DEC_SCALE;
                double sc = (double)SC_dec_0[j] * DEC_SCALE;
                // e_ij(t) = a_j*e_ij(t-1) + sc_j*u_i(t)   [ELIG_W/ELIG_I: P4a min-saglam format]
                double e = a * elig[i][j] + (xv ? sc : 0.0);
                e = qls<H0_W, H0_I>(e);      // eligibility store (P4a: elig_bits; burada V ile ayni gride)
                elig[i][j] = e;
                dW[i][j] += L[j] * e;        // dW_ij = sum_t L_j(t)*e_ij(t)
            }
        }
    }

    // ===== 4) AGIRLIK GUNCELLEME (skeleton: SGD; Adam host/PS'te) =====
    for (int i = 0; i < N_IN; ++i)
        for (int j = 0; j < N_CH; ++j)
            W_in_rw[i * N_CH + j] = qls<W0_W, W0_I>(W_in_rw[i * N_CH + j] - lr * dW[i][j]);
    // head guncelleme: dWo[o][j] = dlog[o]*S[j]
    for (int o = 0; o < N_OUT; ++o)
        for (int j = 0; j < N_CH; ++j)
            Wo_rw[o * N_CH + j] = qls<WO_W, WO_I>(Wo_rw[o * N_CH + j] - lr * dlog[o] * S[j]);

    return pred;   // guncelleme-oncesi tahmin
}

}  // namespace nowa
