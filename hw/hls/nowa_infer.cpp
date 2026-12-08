// nowa_infer.cpp — Faz 2 / H1: HLS-dostu NOW-A cikarim cekirdegi (tanim).
// Golden (export_weights.py statik-format ileri-gecis) ile BIT-AYNI hedeflenir; tb_nowa.cpp
// dogrular. Pragma'lar (#pragma HLS ...) Vitis'te aktif; host derleyicide zararsizca yok sayilir.
#include "nowa_infer.hpp"
#include "fixed_rsqrt.hpp"   // B2: sentezlenebilir sabit-nokta rsqrt (NOWA_FIXED_RSQRT ile aktif)
#include <cmath>

namespace nowa {

// Statik durum tamponlari (dinamik alloc YOK — kapasite zarfi derleme-zamani sabit).
// Boyutlar N_CH/N_IN/T_STEPS header'dan; BRAM/URAM'a bankalanir (ARRAY_PARTITION).
static double s0_buf[T_STEPS][N_CH];   // blok0 spike (0/1)
static double s1_buf[T_STEPS][N_CH];   // blok1 spike (0/1)

int nowa_infer(const int8_t* x, const int8_t* dm, double* logits_out) {
#pragma HLS INTERFACE m_axi port = x offset = slave bundle = gmem0
#pragma HLS INTERFACE m_axi port = dm offset = slave bundle = gmem1
#pragma HLS INTERFACE m_axi port = logits_out offset = slave bundle = gmem2
#pragma HLS ARRAY_PARTITION variable = s0_buf dim = 2 cyclic factor = 8
#pragma HLS ARRAY_PARTITION variable = s1_buf dim = 2 cyclic factor = 8

    const double thr = qs<THR_W, THR_I>(1.0);   // esik = net.thr = 1.0

    // ================= BLOK 0 (girdi = event spike, LN YOK) =================
    {
        double h_prev[N_CH];
        for (int j = 0; j < N_CH; ++j) h_prev[j] = 0.0;
        for (int t = 0; t < T_STEPS; ++t) {
            // q0[j] = quantize_Q0( sum_i x[t,i] * W0[i,j] )  ; genis akum (double lokal)
            for (int j = 0; j < N_CH; ++j) {
#pragma HLS PIPELINE II = 1
                double acc = 0.0;
                for (int i = 0; i < N_IN; ++i) {
                    int8_t xv = x[t * N_IN + i];
                    if (xv) acc += (double)W_in_0[i * N_CH + j] * W0_SCALE;   // u0=0/1 spike
                }
                double q0 = qs<Q0_W, Q0_I>(acc);
                double a = (double)A_dec_0[j] * DEC_SCALE;
                double sc = (double)SC_dec_0[j] * DEC_SCALE;
                double hacc = a * h_prev[j] + sc * q0;       // recurrence genis akum
                double h = qs<H0_W, H0_I>(hacc);             // membran store (16-bit doygun)
                h_prev[j] = h;
                s0_buf[t][j] = (h > thr) ? 1.0 : 0.0;
            }
        }
    }

    // ================= BLOK 1 (girdi = blok0 spike, LayerNorm) =================
    {
        double h_prev[N_CH];
        for (int j = 0; j < N_CH; ++j) h_prev[j] = 0.0;
        for (int t = 0; t < T_STEPS; ++t) {
            // LayerNorm(in1[t]) over N_CH kanal (double; Vitis'te hls::rsqrt sabit-nokta)
            double mu = 0.0;
            for (int k = 0; k < N_CH; ++k) mu += s0_buf[t][k];
            mu /= (double)N_CH;
            double var = 0.0;
            for (int k = 0; k < N_CH; ++k) {
                double d = s0_buf[t][k] - mu;
                var += d * d;
            }
            var /= (double)N_CH;
#ifdef NOWA_FIXED_RSQRT
            // B2: sabit-nokta ters-karekok (donanim yolu); zc * inv, bolme YOK.
            double inv = rsqrt_syn(var + 1e-5);
#endif
            double denom = std::sqrt(var + 1e-5);         // csim referans (golden'a bit-ayni)
            double u1[N_CH];
            for (int k = 0; k < N_CH; ++k) {
                double g = (double)LN_G_1[k] * LN_SCALE;
                double b = (double)LN_B_1[k] * LN_SCALE;
                double zc = s0_buf[t][k] - mu;
#ifdef NOWA_FIXED_RSQRT
                u1[k] = qs<U1_W, U1_I>(g * (zc * inv) + b);        // sabit-nokta rsqrt yolu
#else
                u1[k] = qs<U1_W, U1_I>(g * (zc / denom) + b);      // golden ile AYNI: zc/sqrt
#endif
            }
            for (int j = 0; j < N_CH; ++j) {
#pragma HLS PIPELINE II = 1
                double acc = 0.0;
                for (int k = 0; k < N_CH; ++k)
                    acc += u1[k] * ((double)W_in_1[k * N_CH + j] * W1_SCALE);
                double q1 = qs<Q1_W, Q1_I>(acc);
                double a = (double)A_dec_1[j] * DEC_SCALE;
                double sc = (double)SC_dec_1[j] * DEC_SCALE;
                double hacc = a * h_prev[j] + sc * q1;
                double h = qs<H1_W, H1_I>(hacc);
                h_prev[j] = h;
                s1_buf[t][j] = (h > thr) ? 1.0 : 0.0;
            }
        }
    }

    // ================= OKUMA: karar-penceresi toplami + head =================
    double S[N_CH];
    for (int j = 0; j < N_CH; ++j) S[j] = 0.0;
    for (int t = 0; t < T_STEPS; ++t)
        if (dm[t])
            for (int j = 0; j < N_CH; ++j) S[j] += s1_buf[t][j];

    int best = 0;
    double best_val = -1e300;
    for (int o = 0; o < N_OUT; ++o) {
        double acc = (double)B_out[o] * LN_SCALE;
        for (int j = 0; j < N_CH; ++j)
            acc += S[j] * ((double)W_out[o * N_CH + j] * WO_SCALE);
        logits_out[o] = acc;
        if (acc > best_val) { best_val = acc; best = o; }
    }
    return best;
}

}  // namespace nowa
