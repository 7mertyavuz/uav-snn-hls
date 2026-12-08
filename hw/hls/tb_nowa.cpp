// tb_nowa.cpp — Faz 2 / H2: HLS csim testbench.
// nowa_infer cekirdegini test vektorleri uzerinde kosturur ve ciktisini Faz 1 statik-format
// sabit-nokta GOLDEN referansiyla (weights/nowa_test_vectors.hpp) karsilastirir.
// Basari olcutu: (a) tahmin (argmax) golden ile %100 esit; (b) logit maks-mutlak-fark ~0.
//
// Host csim (MSVC/gcc): dogrudan derle+kostur. Vitis: csim_design (run_hls.tcl) ayni sonucu verir.
#include "nowa_infer.hpp"
#include "weights/nowa_test_vectors.hpp"
#include <cstdio>
#include <cmath>

int main() {
    using namespace nowa;
    int pred_match = 0, gold_true = 0;
    double max_logit_err = 0.0;
    double logits[N_OUT];

    for (int s = 0; s < TV_N; ++s) {
        const int8_t* x = &TV_X[s * TV_T * TV_C];
        int pred = nowa_infer(x, TV_DM, logits);
        if (pred == TV_PRED[s]) pred_match++;          // golden pred ile esleme
        if (pred == TV_TRUE[s]) gold_true++;           // gercek etiketle esleme
        for (int o = 0; o < TV_NOUT; ++o) {
            double e = std::fabs(logits[o] - TV_LOGIT[s * TV_NOUT + o]);
            if (e > max_logit_err) max_logit_err = e;
        }
    }

    double pred_rate = (double)pred_match / TV_N;
    double acc = (double)gold_true / TV_N;
    printf("========================================================\n");
    printf("H2 csim — HLS cekirdek vs Faz 1 statik-format golden\n");
    printf("========================================================\n");
    printf("  ornek sayisi (TV_N)      : %d\n", TV_N);
    printf("  boyut                    : N_IN=%d N_CH=%d N_OUT=%d T=%d\n",
           N_IN, N_CH, N_OUT, T_STEPS);
    printf("  pred golden-esleme       : %d/%d = %.4f\n", pred_match, TV_N, pred_rate);
    printf("  maks logit mutlak-fark   : %.3e\n", max_logit_err);
    printf("  cikarim dogrulugu (etkt) : %.4f\n", acc);

    bool pred_ok = (pred_match == TV_N);
    bool logit_ok = (max_logit_err < 1e-6);
    printf("--------------------------------------------------------\n");
    printf("  [%s] pred bit-ayni golden (%d/%d)\n", pred_ok ? "PASS" : "FAIL", pred_match, TV_N);
    printf("  [%s] logit maks-fark < 1e-6 (%.2e)\n", logit_ok ? "PASS" : "FAIL", max_logit_err);
    printf("========================================================\n");
    printf(pred_ok && logit_ok ? "H2 CSIM GECTI\n" : "H2 CSIM BASARISIZ\n");
    return (pred_ok && logit_ok) ? 0 : 1;
}
