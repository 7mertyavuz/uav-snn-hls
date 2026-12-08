// tb_nowa_learn.cpp — Host C++17 C-simulation testbench for nowa_learn_step.
// Verifies online e-prop weight adaptation, numerical finiteness, and loss reduction.
#include "nowa_learn.hpp"
#include "weights/nowa_test_vectors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

double compute_sample_loss(const int8_t* x, const int8_t* dm, const double* target,
                           const std::vector<double>& W_in_rw,
                           const std::vector<double>& Wo_rw) {
    using namespace nowa;
    const double thr = qls<THR_W, THR_I>(1.0);
    std::vector<double> h_prev(N_CH, 0.0);
    std::vector<double> spike_sum(N_CH, 0.0);

    for (int t = 0; t < T_STEPS; ++t) {
        for (int j = 0; j < N_CH; ++j) {
            double acc = 0.0;
            for (int i = 0; i < N_IN; ++i) {
                if (x[t * N_IN + i]) {
                    acc += W_in_rw[i * N_CH + j];
                }
            }
            double q0 = qls<Q0_W, Q0_I>(acc);
            double a = static_cast<double>(A_dec_0[j]) * DEC_SCALE;
            double sc = static_cast<double>(SC_dec_0[j]) * DEC_SCALE;
            double h = qls<H0_W, H0_I>(a * h_prev[j] + sc * q0);
            h_prev[j] = h;
            if (dm[t] && h > thr) {
                spike_sum[j] += 1.0;
            }
        }
    }

    double logits[N_OUT];
    double pmax = -1e300;
    for (int o = 0; o < N_OUT; ++o) {
        double acc = static_cast<double>(B_out[o]) * LN_SCALE;
        for (int j = 0; j < N_CH; ++j) {
            acc += spike_sum[j] * Wo_rw[o * N_CH + j];
        }
        logits[o] = acc;
        if (acc > pmax) {
            pmax = acc;
        }
    }

    double denom = 0.0;
    double probs[N_OUT];
    for (int o = 0; o < N_OUT; ++o) {
        probs[o] = std::exp(logits[o] - pmax);
        denom += probs[o];
    }

    double ce_loss = 0.0;
    for (int o = 0; o < N_OUT; ++o) {
        double p = std::max(probs[o] / denom, 1e-12);
        ce_loss -= target[o] * std::log(p);
    }
    return ce_loss;
}

}  // namespace

int main() {
    using namespace nowa;

    std::vector<double> W_in_init(N_IN * N_CH);
    for (int idx = 0; idx < N_IN * N_CH; ++idx) {
        W_in_init[idx] = static_cast<double>(W_in_0[idx]) * W0_SCALE;
    }

    std::vector<double> Wo_init(N_OUT * N_CH);
    for (int idx = 0; idx < N_OUT * N_CH; ++idx) {
        Wo_init[idx] = static_cast<double>(W_out[idx]) * WO_SCALE;
    }

    std::vector<double> W_in_rw = W_in_init;
    std::vector<double> Wo_rw = Wo_init;

    const int8_t* x0 = &TV_X[0];
    const int alt_class = (TV_TRUE[0] + 1) % N_OUT;
    double target[N_OUT];
    for (int o = 0; o < N_OUT; ++o) {
        target[o] = (o == alt_class) ? 1.0 : 0.0;
    }

    const double loss_before = compute_sample_loss(x0, TV_DM, target, W_in_rw, Wo_rw);
    for (int step = 0; step < 8; ++step) {
        nowa_learn_step(x0, TV_DM, target, W_in_rw.data(), Wo_rw.data(), 0.05);
    }
    const double loss_after = compute_sample_loss(x0, TV_DM, target, W_in_rw, Wo_rw);

    bool all_finite = true;
    double max_dw_in = 0.0;
    for (int idx = 0; idx < N_IN * N_CH; ++idx) {
        if (!std::isfinite(W_in_rw[idx])) {
            all_finite = false;
        }
        max_dw_in = std::max(max_dw_in, std::fabs(W_in_rw[idx] - W_in_init[idx]));
    }

    double max_dwo = 0.0;
    for (int idx = 0; idx < N_OUT * N_CH; ++idx) {
        if (!std::isfinite(Wo_rw[idx])) {
            all_finite = false;
        }
        max_dwo = std::max(max_dwo, std::fabs(Wo_rw[idx] - Wo_init[idx]));
    }

    const bool updated_ok = (max_dw_in > 0.0) && (max_dwo > 0.0);
    const bool loss_ok = (loss_after < loss_before);

    printf("========================================================\n");
    printf("P4c e-prop HLS kernel host C-sim verification\n");
    printf("========================================================\n");
    printf("  target class (re-targeted): %d\n", alt_class);
    printf("  loss before / after 8 steps: %.6f -> %.6f\n", loss_before, loss_after);
    printf("  max |dW_in| / |dW_out|     : %.3e / %.3e\n", max_dw_in, max_dwo);
    printf("--------------------------------------------------------\n");
    printf("  [%s] all weights finite\n", all_finite ? "PASS" : "FAIL");
    printf("  [%s] eligibility + readout weights updated\n", updated_ok ? "PASS" : "FAIL");
    printf("  [%s] cross-entropy loss reduced\n", loss_ok ? "PASS" : "FAIL");
    printf("========================================================\n");
    printf((all_finite && updated_ok && loss_ok) ? "P4C LEARN CSIM GECTI\n" : "P4C LEARN CSIM BASARISIZ\n");

    return (all_finite && updated_ok && loss_ok) ? 0 : 1;
}
