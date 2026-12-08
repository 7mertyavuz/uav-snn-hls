// ap_shim.hpp — Vitis HLS ap_fixed/ap_int icin KENDINE-YETER host stub (csim'i cip/toolchain
// olmadan MSVC/gcc ile kosturmak icin). AYNI kaynak Vitis'te GERCEK <ap_fixed.h> ile derlenir
// (asagidaki NOWA_USE_AP_FIXED). Stub, Faz 1 sabit-nokta semantigini birebir uretir:
//   AP_RND  = round-half-away-from-zero (Faz 1 fxp.py ile ayni; gercek Vitis AP_RND yalniz
//             TAM-YARIM tie'larda +sonsuza yuvarlar -> alt-LSB fark, ihmal edilir).
//   AP_SAT  = doygun (saturating) kenetlenme; sessiz sarma YOK.
// Deger-alani (value-domain) temsili: her ap_fixed quantize edilmis double tutar; aritmetik
// double'a yukseltilir, geri-atama yeniden quantize eder -> store noktalari bit-ayni.
#ifndef NOWA_AP_SHIM_HPP
#define NOWA_AP_SHIM_HPP

#ifdef NOWA_USE_AP_FIXED
// ---- Vitis HLS yolu: gercek tipler ----
#include <ap_fixed.h>
#include <ap_int.h>
#else
// ---- Host csim yolu: kendine-yeter stub ----
#include <cmath>
#include <cstdint>
#include <algorithm>

enum ap_q_mode { AP_RND, AP_TRN };
enum ap_o_mode { AP_SAT, AP_WRAP };

static inline double _nowa_round_half_away(double x) {
    return std::floor(std::fabs(x) + 0.5) * (x < 0 ? -1.0 : 1.0);
}

template <int W, int I, ap_q_mode Q = AP_TRN, ap_o_mode O = AP_WRAP>
struct ap_fixed {
    double v;
    static constexpr int FRAC = W - I;
    static double quantize(double x) {
        // code = round(x * 2^FRAC), sonra [min,max] kenetle, deger = code * 2^-FRAC
        double scaled = std::ldexp(x, FRAC);
        double code = (Q == AP_RND) ? _nowa_round_half_away(scaled) : std::trunc(scaled);
        double maxc = std::ldexp(1.0, W - 1) - 1.0;   // imzali
        double minc = -std::ldexp(1.0, W - 1);
        if (O == AP_SAT) code = std::min(std::max(code, minc), maxc);
        return std::ldexp(code, -FRAC);
    }
    ap_fixed() : v(0.0) {}
    ap_fixed(double x) : v(quantize(x)) {}
    ap_fixed(int x) : v(quantize((double)x)) {}
    ap_fixed &operator=(double x) { v = quantize(x); return *this; }
    operator double() const { return v; }
};

template <int W, int I, ap_q_mode Q = AP_TRN, ap_o_mode O = AP_WRAP>
struct ap_ufixed {
    double v;
    static constexpr int FRAC = W - I;
    static double quantize(double x) {
        double scaled = std::ldexp(x, FRAC);
        double code = (Q == AP_RND) ? _nowa_round_half_away(scaled) : std::trunc(scaled);
        double maxc = std::ldexp(1.0, W) - 1.0;       // isaretsiz
        if (O == AP_SAT) code = std::min(std::max(code, 0.0), maxc);
        return std::ldexp(code, -FRAC);
    }
    ap_ufixed() : v(0.0) {}
    ap_ufixed(double x) : v(quantize(x)) {}
    ap_ufixed &operator=(double x) { v = quantize(x); return *this; }
    operator double() const { return v; }
};

template <int W>
struct ap_int {
    long long v;
    ap_int() : v(0) {}
    ap_int(long long x) : v(x) {}
    operator long long() const { return v; }
};
#endif  // NOWA_USE_AP_FIXED

#endif  // NOWA_AP_SHIM_HPP
