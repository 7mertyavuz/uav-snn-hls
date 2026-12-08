// fixed_rsqrt.hpp — Faz 2 / B2: LayerNorm icin SENTEZLENEBILIR sabit-nokta ters-karekok.
//
// Motivasyon (tuzak 5: csim != cosim): csim'de LN paydasi `std::sqrt` (double) — donanimda double
// YOK. Vitis'te `hls::rsqrt` ya da LUT+Newton sabit-noktada kosar. Bu header o yolu MODELLER:
// frexp-seed + Newton-Raphson, ara-degerler ap_fixed<> izgarasina quantize (ap_shim semantigi).
// Boylece csim, float golden'dan rsqrt-nicemleme KADAR sapar — bu sapma OLCULUR (B2 ciktisi),
// gizlenmez. Default cekirdek yolu (NOWA_FIXED_RSQRT tanimsiz) hala double sqrt (golden'a bit-ayni).
#ifndef NOWA_FIXED_RSQRT_HPP
#define NOWA_FIXED_RSQRT_HPP
#include "ap_shim.hpp"
#include <cmath>

#ifndef NOWA_RSQRT_ITERS
#define NOWA_RSQRT_ITERS 4
#endif

namespace nowa {

// y ~ 1/sqrt(s), s>0. Newton: y <- y*(1.5 - 0.5*s*y*y). Ara-degerler sabit-nokta izgarasinda.
inline double rsqrt_syn(double s) {
    // --- exponent-tabanli seed (Vitis'te LUT; host'ta frexp) ---
    int e;
    double m = std::frexp(s, &e);            // s = m * 2^e, m in [0.5,1)
    if (e & 1) { m *= 2.0; e -= 1; }         // e cift yap; m in [0.5,2)
    double y = std::ldexp(1.0, -e / 2);      // 2^(-e/2)
    y *= (1.650 - 0.471 * m);                // ~1/sqrt(m) lineer seed, m in [0.5,2)
    // --- sabit-nokta Newton ---
    typedef ap_fixed<24, 11, AP_RND, AP_SAT> fx_y;   // y: +-1024, frac13 (~1.2e-4)
    typedef ap_fixed<20, 4,  AP_RND, AP_SAT> fx_u;   // s*y^2 ~O(1): +-8, frac16
    double yq = (double)fx_y(y);
    for (int k = 0; k < NOWA_RSQRT_ITERS; ++k) {
        double u = (double)fx_u(s * yq * yq);        // s*y^2 (yakinsakta ~1)
        yq = (double)fx_y(yq * (1.5 - 0.5 * u));
    }
    return yq;
}

}  // namespace nowa
#endif  // NOWA_FIXED_RSQRT_HPP
