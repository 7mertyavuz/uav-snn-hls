"""
T1 · İHA enerji-bastırma manşetini KURŞUNGEÇİRMEZ yap (çok-seed + bootstrap CI + figür).

Ne yapar: ego-motion olay-bastırma (IMU-koşullu inhibisyon) girdi olaylarını ve INPUT-SynOps
enerjisini ne kadar kesiyor — TEK seed değil, N seed üstünde ortalama±std + bootstrap %95 CI.
Doğruluğu da dürüstçe raporlar (hipotez sentetikte çürük; enerji manşet, doğruluk açık-problem).

ÇEKİRDEĞE DOKUNMAZ: spiking_ssm2 / ssm_core / egomotion_data drop-in import edilir; bastırma
SSM'in ÖNÜNDE ayrı ön-işlemdir (egomotion_moat.py ile aynı mekanizma). Bu dosya izole (iha/).

Çift-çıktı: figür → figures/iha_energy_suppression.png + JSON → iha/iha_energy_multiseed.json.

Çalıştırma:
    PYTHONIOENCODING=utf-8 python iha/run_energy_multiseed.py            # 6 seed (varsayılan)
    NOWA_SEEDS=8 NOWA_CAP=64 NOWA_EPOCHS=12 python iha/run_energy_multiseed.py
    NOWA_NOTRAIN=1 python iha/run_energy_multiseed.py                     # sadece enerji (hızlı)
"""
import os as _os, sys as _sys  # nowa_env: eski XWX_* adlarini NOWA_*'a esle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import nowa_env as _nowa_env  # noqa: F401,E402
import json
import os
import sys
import time

import numpy as np

# parent benchmarks/ modüllerini import et (çekirdek — değiştirilmez)
_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from egomotion_data import make_egomotion, imu_inhibit   # noqa: E402

# cp1254 konsol UTF-8 guard'i. Turkce Windows
# konsolu -> ✓ Δ gibi karakterlerde UnicodeEncodeError. core.py'deki inline
# desenin aynisi; bu dosya benchmarks/ yolunda olmadigi icin import yerine inline.
for _stream in (sys.stdout, sys.stderr):
    _reconf = getattr(_stream, "reconfigure", None)
    if _reconf is not None:
        try:
            _reconf(encoding="utf-8")
        except Exception:
            pass


E_AC = 0.9   # pJ/accumulate (45 nm, Horowitz 2014) — energy.py / egomotion_moat.py ile aynı
R, T, NCLS = 16, 20, 8


def events_per_sample(X):
    return float(X.sum()) / len(X)


def bootstrap_ci(vals, n_boot=10000, alpha=0.05, seed=12345):
    """Seed-düzeyi değerler üstünde bootstrap %95 CI (yüzdelik yöntem)."""
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=float)
    boots = np.array([rng.choice(vals, size=len(vals), replace=True).mean()
                      for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def main():
    n_seeds = int(os.environ.get("NOWA_SEEDS", "6"))
    cap = int(os.environ.get("NOWA_CAP", "64"))
    epochs = int(os.environ.get("NOWA_EPOCHS", "12"))
    npc = int(os.environ.get("NOWA_NPC", "40"))
    notrain = os.environ.get("NOWA_NOTRAIN", "0") == "1"
    t0 = time.time()

    print("=" * 74)
    print(f"T1 · İHA ENERJİ-BASTIRMA çok-seed ({n_seeds} seed, R={R}, T={T}, {NCLS} yön, "
          f"cap={cap}{', enerji-only' if notrain else f', epochs={epochs}'})")
    print("=" * 74)

    # per-seed toplayıcılar
    ev = {"noego": [], "raw": [], "inhib": []}
    en = {"noego": [], "raw": [], "inhib": []}   # nJ
    supp_ev = []      # olay-bastırma % (raw→inhib)
    supp_en = []      # enerji-bastırma % (raw→inhib) — cap sabit → olay ile aynı oran
    acc = {"noego": [], "raw": [], "inhib": []}

    if not notrain:
        from egomotion_moat import train_eval   # çekirdeği değiştirmez, yeniden kullanır

    for s in range(n_seeds):
        # test kümeleri (ölçüm test üstünde)
        X0te, _, y0te = make_egomotion(n_per_class=20, n_classes=NCLS, R=R, T=T,
                                       ego_speed=0.0, seed=s + 100)
        Xte, Ite, yte = make_egomotion(n_per_class=20, n_classes=NCLS, R=R, T=T,
                                       ego_speed=1.1, seed=s + 100)
        Xmte = imu_inhibit(Xte, Ite, R=R, eta=1.0)

        e_noego = events_per_sample(X0te)
        e_raw = events_per_sample(Xte)
        e_inh = events_per_sample(Xmte)
        # INPUT SynOps = olay × post-kanal (net.n = cap); enerji = SynOps × E_AC
        en_noego = e_noego * cap * E_AC / 1e3   # nJ
        en_raw = e_raw * cap * E_AC / 1e3
        en_inh = e_inh * cap * E_AC / 1e3

        ev["noego"].append(e_noego); ev["raw"].append(e_raw); ev["inhib"].append(e_inh)
        en["noego"].append(en_noego); en["raw"].append(en_raw); en["inhib"].append(en_inh)
        supp_ev.append(100 * (1 - e_inh / e_raw))
        supp_en.append(100 * (1 - en_inh / en_raw))

        line = (f"  seed {s}: olay no-ego={e_noego:.0f} raw={e_raw:.0f} inhib={e_inh:.0f} "
                f"→ bastırma {supp_ev[-1]:.1f}%  | enerji {en_raw:.1f}→{en_inh:.1f} nJ")

        if not notrain:
            # doğruluk (dürüst kayıt): eğitim kümeleri
            X0tr, _, y0tr = make_egomotion(n_per_class=npc, n_classes=NCLS, R=R, T=T,
                                           ego_speed=0.0, seed=s)
            Xtr, Itr, ytr = make_egomotion(n_per_class=npc, n_classes=NCLS, R=R, T=T,
                                           ego_speed=1.1, seed=s)
            Xmtr = imu_inhibit(Xtr, Itr, R=R, eta=1.0)
            a_no, _, _ = train_eval(X0tr, y0tr, X0te, y0te, NCLS, cap=cap, epochs=epochs, seed=s)
            a_rw, _, _ = train_eval(Xtr, ytr, Xte, yte, NCLS, cap=cap, epochs=epochs, seed=s)
            a_ih, _, _ = train_eval(Xmtr, ytr, Xmte, yte, NCLS, cap=cap, epochs=epochs, seed=s)
            acc["noego"].append(a_no); acc["raw"].append(a_rw); acc["inhib"].append(a_ih)
            line += f"  | acc no-ego={a_no:.3f} raw={a_rw:.3f} inhib={a_ih:.3f}"
        print(line + f"  ({time.time()-t0:.0f}s)")

    # --- aggregate ---
    def ms(x):
        a = np.asarray(x, float); return float(a.mean()), float(a.std())

    supp_m, supp_s = ms(supp_ev)
    ci_lo, ci_hi = bootstrap_ci(supp_ev)
    en_raw_m, en_raw_s = ms(en["raw"]); en_inh_m, en_inh_s = ms(en["inhib"])
    chance = 1.0 / NCLS

    print("\n" + "-" * 74)
    print(f"OLAY-BASTIRMA: {supp_m:.1f}% ± {supp_s:.1f}  (bootstrap %95 CI [{ci_lo:.1f}, {ci_hi:.1f}])")
    print(f"  → CI şansı ({0.0:.0f}%) {'DIŞLIYOR' if ci_lo > 0 else 'dışlamıyor'} — bastırma ölçülü + tutarlı")
    print(f"ENERJİ (INPUT-SynOps): ego-raw {en_raw_m:.1f}±{en_raw_s:.1f} nJ → "
          f"ego-inhib {en_inh_m:.1f}±{en_inh_s:.1f} nJ")
    if not notrain:
        am_no, as_no = ms(acc["noego"]); am_rw, as_rw = ms(acc["raw"]); am_ih, as_ih = ms(acc["inhib"])
        print(f"DOĞRULUK (dürüst — şans={chance:.3f}): no-ego {am_no:.3f}±{as_no:.3f}  "
              f"ego-raw {am_rw:.3f}±{as_rw:.3f}  ego-inhib {am_ih:.3f}±{as_ih:.3f}")
        print("  → doğruluk hipotezi sentetik-vekilde ÇÜRÜK (toplam-okuma sınırı); manşet ENERJİ, "
              "doğruluk açık-problem (T3 adil-görev + sıra-duyarlı okuma).")

    # --- JSON çıktı ---
    summary = {
        "task": "iha_energy_suppression_multiseed",
        "n_seeds": n_seeds, "cap": cap, "epochs": None if notrain else epochs,
        "R": R, "T": T, "n_classes": NCLS, "E_AC_pJ": E_AC,
        "suppression_pct": {"mean": supp_m, "std": supp_s, "ci95": [ci_lo, ci_hi],
                            "per_seed": supp_ev},
        "events_per_sample": {k: {"mean": ms(v)[0], "std": ms(v)[1]} for k, v in ev.items()},
        "energy_nJ": {k: {"mean": ms(v)[0], "std": ms(v)[1]} for k, v in en.items()},
        "accuracy": None if notrain else
                    {k: {"mean": ms(v)[0], "std": ms(v)[1]} for k, v in acc.items()},
        "chance": chance,
        "honest_note": "Sentetik-vekil veri. Enerji manşeti sağlam; doğruluk hipotezi çürük "
                       "(toplam-okuma sınırı). Gerçek DVS+IMU = deadline-sonrası stretch.",
    }
    out_json = os.path.join(_HERE, "iha_energy_multiseed.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nJSON: {out_json}")

    # --- figür ---
    _make_figure(ev, en, supp_m, supp_s, ci_lo, ci_hi, acc if not notrain else None, chance)
    print(f"Toplam süre: {time.time()-t0:.0f}s")
    return summary


def _make_figure(ev, en, supp_m, supp_s, ci_lo, ci_hi, acc, chance):
    import os
    import sys
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        import figstyle; figstyle.apply_style()
        from figstyle import FIXED, GOOD, WARN
    except ImportError:
        plt.rcParams.update({
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        })
        FIXED, GOOD, WARN = "#2b5c8f", "#2e8b57", "#c0392b"

    conds = ["no-ego", "ego-raw", "ego-inhib"]
    keys = ["noego", "raw", "inhib"]
    colors = [FIXED, WARN, GOOD]
    ev_m = [np.mean(ev[k]) for k in keys]; ev_e = [np.std(ev[k]) for k in keys]
    en_m = [np.mean(en[k]) for k in keys]; en_e = [np.std(en[k]) for k in keys]

    ncol = 3 if acc is not None else 2
    fig, ax = plt.subplots(1, ncol, figsize=(4.6 * ncol, 4.2))
    x = np.arange(3)

    ax[0].bar(x, ev_m, yerr=ev_e, color=colors, capsize=5)
    ax[0].set_xticks(x); ax[0].set_xticklabels(conds, fontsize=9)
    ax[0].set_ylabel("olay / örnek"); ax[0].set_title("Girdi olay sayısı")
    ax[0].annotate(f"−{supp_m:.0f}%\n(raw→inhib)", xy=(2, ev_m[2]), xytext=(1.4, ev_m[1] * 0.75),
                   fontsize=10, color=GOOD, fontweight="bold",
                   arrowprops=dict(arrowstyle="->", color=GOOD))

    ax[1].bar(x, en_m, yerr=en_e, color=colors, capsize=5)
    ax[1].set_xticks(x); ax[1].set_xticklabels(conds, fontsize=9)
    ax[1].set_ylabel("INPUT-SynOps enerji (nJ)")
    ax[1].set_title(f"Enerji — bastırma {supp_m:.0f}%±{supp_s:.0f}\n95% CI [{ci_lo:.0f}, {ci_hi:.0f}]")

    if acc is not None:
        am = [np.mean(acc[k]) for k in keys]; ae = [np.std(acc[k]) for k in keys]
        ax[2].bar(x, am, yerr=ae, color=colors, capsize=5)
        ax[2].axhline(chance, ls="--", color="k", lw=1, label=f"şans {chance:.2f}")
        ax[2].set_xticks(x); ax[2].set_xticklabels(conds, fontsize=9)
        ax[2].set_ylabel("test doğruluğu"); ax[2].set_ylim(0, max(0.3, max(am) * 1.4))
        ax[2].set_title("Doğruluk (dürüst — hipotez çürük)"); ax[2].legend(fontsize=8)

    fig.suptitle("İHA ego-motion olay-bastırma — çok-seed (enerji manşeti kurşungeçirmez)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(_PARENT, "..", "figures", "iha_energy_suppression.png")
    out = os.path.normpath(out)
    plt.savefig(out, dpi=120); plt.close()
    print(f"Figür: {out}")


if __name__ == "__main__":
    main()
