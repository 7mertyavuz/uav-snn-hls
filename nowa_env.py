"""
nowa_env — NOW-A ortam değişkeni adlandırması + geriye dönük uyumluluk.

Proje XWX -> NOW-A markasına geçerken ortam değişkenleri de `XWX_*` -> `NOWA_*`
oldu (ör. `XWX_GPU` -> `NOWA_GPU`). Eski adlarla kurulmuş kabuk script'leri,
CI tanımları ve kas hafızası bir anda kırılmasın diye bu modül köprü kurar:

    NOWA_GPU tanımlı değilse ve XWX_GPU tanımlıysa  ->  NOWA_GPU = XWX_GPU

Yani **yeni ad her zaman kazanır**; eski ad yalnızca yenisi yokken devreye girer.
Eşleme bir kez, modül import edildiğinde yapılır ve ilk kullanımda tek satırlık
bir uyarı basılır (spam yok).

Kullanım — env okuyan her giriş noktasının en üstünde:

    import nowa_env  # noqa: F401  — eski XWX_* adlarını NOWA_*'a eşler

Depo kökü dışından (ör. benchmarks/) import ederken önce kökü sys.path'e ekleyin:

    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import nowa_env  # noqa: F401

Doğrudan okumak için `env()` / `env_int()` / `env_float()` / `env_flag()` de var;
bunlar eşlemeye hiç güvenmeden iki adı da kendileri dener.
"""

import os
import sys

__all__ = ["LEGACY_PREFIX", "PREFIX", "alias_legacy_env", "env",
           "env_flag", "env_float", "env_int"]

PREFIX = "NOWA_"
LEGACY_PREFIX = "XWX_"

_warned = False


def _warn_once(pairs):
    """Eski ad kullanıldığında tek sefer uyar (stderr; çıktıyı kirletmesin)."""
    global _warned
    if _warned or not pairs:
        return
    _warned = True
    names = ", ".join(f"{old}->{new}" for old, new in sorted(pairs)[:6])
    extra = "" if len(pairs) <= 6 else f" (+{len(pairs) - 6} tane daha)"
    print(f"[nowa_env] UYARI: eski ortam değişkeni adı kullanılıyor: {names}{extra}. "
          f"{LEGACY_PREFIX}* adları geriye dönük destekleniyor ama {PREFIX}* tercih edin.",
          file=sys.stderr)


def alias_legacy_env(environ=None):
    """`XWX_FOO` tanımlı, `NOWA_FOO` tanımlı değilse -> `NOWA_FOO` = `XWX_FOO`.

    Yeni ad her zaman önceliklidir; bu fonksiyon var olan bir `NOWA_*` değerini
    ASLA ezmez. Eşlenen (eski, yeni) ad çiftlerinin listesini döndürür.
    """
    if environ is None:
        environ = os.environ
    mapped = []
    for key in [k for k in environ if k.startswith(LEGACY_PREFIX)]:
        new_key = PREFIX + key[len(LEGACY_PREFIX):]
        if new_key not in environ:
            environ[new_key] = environ[key]
            mapped.append((key, new_key))
    _warn_once(mapped)
    return mapped


def env(name, default=None):
    """`NOWA_<name>` oku; yoksa eski `XWX_<name>`'e düş; o da yoksa `default`.

    `name` öneksiz verilir: env("GPU") -> NOWA_GPU, sonra XWX_GPU.
    Öneki elle yazarsanız (env("NOWA_GPU")) o da çalışır.
    """
    for prefix in (PREFIX, LEGACY_PREFIX):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    val = os.environ.get(PREFIX + name)
    if val is None:
        val = os.environ.get(LEGACY_PREFIX + name)
        if val is not None:
            _warn_once([(LEGACY_PREFIX + name, PREFIX + name)])
    return default if val is None else val


def env_int(name, default):
    """env() + int(). Değer bozuksa sessizce `default`a düşer."""
    try:
        return int(env(name, default))
    except (TypeError, ValueError):
        return default


def env_float(name, default):
    """env() + float(). Değer bozuksa sessizce `default`a düşer."""
    try:
        return float(env(name, default))
    except (TypeError, ValueError):
        return default


def env_flag(name, default=False):
    """Bayrak okuma: "0"/"false"/"no"/"" -> False, geri kalan her şey -> True."""
    val = env(name, None)
    if val is None:
        return default
    return str(val).strip().lower() not in ("0", "false", "no", "off", "")


# Import edilir edilmez köprüyü kur — çağıranın bir şey yapmasına gerek yok.
alias_legacy_env()


if __name__ == "__main__":
    # Türkçe Windows konsolu cp1254; self-test çıktısındaki ✓ karakteri
    # UnicodeEncodeError veriyordu. CI'da
    # PYTHONIOENCODING=utf-8 olduğu için orada görünmüyordu, çıplak koşumda çöküyordu.
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "benchmarks"))
    try:
        import _console_utf8  # noqa: F401
    except ImportError:
        pass

    print("=" * 64)
    print("nowa_env — ortam değişkeni köprüsü self-test")
    print("=" * 64)
    ok = True

    # 1) Eski ad yenisine eşlenmeli
    fake = {"XWX_GPU": "1", "XWX_CAP": "64"}
    mapped = alias_legacy_env(fake)
    t1 = fake.get("NOWA_GPU") == "1" and fake.get("NOWA_CAP") == "64" and len(mapped) == 2
    print(f"  [{'PASS' if t1 else 'FAIL'}] eski XWX_* -> NOWA_* eşleniyor ({len(mapped)} eşleme)")
    ok &= t1

    # 2) Var olan yeni ad EZİLMEMELİ (yeni her zaman kazanır)
    fake2 = {"XWX_GPU": "1", "NOWA_GPU": "0"}
    alias_legacy_env(fake2)
    t2 = fake2["NOWA_GPU"] == "0"
    print(f"  [{'PASS' if t2 else 'FAIL'}] var olan NOWA_* ezilmiyor (NOWA_GPU={fake2['NOWA_GPU']})")
    ok &= t2

    # 3) env() iki adı da görmeli, yeni öncelikli
    os.environ.pop("NOWA_SELFTEST", None); os.environ.pop("XWX_SELFTEST", None)
    os.environ["XWX_SELFTEST"] = "eski"
    t3a = env("SELFTEST") == "eski"
    os.environ["NOWA_SELFTEST"] = "yeni"
    t3b = env("SELFTEST") == "yeni"
    print(f"  [{'PASS' if t3a and t3b else 'FAIL'}] env(): eski ada düşüyor, yeni ad önceliyor")
    ok &= (t3a and t3b)

    # 4) Tip yardımcıları
    os.environ["NOWA_SELFTEST_N"] = "7"
    t4 = env_int("SELFTEST_N", 0) == 7 and env_int("SELFTEST_YOK", 3) == 3 and \
        env_flag("SELFTEST_YOK", True) is True
    print(f"  [{'PASS' if t4 else 'FAIL'}] env_int/env_flag varsayılanlarıyla çalışıyor")
    ok &= t4

    for k in ("NOWA_SELFTEST", "XWX_SELFTEST", "NOWA_SELFTEST_N"):
        os.environ.pop(k, None)
    print("-" * 64)
    print("nowa_env SELF-TEST GEÇTİ ✓" if ok else "nowa_env SELF-TEST BAŞARISIZ ✗")
    raise SystemExit(0 if ok else 1)
