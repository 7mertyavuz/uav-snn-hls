# run_hls.tcl — Faz 2 / H3-H4-H5: Vitis HLS sentez + cosim + export akisi.
# Hedef: AMD Kria K26 (xck26-sfvc784-2LV-c), Zynq UltraScale+. SADECE CIKARIM.
#
# Bu script Vitis HLS toolchain'i GEREKTIRIR (bu gelistirme ortaminda YOK). Kria/Vitis'li
# makinede:   vitis_hls -f run_hls.tcl
# csim (H2) burada da kosar ama H2 zaten MSVC ile dogrulandi (run_csim.ps1, bit-ayni golden).
#
# NOT: nowa_infer.cpp Vitis'te GERCEK ap_fixed ile derlensin diye -DNOWA_USE_AP_FIXED verilir.

open_project nowa_hls_prj
set_top nowa::nowa_infer

# Kaynak + testbench
add_files nowa_infer.cpp -cflags "-DNOWA_USE_AP_FIXED -I."
add_files -tb tb_nowa.cpp -cflags "-DNOWA_USE_AP_FIXED -I."

open_solution "sol_kria" -flow_target vitis
# Kria K26 SOM parcasi (KV260). Alternatif: xczu5ev-sfvc784-2-e
set_part {xck26-sfvc784-2LV-c}
# Hedef saat 300 MHz (3.33 ns); belirsizlik %12.5
create_clock -period 3.33 -name default
set_clock_uncertainty 0.4

# --- H2: C simulasyon (fonksiyonel dogruluk; golden'a karsi) ---
csim_design

# --- H3: sentez (kaynak LUT/FF/DSP/BRAM/URAM + timing) ---
csynth_design
# Rapor: nowa_hls_prj/sol_kria/syn/report/nowa_infer_csynth.rpt

# --- H4: RTL co-simulasyon (cevrim-dogru gecikme) ---
cosim_design -trace_level all
# Rapor: nowa_hls_prj/sol_kria/sim/report/

# --- export (IP paketi; Vivado/PYNQ entegrasyonu icin) ---
export_design -format ip_catalog -rtl verilog

exit
