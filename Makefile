CC      ?= cc
CXX     ?= c++
UNAME_M := $(shell uname -m)
ARCH_FLAGS := $(if $(filter arm64 aarch64,$(UNAME_M)),-mcpu=native,-march=native)
CFLAGS  ?= -O3 $(ARCH_FLAGS) -pthread
C11_STRICT_FLAGS ?= -std=c11 -O3 $(ARCH_FLAGS) -pthread -Wall -Wextra
CXXFLAGS ?= -std=c++20 -O3 $(ARCH_FLAGS) -pthread -Wall -Wextra
LDFLAGS ?= -lm

PROD_BINS = \
	bin/freefall_gnn_v10 \
	bin/freefall_gnn_v7 \
	bin/move15_border_secant_c11 \
	bin/move17_pencil_multiout_c11 \
	bin/move20_v3_catalyst_c11 \
	bin/move25_v2b_nd_mffc_c11 \
	bin/move25_v4_bistar_c11 \
	bin/move26_v2_joint_mffc_c11 \
	bin/move27_free_catalyst_mffc_c11 \
	bin/move28_joint_freecat_c11 \
	bin/move29_wide12_tree_mffc_c11 \
	bin/move31_v2_sdc_odc_c11 \
	bin/move32_v3_core_brot_c11 \
	bin/move33_fanout_peel_collapse_c11 \
	bin/move34_triple_index_joint_c11 \
	bin/egraph_lut6_c11 \
	bin/level_breaker_v7_c11 \
	bin/etg_cat0_c11 \
	bin/move35_36_unified_c11 \
	bin/tension_heatmap_c11 \
	bin/xag_lut6_mapper_c11 \
	bin/zh_phase_cancel_c11 \
	bin/npn_unate_decompiler_c11 \
	bin/move37_catalyzed_xag_c11

LEGACY_BINS = \
	bin/archive/zerosat_c11_v2 \
	bin/archive/k25_cegar_c11 \
	bin/archive/ib4_c11 \
	bin/archive/nlb_cmi_c11 \
	bin/archive/nlb_pincomp_c11 \
	bin/archive/plateau_pump_c11 \
	bin/archive/plateau_pump_v2 \
	bin/archive/move5_deep_c11 \
	bin/archive/move6_v4_c11 \
	bin/archive/level_breaker_v6_c11 \
	bin/archive/move8_odc_c11 \
	bin/archive/move9_sib_ib4_c11 \
	bin/archive/move10_affine_c11 \
	bin/archive/move11_plus_eslim_c11 \
	bin/archive/move12_tripod_c11 \
	bin/archive/move14_atg_dual_c11 \
	bin/archive/move22_global_kernel_hash_c11 \
	bin/archive/move30_exact_2hop_sdc_odc_c11 \
	bin/archive/move32_v2_multiout_brot_c11 \
	bin/archive/freefall_value_c11 \
	bin/archive/freefall_gnn_v3 \
	bin/archive/freefall_gnn_v4 \
	bin/archive/freefall_gnn_v5 \
	bin/archive/freefall_gnn_v6 \
	bin/archive/freefall_gnn_v8 \
	bin/archive/freefall_gnn_v9 \
	bin/archive/freefall_gnn_v9_2 \
	bin/archive/exp1_potential_forensics \
	bin/archive/gamified_lut_rl \
	bin/archive/diff_cegar_c11

all: $(PROD_BINS)

legacy: $(LEGACY_BINS)

bin:
	mkdir -p bin

bin/archive:
	mkdir -p bin/archive

bin/xag_lut6_mapper_c11: tool/src/xag_lut6_mapper_c11.c | bin
	$(CC) $(C11_STRICT_FLAGS) $< -o $@ $(LDFLAGS)

bin/npn_unate_decompiler_c11: tool/src/npn_unate_decompiler_c11.c | bin
	$(CC) $(C11_STRICT_FLAGS) $< -o $@ $(LDFLAGS)

bin/move37_catalyzed_xag_c11: tool/src/move37_catalyzed_xag_c11.c | bin
	$(CC) $(C11_STRICT_FLAGS) $< -o $@ $(LDFLAGS)

bin/zh_phase_cancel_c11: tool/src/zh_phase_cancel_c11.cpp | bin
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

bin/%: tool/src/%.c | bin
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

bin/archive/zerosat_c11_v2: archive/src/zerosat_c11_v2.c archive/src/region_nondisjoint16.c archive/src/trackA_engine.c archive/src/probe4_care.c | bin/archive
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

bin/archive/k25_cegar_c11: archive/src/k25_cegar_c11.c archive/src/region_nondisjoint16.c | bin/archive
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

bin/archive/ib4_c11: archive/src/ib4_c11.c archive/src/region_nondisjoint16.c | bin/archive
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

bin/archive/%: archive/src/%.c | bin/archive
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

selftest: bin/move37_catalyzed_xag_c11 bin/xag_lut6_mapper_c11 bin/zh_phase_cancel_c11 bin/npn_unate_decompiler_c11
	./bin/move37_catalyzed_xag_c11 --self-test
	./bin/xag_lut6_mapper_c11 --self-test
	./bin/zh_phase_cancel_c11 --self-test
	./bin/npn_unate_decompiler_c11 --self-test

test: all
	python3 -u tests/test_soundness.py

audit:
	./tool/verify/audit_records.sh

clean:
	rm -rf bin

.PHONY: all legacy selftest test audit clean
