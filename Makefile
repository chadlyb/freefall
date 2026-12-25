CC      = clang
CFLAGS  = -O3 -mcpu=native -pthread
LDFLAGS = -lm

ALL_BINS = \
	bin/zerosat_c11_v2 \
	bin/k25_cegar_c11 \
	bin/nlb_cmi_c11 \
	bin/ib4_c11 \
	bin/plateau_pump_c11 \
	bin/plateau_pump_v2 \
	bin/nlb_pincomp_c11 \
	bin/move5_deep_c11 \
	bin/move6_v4_c11 \
	bin/level_breaker_v6_c11 \
	bin/level_breaker_v7_c11 \
	bin/move8_odc_c11 \
	bin/move9_sib_ib4_c11 \
	bin/move10_affine_c11 \
	bin/move11_plus_eslim_c11 \
	bin/move12_tripod_c11 \
	bin/move14_atg_dual_c11 \
	bin/move15_border_secant_c11 \
	bin/move17_pencil_multiout_c11 \
	bin/move20_v3_catalyst_c11 \
	bin/move22_global_kernel_hash_c11 \
	bin/move25_v2b_nd_mffc_c11 \
	bin/move25_v4_bistar_c11 \
	bin/move26_v2_joint_mffc_c11 \
	bin/move27_free_catalyst_mffc_c11 \
	bin/move28_joint_freecat_c11 \
	bin/move29_wide12_tree_mffc_c11 \
	bin/move30_exact_2hop_sdc_odc_c11 \
	bin/move31_v2_sdc_odc_c11 \
	bin/move32_v2_multiout_brot_c11 \
	bin/move32_v3_core_brot_c11 \
	bin/move33_fanout_peel_collapse_c11 \
	bin/move34_triple_index_joint_c11 \
	bin/egraph_lut6_c11 \
	bin/etg_cat0_c11 \
	bin/alphalut_value_c11 \
	bin/alphalut_gnn_v3 \
	bin/alphalut_gnn_v4 \
	bin/alphalut_gnn_v5 \
	bin/alphalut_gnn_v6 \
	bin/alphalut_gnn_v7 \
	bin/alphalut_gnn_v8 \
	bin/alphalut_gnn_v9 \
	bin/alphalut_gnn_v9_2 \
	bin/alphalut_gnn_v10 \
	bin/exp1_potential_forensics \
	bin/gamified_lut_rl \
	bin/diff_cegar_c11

all: $(ALL_BINS)

bin:
	mkdir -p bin

bin/zerosat_c11_v2: src/zerosat_c11_v2.c src/region_nondisjoint16.c src/trackA_engine.c src/probe4_care.c | bin
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

bin/k25_cegar_c11: src/k25_cegar_c11.c src/region_nondisjoint16.c | bin
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

bin/ib4_c11: src/ib4_c11.c src/region_nondisjoint16.c | bin
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

bin/%: src/%.c | bin
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -rf bin

.PHONY: all clean
