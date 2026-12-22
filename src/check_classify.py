import sys
sys.path.insert(0, "src")
from build_result_tables import classify

cases = [
    "lookback_nse_v3_lb730_2908_152657",
    "lookback_nse_v3_lb730_s43_0409_165253",
    "temporal_R_melt_2808_173825",
    "temporal_nse_v3_2808_100427",
    "finetune_statics_embed_loo_15008000_lr2e6_0609_143313",
    "finetune_statics_embed_loo_15008000_0608_225337",
    "finetune_nse_v3_sweepb_lr2e6_ep8_full_15294005_2508_211401",
    "finetune_R_melt_sp5_f03_0708_172906",
    "strat_S4_kmeans_cluster_0409_200443",
    "bench_cudalstm_h1024_wd1e5_nse_v3_1707_172539",
    "joint_sp5f01_2508_193740",
]

for r in cases:
    c = classify(r)
    print("{:12s} {:10s} {}".format(c["family"], str(c["protocol"]), c["group"]))
