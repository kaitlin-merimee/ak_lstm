#!/bin/bash
#SBATCH -A civil-np
#SBATCH -p civil-np
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -J figs_update
#SBATCH -o logs/figs_update_%j.out
# Project-update figures from whatever is scored right now. Submit from the repo root:
#   sbatch slurm/figs_update.sh
# Figures + the numbers behind them: results/figures/update/  (overwritten on every run)
REPO=/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
cd "${REPO_DIR:-$REPO}" || exit 1   # REPO_DIR overrides (testing)
PY=${PY:-$HOME/.conda/envs/neuralhydrology/bin/python}
echo "repo: $PWD   python: $PY   $(date)"
run() { echo; echo "=================== $*"; "$@"; echo "[exit $?]"; }

echo; echo "=================== what is trained / scored"
echo "donor backbones with epoch 20:      $(ls runs/donorv4_*/model_epoch020.pt 2>/dev/null | grep -vc SMOKE)"
echo "  of which seed 43 / 44 / full:     $(ls -d runs/donorv4_fcast_s43_*/model_epoch020.pt 2>/dev/null | wc -l) / $(ls -d runs/donorv4_fcast_s44_*/model_epoch020.pt 2>/dev/null | wc -l) / $(ls -d runs/donorv4_full_*/model_epoch020.pt 2>/dev/null | wc -l)"
echo "donor zero-shot csvs:               $(ls results/donor_v4_zs/*.csv 2>/dev/null | wc -l)"
echo "S0 fcast s42 fine-tune dirs (47):   $(ls -d runs/finetune_donorv4_fcast_s42_S0_global_all_*/ 2>/dev/null | wc -l)"
echo "lb1460 fine-tune dirs (67 of 95):   $(ls -d runs/finetune_lookback_c3_lb1460_*/ 2>/dev/null | wc -l)"
echo "lb1460 in the common results:       $(ls results/common_gate_v4 2>/dev/null | grep -ci lb1460) file(s)"
echo; echo "=================== donor_curve.csv (all pools, seed 42)"
column -s, -t results/eval_donor_v4/summary/donor_curve.csv 2>/dev/null | cut -c1-230 || echo "not found"

run $PY src/fig_levers.py
run $PY src/fig_levers.py --season all
run $PY src/fig_lookback.py
run $PY src/beats_climatology.py

LADDER=(--run 'Fourier benchmark=^bench_fourier_ridge_loo$'
        --run 'zero-shot (no Alaska data)=^abl_c3_statics_embed_[0-9]'
        --run 'fine-tuned, other river systems=^ft_t2_statics_embed_spatial5$'
        --run 'fine-tuned, all other gauges=^ft_t2_statics_embed_loo$'
        --run 'target gauge included=^ceiling_abl_c3_statics_embed_')
DONORS=(--run 'S0 all donors=fcast_s42_S0_global_all'
        --run 'S1 snow fraction=fcast_s42_S1_snowfrac'
        --run 'R_melt=fcast_s42_R_melt'
        --run 'CAMELS-US only=fcast_s42_D_camels_us'
        --run 'no GRDC=fcast_s42_D_no_grdc')
LNOTE="Same backbone (statics_embed): no Alaska data -> fine-tuned on other river systems -> on all other gauges -> target gauge included"
run $PY src/fig_regime_hydrographs.py --name ladder --note "$LNOTE" "${LADDER[@]}"
run $PY src/fig_regime_hydrographs.py --name ladder --norm --note "$LNOTE" "${LADDER[@]}"
run $PY src/fig_regime_hydrographs.py --name donors --note "All zero-shot: each model trained only on its donor pool, no Alaska data" "${DONORS[@]}"
run $PY src/fig_regime_hydrographs.py --name donors --norm --note "All zero-shot: each model trained only on its donor pool, no Alaska data" "${DONORS[@]}"
echo; ls -l results/figures/update/
