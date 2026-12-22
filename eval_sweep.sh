#!/bin/bash
# re-evaluate the sweep runs after the test_start_date fix.
# run from the repo root, inside the neuralhydrology env, ON A COMPUTE NODE.
set -uo pipefail
fail=0

R="runs/finetune_nse_v3_sweepa_lr1e5_ep8_full_15041200_2508_173310"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepa_lr1e5_ep8_full_15052800_2508_190726"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepa_lr1e5_ep8_full_15056210_2508_215015"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepa_lr1e5_ep8_full_15100000_2508_204952"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepa_lr1e5_ep8_full_15129500_2508_202244"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepa_lr1e5_ep8_full_15238982_2508_163220"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepa_lr1e5_ep8_full_15258000_2508_180950"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepa_lr1e5_ep8_full_15274600_2508_184307"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepa_lr1e5_ep8_full_15292800_2508_212306"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepa_lr1e5_ep8_full_15293200_2508_194935"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepa_lr1e5_ep8_full_15294005_2508_211102"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepb_lr2e6_ep8_full_15041200_2508_174543"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepb_lr2e6_ep8_full_15052800_2508_192533"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepb_lr2e6_ep8_full_15056210_2508_215647"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepb_lr2e6_ep8_full_15100000_2508_205307"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepb_lr2e6_ep8_full_15129500_2508_203148"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepb_lr2e6_ep8_full_15238982_2508_165955"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepb_lr2e6_ep8_full_15258000_2508_182156"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepb_lr2e6_ep8_full_15274600_2508_185525"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepb_lr2e6_ep8_full_15292800_2508_213811"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepb_lr2e6_ep8_full_15293200_2508_195837"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepb_lr2e6_ep8_full_15294005_2508_211401"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepc_lr1e5_ep3_full_15041200_2508_175448"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepc_lr1e5_ep3_full_15052800_2508_193132"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepc_lr1e5_ep3_full_15056210_2508_215929"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepc_lr1e5_ep3_full_15100000_2508_205859"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepc_lr1e5_ep3_full_15129500_2508_204049"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepc_lr1e5_ep3_full_15238982_2508_172409"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepc_lr1e5_ep3_full_15258000_2508_183357"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepc_lr1e5_ep3_full_15274600_2508_185817"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepc_lr1e5_ep3_full_15292800_2508_214109"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepc_lr1e5_ep3_full_15293200_2508_201341"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepc_lr1e5_ep3_full_15294005_2508_211402"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepd_lr1e5_ep8_headonly_15041200_2508_180349"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepd_lr1e5_ep8_headonly_15052800_2508_194033"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepd_lr1e5_ep8_headonly_15056210_2508_220530"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepd_lr1e5_ep8_headonly_15100000_2508_210500"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepd_lr1e5_ep8_headonly_15129500_2508_204652"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepd_lr1e5_ep8_headonly_15238982_2508_172711"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepd_lr1e5_ep8_headonly_15258000_2508_184306"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepd_lr1e5_ep8_headonly_15274600_2508_190726"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepd_lr1e5_ep8_headonly_15292800_2508_214415"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepd_lr1e5_ep8_headonly_15293200_2508_202244"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

R="runs/finetune_nse_v3_sweepd_lr1e5_ep8_headonly_15294005_2508_212305"
L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)
if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else
  E=$(basename "$L" .pt | sed 's/model_epoch//')
  rm -rf "$R/test"
  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test || { echo "EVAL FAILED $R"; fail=$((fail+1)); }
fi

echo "failures: $fail"