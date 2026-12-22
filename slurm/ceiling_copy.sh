#!/bin/bash
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
for d in runs/finetune_*_t2_lstm_alleligible_*; do
  n=ceiling_$(basename "$d" | sed 's/^finetune_//')
  [ -e "runs/$n" ] && continue
  mkdir "runs/$n"
  cp "$d/config.yml" "$d/model_epoch008.pt" "runs/$n/"
  cp -r "$d/train_data" "runs/$n/"
  echo "made runs/$n"
done
