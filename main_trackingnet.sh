#!/bin/bash

data=TrackingNet
model_name=base_plus
max_num_indices=30
selection_strategy=s2l_pos_feat_v2
bias_mode=kalman_pos
bias_type=v3
alpha=0.3

exp_name=samite_${data}_${model_name}
python scripts/main_trackingnet.py \
    --data=${data} \
    --exp_name=${exp_name} \
    --model_name=${model_name} \
    --max_num_indices=${max_num_indices} \
    --selection_strategy=${selection_strategy} \
    --bias_mode=${bias_mode} \
    --bias_type=${bias_type} \
    --use_prior_prompt \
    --alpha=${alpha} 2>&1 | tee ${exp_name}.log
