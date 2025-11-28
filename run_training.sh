#!/bin/bash

# Define variables
MODEL_NAME="facebook/nllb-200-600m"
DATASET_NAME="LocalDoc/azerbaijani-english-parallel-corpus"
NEW_REPO_NAME="nllb-200-600m-az-en-v1"
OUTPUT_DIR="./nllb-az-en-checkpoints"

# Login validation (uncomment if needed, or ensure login is done beforehand)
# huggingface-cli login

# Launch training with 8 GPUs
torchrun --nproc_per_node=8 train_nllb.py \
    --model_name_or_path $MODEL_NAME \
    --dataset_name $DATASET_NAME \
    --source_column "az" \
    --target_column "en" \
    --output_dir $OUTPUT_DIR \
    --new_repo_name $NEW_REPO_NAME \
    --push_to_hub_private True \
    --push_to_hub True \
    --per_device_train_batch_size 32 \
    --per_device_eval_batch_size 32 \
    --gradient_accumulation_steps 2 \
    --learning_rate 2e-5 \
    --num_train_epochs 3 \
    --logging_steps 50 \
    --evaluation_strategy "steps" \
    --eval_steps 500 \
    --save_steps 1000 \
    --save_total_limit 2 \
    --bf16 True \
    --ddp_find_unused_parameters False \
    --predict_with_generate True \
    --report_to "wandb"
