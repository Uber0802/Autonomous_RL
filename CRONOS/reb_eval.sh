EVAL_FLAGS="--eval-mode single --eval-pose-sets 4 --eval-rounds 0-3 --eval-domains in_domain,out_of_domain,stacked,close"

# --- 655,360 steps (end of the first half) ---
# RUN_OUT_DIR=/mnt/scratch/AutoRL_Dian/CRONOS_Reb/eval/gy_T80_655K  bash scripts/eval.sh /mnt/scratch/AutoRL_Dian/CRONOS_Reb/T80/wandb/run-20261114_104556-ulvrxeqy/glob/episode_0128 - 0 4 $EVAL_FLAGS
# RUN_OUT_DIR=/mnt/scratch/AutoRL_Dian/CRONOS_Reb/eval/gy_T320_655K bash scripts/eval.sh /mnt/scratch/AutoRL_Dian/CRONOS_Reb/T320/wandb/run-20261115_110137-tfmf3k9s/glob/episode_0032 - 0 4 $EVAL_FLAGS
# RUN_OUT_DIR=/mnt/scratch/AutoRL_Dian/CRONOS_Reb/eval/rb_T80_655K  bash scripts/eval.sh /mnt/scratch/AutoRL_Dian/CRONOS_Reb/red_blue/T80/wandb/run-20261114_145248-gqsan2or/glob/episode_0128 - 0 4 $EVAL_FLAGS
# RUN_OUT_DIR=/mnt/scratch/AutoRL_Dian/CRONOS_Reb/eval/rb_T320_655K bash scripts/eval.sh /mnt/scratch/AutoRL_Dian/CRONOS_Reb/red_blue/T320/wandb/run-20261114_145302-110mm1tv/glob/episode_0032 - 0 4 $EVAL_FLAGS

RUN_OUT_DIR=/mnt/scratch/AutoRL_Dian/CRONOS_Reb/eval/gy_T80_327K  bash scripts/eval.sh /mnt/scratch/AutoRL_Dian/CRONOS_Reb/T80/wandb/run-20261114_104556-ulvrxeqy/glob/episode_0064 - 0 7 $EVAL_FLAGS
RUN_OUT_DIR=/mnt/scratch/AutoRL_Dian/CRONOS_Reb/eval/rb_T80_327K  bash scripts/eval.sh /mnt/scratch/AutoRL_Dian/CRONOS_Reb/red_blue/T80/wandb/run-20261114_145248-gqsan2or/glob/episode_0064 - 7 4 $EVAL_FLAGS