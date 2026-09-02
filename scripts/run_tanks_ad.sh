export CUDA_VISIBLE_DEVICES=$1
dataset=$2
workspace=$3

# --- Base 3DGS / CoR-GS training options --------------------------------------
DOWNSCALE=4          # -r: image downscale factor
N_VIEWS=3             # number of sparse training views
ITERATIONS=10000
POSITION_LR_MAX_STEPS=10000
DENSIFY_UNTIL_ITER=10000
DENSIFY_GRAD_THRESHOLD=0.0005  # overridden per-phase by the AD-GS thresholds below
GAUSSIANS_N=2          # number of co-trained Gaussian fields (1 or 2)
SAMPLE_PSEUDO_INTERVAL=1
START_SAMPLE_PSEUDO=500

# --- AD-GS: Alternating Densification schedule (Sec. 3.3.1) -----------------
# N_W: iterations trained with photometric loss only before alternation starts.
ALT_WARMUP_ITERS=1500
# N_H + N_L: length of one full high-/low-densification cycle (after warm-up).
ALT_CYCLE_LEN=200
# N_H: length of the high-densification part of each cycle (must be <= ALT_CYCLE_LEN).
ALT_HIGH_DENS_ITERS=100

# --- AD-GS: depth regularization (edge-aware smoothness + range loss, Eq. 7) ---
DEPTH_SMOOTH_WEIGHT=0.01
DEPTH_RANGE_WEIGHT=0.001

# --- AD-GS: per-phase densification thresholds -------------------------------
# (gradient threshold tau_pos controls splitting/cloning, prune threshold
# epsilon_alpha controls pruning; see README.md for what each phase does)
WARMUP_DENSIFY_GRAD_THRESHOLD=0.0005
WARMUP_PRUNE_THRESHOLD=0.005
LOW_DENS_GRAD_THRESHOLD=0.0005
LOW_DENS_PRUNE_THRESHOLD=0.1
HIGH_DENS_GRAD_THRESHOLD=0.0002
HIGH_DENS_PRUNE_THRESHOLD=0.005

# --- Dual-field co-regularization (inherited from CoR-GS) --------------------
# --coprune is off by default here (matching run_tanks.sh); add it to the
# train.py call below to enable cross-field point-cloud pruning.
COPRUNE_THRESHOLD=5
COPRUNE_INTERVAL=500


python train.py \
--source_path $dataset -m $workspace \
--eval -r $DOWNSCALE --n_views $N_VIEWS \
--random_background \
--iterations $ITERATIONS --position_lr_max_steps $POSITION_LR_MAX_STEPS \
--densify_until_iter $DENSIFY_UNTIL_ITER \
--densify_grad_threshold $DENSIFY_GRAD_THRESHOLD \
--gaussiansN $GAUSSIANS_N \
--coreg --sample_pseudo_interval $SAMPLE_PSEUDO_INTERVAL --start_sample_pseudo $START_SAMPLE_PSEUDO \
--alt_warmup_iters $ALT_WARMUP_ITERS \
--alt_cycle_len $ALT_CYCLE_LEN \
--alt_high_dens_iters $ALT_HIGH_DENS_ITERS \
--depth_smooth_weight $DEPTH_SMOOTH_WEIGHT \
--depth_range_weight $DEPTH_RANGE_WEIGHT \
--warmup_densify_grad_threshold $WARMUP_DENSIFY_GRAD_THRESHOLD \
--warmup_prune_threshold $WARMUP_PRUNE_THRESHOLD \
--low_dens_grad_threshold $LOW_DENS_GRAD_THRESHOLD \
--low_dens_prune_threshold $LOW_DENS_PRUNE_THRESHOLD \
--high_dens_grad_threshold $HIGH_DENS_GRAD_THRESHOLD \
--high_dens_prune_threshold $HIGH_DENS_PRUNE_THRESHOLD \
--coprune_threshold $COPRUNE_THRESHOLD \
--coprune_interval $COPRUNE_INTERVAL


python render.py \
--source_path $dataset -m $workspace \
--iteration $ITERATIONS --video

python metrics.py \
--source_path $dataset -m $workspace \
