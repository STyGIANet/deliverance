#!/bin/bash

########################################
# Qwen3 EP training, two microbatches per rank
########################################

# Use all visible GPUs by default. Select 2-32 peer ranks dividing the expert count.
export GPUS=${GPUS:-}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$(realpath -m "${OUT:-$ROOT/local/training-$(date +%Y%m%d-%H%M%S)}")
NAME=qwen3-30b-a3b
MODEL="${DELIVERANCE_CKPT_ROOT:-/depot/shared/megatron-checkpoints}/$NAME"
CACHE=${HF_HUB_CACHE:-/depot/shared/.cache/huggingface/hub}
GSM8K=${GSM8K:-$CACHE/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet}
PG19=${PG19:-$CACHE/datasets--emozilla--pg19/snapshots/c021754c8e01c5b1cc83a1f549c1f97fbbb756b8/data/train-00000-of-00023-5263dc4323e881d2.parquet}
DATASETS=(${DATASETS:-gsm8k pg19})
METHODS=(calibrate stock megatron_ep_overlap persistent_mw deliverance bvn original_mw)
TRAIN_TRACE=${TRAIN_TRACE:-$ROOT/local/qwen-long-181936}
ADVENT_CUTLASS="$HOME/.venv/pycu130/lib/python3.12/site-packages/flashinfer/data/cutlass/include"
CHECK_ARGS=(--replay-only --standalone-training)
SEQ=4096
export STEPS=${STEPS:-32}
export WARMUP=${WARMUP:-5}
PY_ENV=${VIRTUAL_ENV:-$CONDA_PREFIX}

########################################
# Use the active environment or the repository .venv
########################################

if [[ -z "$PY_ENV" && -r "$ROOT/.venv/bin/activate" && -x "$ROOT/.venv/bin/python" ]];then
	source "$ROOT/.venv/bin/activate"
	PY_ENV=$VIRTUAL_ENV
fi

if [[ -z "$PY_ENV" ]] || ! python -I -c 'import os, sys; sys.exit(os.path.realpath(sys.prefix) != os.path.realpath(sys.argv[1]))' "$PY_ENV" 2>/dev/null;then
	echo "No usable Python environment. Activate a Megatron environment with CUDA PyTorch." >&2
	printf '  source %q\n' "$ROOT/.venv/bin/activate" >&2
	echo "Deliverance installs automatically. For a manual install, run" >&2
	printf '  python -m pip install --no-index --no-deps --no-build-isolation %q\n' "$ROOT/deliverance" >&2
	printf '  %q\n' "$ROOT/deliverance/scripts/run_training.sh" >&2
	exit 1
fi

if [[ -z "$GPUS" ]];then
	GPUS=$(python -c 'import torch; print(torch.cuda.device_count())')
fi
if [[ ! "$GPUS" =~ ^[1-9][0-9]*$ || $GPUS -lt 2 || $GPUS -gt 32 ]];then
	echo "Set GPUS to the number of peer-accessible GPUs (2-32)"
	exit 1
fi
BATCH=$((2 * GPUS))

if [[ ! -s "$MODEL/deliverance_model.json" || $STEPS -lt 1 || $WARMUP -lt 1 ]];then
	echo "Check $MODEL and set positive STEPS and WARMUP"
	exit 1
fi
TRACE_FILES=("$TRAIN_TRACE"/layer24-step0-rank*.pt)
if [[ -s "$TRAIN_TRACE/layer24-step0-rank0.pt" && ${#TRACE_FILES[@]} -eq $GPUS ]];then
	CHECK_ARGS=(--trace "$TRAIN_TRACE" --standalone-training)
fi

########################################
# Environment and EP replay
########################################

cd "$ROOT"
if [[ -e "$OUT" ]];then
	echo "Output directory already exists. Choose a new OUT instead of $OUT"
	exit 1
fi
if [[ -z "$CUTLASS_INCLUDE" && -s "$ADVENT_CUTLASS/cutlass/version.h" ]];then
	export CUTLASS_INCLUDE="$ADVENT_CUTLASS"
fi
export PYTHONPATH="$ROOT:$PYTHONPATH"
export NCCL_RUNTIME_CONNECT=0
export OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export DELIVERANCE_REQUIRE_GROUPED_GEMM=1
unset MOE_PHASE_TIMING_DIR DELIVERANCE_FULL_FORWARD DELIVERANCE_TUNING

########################################
# Install Deliverance once in the active environment
########################################

if ! python -I -m pip show deliverance > /dev/null 2>&1;then
	echo "Installing Deliverance from $ROOT/deliverance"
	python -I -m pip install --no-index --no-deps --no-build-isolation "$ROOT/deliverance"
	if [[ $? != 0 ]];then
		echo "Could not install Deliverance in $PY_ENV. Check pip and hatchling."
		exit 1
	fi
fi

if ! python -I -c 'from importlib.metadata import version; import deliverance.backend; print("Deliverance", version("deliverance"))';then
	echo "Could not load Deliverance from $PY_ENV"
	exit 1
fi

mkdir -p "$OUT"
if [[ $? != 0 ]];then
	echo "Cannot create $OUT"
	exit 1
fi
echo "Writing results to $OUT"
git rev-parse HEAD > "$OUT/commit.txt"
git diff HEAD > "$OUT/tracked.diff"
sha256sum deliverance/*.py deliverance/tests/*.py deliverance/scripts/run_*.sh deliverance/backend/*.{py,cpp,cu,cuh} > "$OUT/sources.sha256"
nvidia-smi --query-gpu=index,uuid --format=csv,noheader > "$OUT/gpu-uuid.csv"
nvidia-smi topo -m > "$OUT/topology.txt"

echo "Validating Deliverance forward and backward megakernels on EP"
python -m deliverance.exclusive timeout --foreground --kill-after=20s 10m \
	python -m torch.distributed.run --standalone --nproc-per-node "$GPUS" \
	--module deliverance.tests "${CHECK_ARGS[@]}" 2>&1 | tee "$OUT/replay.log"
STATUS=("${PIPESTATUS[@]}")
if [[ ${STATUS[0]} != 0 || ${STATUS[1]} != 0 ]];then
	echo "EP forward or backward validation failed. See $OUT/replay.log"
	exit 1
fi

########################################
# Fixed comparison settings
########################################

mapfile -t MODEL_ARGS < <(python -c 'import json,sys; d=json.load(open(sys.argv[1])); print(*d["megatron_args"],"--tokenizer-type",d["tokenizer_type"],"--tokenizer-model",d["tokenizer_model"],sep="\n")' "$MODEL/deliverance_model.json")
if [[ ${#MODEL_ARGS[@]} -lt 4 ]];then
	echo "Cannot read model parameters from $MODEL"
	exit 1
fi
TRAIN_ARGS=(
	--load "$MODEL" --finetune --no-load-optim --no-load-rng --auto-detect-ckpt-format
	--dist-ckpt-strictness raise_all --no-use-tokenizer-model-from-checkpoint-args
	--split 100,0,0 --seq-length "$SEQ" --num-workers 2
	--expert-model-parallel-size "$GPUS" --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1
	--moe-grouped-gemm --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 0.001
	--bf16 --no-gradient-accumulation-fusion --use-distributed-optimizer --accumulate-allreduce-grads-in-fp32
	--micro-batch-size 1 --global-batch-size "$BATCH" --train-iters "$((STEPS+WARMUP))"
	--lr 1e-5 --min-lr 1e-6 --lr-decay-style cosine --lr-warmup-iters "$WARMUP"
	--adam-beta1 0.9 --adam-beta2 0.95 --weight-decay 0.1 --clip-grad 1.0
	--attention-dropout 0 --hidden-dropout 0 --seed 1234
	--manual-gc --manual-gc-interval 100 --log-interval 1 --log-throughput --eval-iters 0 --eval-interval "$((WARMUP+STEPS+1))"
)

########################################
# Index once, restart from the checkpoint for each method
########################################

for dataset in "${DATASETS[@]}";do
	if [[ "$dataset" == gsm8k ]];then
		CORPUS="$GSM8K"
	elif [[ "$dataset" == pg19 ]];then
		CORPUS="$PG19"
	else
		echo "Unknown training corpus $dataset"
		exit 1
	fi
	RUN="$OUT/$dataset"
	export STEP_PROFILE="$RUN/calibrate"
	DATA="$RUN/$dataset"
	mkdir "$RUN"
	if [[ $? != 0 || ! -s "$CORPUS" ]];then
		echo "Check $RUN and the training split at $CORPUS"
		exit 1
	fi
	python -m deliverance.workloads train "$dataset" "$MODEL" "$CORPUS" "$DATA"
	if [[ $? != 0 ]];then
		echo "Training data preparation failed for $dataset"
		exit 1
	fi

	for method in "${METHODS[@]}";do
		export STEP_METHOD="$method"
		export STEP_OUT="$RUN/$method"
		mkdir "$STEP_OUT"
		if [[ $? != 0 ]];then
			echo "Cannot create $STEP_OUT"
			exit 1
		fi
		cp "$OUT/gpu-uuid.csv" "$OUT/topology.txt" "$STEP_OUT/"
		if [[ $? != 0 ]];then
			echo "Could not save rank topology"
			exit 1
		fi

		unset DELIVERANCE_TUNING DELIVERANCE_FULL_FORWARD
		DISPATCHER=alltoall
		OVERLAP_ARGS=()
		if [[ "$method" == calibrate ]];then
			export DELIVERANCE_FULL_FORWARD="$STEP_PROFILE"
		elif [[ "$method" == deliverance || "$method" == persistent_mw ]];then
			DISPATCHER=deliverance
			export DELIVERANCE_TUNING="$STEP_PROFILE/tuning.json"
		elif [[ "$method" == megatron_ep_overlap ]];then
			OVERLAP_ARGS=(--overlap-moe-expert-parallel-comm)
		fi
		ARGS=("${MODEL_ARGS[@]}" "${TRAIN_ARGS[@]}" --data-path "$DATA" --moe-token-dispatcher-type "$DISPATCHER" "${OVERLAP_ARGS[@]}")
		printf '%s\n' "${ARGS[@]}" > "$STEP_OUT/megatron-args.txt"
		echo "Training $NAME on $dataset with $method"
		python -m deliverance.exclusive python -m torch.distributed.run --standalone --nproc-per-node "$GPUS" \
			--module deliverance.training "${ARGS[@]}" 2>&1 | tee "$STEP_OUT/run.log"
		STATUS=("${PIPESTATUS[@]}")
		if [[ ${STATUS[0]} != 0 || ${STATUS[1]} != 0 ]];then
			echo "Training failed. See $STEP_OUT/run.log"
			exit 1
		fi
	done

	python -m deliverance.report train "$RUN" "$NAME"
	if [[ $? != 0 ]];then
		echo "Invalid training results for $dataset"
		exit 1
	fi
done

awk 'FNR == 1 && NR > 1 {next} {print}' "$OUT"/*/results.tsv > "$OUT/results.tsv"
if [[ $? != 0 ]];then
	echo "Could not combine training tables"
	exit 1
fi
echo "Training table saved in $OUT/results.tsv"
