#!/bin/bash

########################################
# Qwen3 EP prefill
########################################

# Use all visible GPUs by default. Select 2-32 peer ranks dividing the expert count.
export GPUS=${GPUS:-}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$(realpath -m "${OUT:-$ROOT/local/prefill-$(date +%Y%m%d-%H%M%S)}")
MODEL=${MODEL:-qwen3-30b-a3b}
DATASETS=(${MODES:-longbench_qasper mixed_short_long longbench_multi_news longbench_gov_report longbench_hotpotqa})
ADVENT_CUTLASS="$HOME/.venv/pycu130/lib/python3.12/site-packages/flashinfer/data/cutlass/include"
CHECK_ARGS=(--replay-only)
METHODS=(stock tbo_prefill bvn original_mw persistent_mw_serial persistent_mw_fixed persistent_mw deliverance)
export PREFILL_WARMUP=${PREFILL_WARMUP:-5}
export MAX_CONTEXT=8192
export RANK_TOKENS=16384
export KV_GIB=4
export DELIVERANCE_CKPT_ROOT=${DELIVERANCE_CKPT_ROOT:-/depot/shared/megatron-checkpoints}
DEFAULT_PROMPTS=/depot/shared/datasets/moe-inference-datasets
PROMPT_ROOT=${DELIVERANCE_DATASET_ROOT:-$DEFAULT_PROMPTS}
export LONGBENCH=${LONGBENCH:-/depot/shared/datasets/sources/longbench/data}
export FULL_REPS=${FULL_REPS:-32}
CHECKPOINT="$DELIVERANCE_CKPT_ROOT/$MODEL"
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
	printf '  %q\n' "$ROOT/deliverance/scripts/run_inference.sh" >&2
	exit 1
fi

if [[ -z "$GPUS" ]];then
	GPUS=$(python -c 'import torch; print(torch.cuda.device_count())')
fi
if [[ ! "$GPUS" =~ ^[1-9][0-9]*$ || $GPUS -lt 2 || $GPUS -gt 32 ]];then
	echo "Set GPUS to the number of peer-accessible GPUs (2-32)"
	exit 1
fi
export SAMPLES=${SAMPLES:-$((2 * GPUS))}

if [[ ! -s "$CHECKPOINT/deliverance_model.json" || $SAMPLES -lt $GPUS || $FULL_REPS -lt 1 || $PREFILL_WARMUP -lt 1 ]];then
	echo "Need a converted Qwen3 MoE checkpoint at $CHECKPOINT, at least $GPUS prompts and positive FULL_REPS and PREFILL_WARMUP"
	exit 1
fi

########################################
# Environment
########################################

cd "$ROOT"
if [[ -e "$OUT" ]];then
	echo "Output directory already exists. Choose a new OUT instead of $OUT"
	exit 1
fi
# Advent's activation script exports a legacy prompt root.
if [[ "$PROMPT_ROOT" == /depot/deliverance/datasets/moe-inference-datasets && ! -d "$PROMPT_ROOT" ]];then
	PROMPT_ROOT="$DEFAULT_PROMPTS"
fi
export DELIVERANCE_DATASET_ROOT="$PROMPT_ROOT"
echo "Prepared prompts from $DELIVERANCE_DATASET_ROOT"
if [[ -z "$CUTLASS_INCLUDE" && -s "$ADVENT_CUTLASS/cutlass/version.h" ]];then
	export CUTLASS_INCLUDE="$ADVENT_CUTLASS"
fi
export PYTHONPATH="$ROOT:$PYTHONPATH"
export NCCL_RUNTIME_CONNECT=0
export OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export DELIVERANCE_REQUIRE_GROUPED_GEMM=1
unset MOE_PHASE_TIMING_DIR DELIVERANCE_FULL_FORWARD DELIVERANCE_TUNING PREFILL_METHOD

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

########################################
# Check prompt lengths before using the GPUs
########################################

for dataset in "${DATASETS[@]}";do
	echo "Prefill $MODEL on $dataset, $SAMPLES requests and $FULL_REPS rounds"
	export DELIVERANCE_FULL_FORWARD="$OUT/$dataset"
	mkdir "$DELIVERANCE_FULL_FORWARD"
	if [[ $? != 0 ]];then
		echo "Cannot create workload directory for $dataset"
		exit 1
	fi
	cp "$OUT/gpu-uuid.csv" "$OUT/topology.txt" "$DELIVERANCE_FULL_FORWARD/"
	if [[ $? != 0 ]];then
		echo "Could not save topology for $dataset"
		exit 1
	fi

	python -m deliverance.workloads prefill "$dataset" "$CHECKPOINT" "$DELIVERANCE_DATASET_ROOT" "$DELIVERANCE_FULL_FORWARD/prompts.jsonl"
	if [[ $? != 0 ]];then
		echo "Could not prepare $dataset"
		exit 1
	fi

done

########################################
# Check the kernel once, then measure all workloads
########################################

python -m deliverance.exclusive timeout --foreground --kill-after=20s 10m \
	python -m torch.distributed.run --standalone --nproc-per-node "$GPUS" \
	--module deliverance.tests "${CHECK_ARGS[@]}" 2>&1 | tee "$OUT/replay.log"
STATUS=("${PIPESTATUS[@]}")
if [[ ${STATUS[0]} != 0 || ${STATUS[1]} != 0 ]];then
	echo "EP validation failed. See $OUT/replay.log"
	exit 1
fi

########################################
# One fresh EP process group per method
########################################

OFFSET=0
for dataset in "${DATASETS[@]}";do
	RUN="$OUT/$dataset"
	ORDER=(calibrate "${METHODS[@]:OFFSET}" "${METHODS[@]:0:OFFSET}")
	printf '%s\n' "${ORDER[@]}" > "$RUN/order.txt"
	OFFSET=$(( (OFFSET + 1) % ${#METHODS[@]} ))

	for method in "${ORDER[@]}";do
		export PREFILL_METHOD="$method"
		export DELIVERANCE_FULL_FORWARD="$RUN/$method"
		mkdir "$DELIVERANCE_FULL_FORWARD"
		if [[ $? != 0 ]];then
			echo "Cannot create method directory for $method"
			exit 1
		fi
		cp "$RUN/gpu-uuid.csv" "$RUN/topology.txt" "$RUN/context.json" "$DELIVERANCE_FULL_FORWARD/"
		if [[ $? != 0 ]];then
			echo "Could not copy topology and context for $method"
			exit 1
		fi
		unset DELIVERANCE_TUNING
		if [[ "$method" == deliverance || "$method" == persistent_* ]];then
			export DELIVERANCE_TUNING="$RUN/calibrate/tuning.json"
		fi
		echo "Running $MODEL on $dataset with $method"
		python -m deliverance.exclusive bash deliverance/scripts/run_moe_inference.sh \
			--model "$MODEL" --ep "$GPUS" --gpus "$GPUS" --dataset "$RUN/prompts.jsonl" \
			--dispatcher alltoall --samples "$SAMPLES" --max-new-tokens 1 --max-seq-length "$MAX_CONTEXT" --kv-cache-gb "$KV_GIB" \
			--output "$DELIVERANCE_FULL_FORWARD/results.json" -- --seed 1234 --seq-length "$MAX_CONTEXT" --moe-grouped-gemm \
			--inference-dynamic-batching-max-tokens "$RANK_TOKENS" --inference-dynamic-batching-block-size 256 \
			--inference-dynamic-batching-async-sched-mode legacy 2>&1 | tee "$DELIVERANCE_FULL_FORWARD/run.log"
		STATUS=("${PIPESTATUS[@]}")
		if [[ ${STATUS[0]} != 0 || ${STATUS[1]} != 0 ]];then
			echo "Prefill failed for $dataset with $method"
			exit 1
		fi
		if [[ "$method" == calibrate ]];then
			if [[ ! -s "$RUN/calibrate/transfer.json" || ! -s "$RUN/calibrate/tuning.json" ]];then
				echo "Missing calibration results for $dataset"
				exit 1
			fi
		elif [[ ! -s "$DELIVERANCE_FULL_FORWARD/trials.csv" || ! -s "$DELIVERANCE_FULL_FORWARD/warmup.csv" ]];then
			echo "Incomplete trials for $dataset with $method"
			exit 1
		fi
	done

	python -m deliverance.report prefill "$RUN" "$MODEL"
	if [[ $? != 0 ]];then
		echo "Invalid prefill results for $dataset"
		exit 1
	fi
done

awk 'FNR == 1 && NR > 1 {next} {print}' "$OUT"/*/results.tsv > "$OUT/results.tsv"
if [[ $? != 0 ]];then
	echo "Could not combine prefill tables"
	exit 1
fi
echo "Prefill table saved in $OUT/results.tsv"
