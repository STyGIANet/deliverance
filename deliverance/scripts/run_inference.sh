#!/bin/bash

########################################
# Online prefill. ONLINE_RPS accepts one rate or a space-separated sweep.
########################################
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$(realpath -m "${OUT:-$ROOT/local/online-$(date +%Y%m%d-%H%M%S-%N)}")
DATASETS=(${MODES:-longbench_qasper mixed_short_long longbench_multi_news longbench_gov_report longbench_hotpotqa})
RATES=(${ONLINE_RPS:-4 8 12})
if [[ "$1" == "--short" ]];then
	DATASETS=(longbench_qasper)
	RATES=(${ONLINE_RPS:-8})
elif [[ $# != 0 ]];then
	echo "Usage: $0 [--short]"
	exit 1
fi
MODEL=qwen3-30b-a3b
GPUS=8
MAX_CONTEXT=24576
KV_GIB=12
MAX_REQUESTS=32
# The prefill produces the first token. Stop before autoregressive decode.
MAX_NEW_TOKENS=1
SEED=${SEED:-1234}
METHODS=(${ONLINE_METHODS:-stock tbo_prefill deliverance cyclic recurse bwrecurse})
export LONGBENCH=${LONGBENCH:-/depot/shared/datasets/sources/longbench/data}
DEFAULT_PROMPTS=/depot/shared/datasets/moe-inference-datasets
PROMPT_ROOT=${DELIVERANCE_DATASET_ROOT:-$DEFAULT_PROMPTS}
CHECKPOINT_ROOT=${DELIVERANCE_CKPT_ROOT:-/depot/shared/megatron-checkpoints}
ADVENT_CUTLASS="$HOME/.venv/pycu130/lib/python3.12/site-packages/flashinfer/data/cutlass/include"
# Estimated directional bandwidths in GB/s. Pair and socket limits apply across sockets.
export CUT_PORT_GBPS=${CUT_PORT_GBPS:-55}
export CUT_PAIR_GBPS=${CUT_PAIR_GBPS:-55}
export CUT_SOCKET_GBPS=${CUT_SOCKET_GBPS:-110}
export ONLINE_METHODS="${METHODS[*]}"
export MAX_CONTEXT

########################################
# Environment and full dataset
########################################
cd "$ROOT"
if [[ ! -r .venv/bin/activate ]];then
	echo "Expected $ROOT/.venv"
	exit 1
fi
source .venv/bin/activate
if [[ "$PROMPT_ROOT" == /depot/deliverance/datasets/moe-inference-datasets && ! -d "$PROMPT_ROOT" ]];then
	PROMPT_ROOT="$DEFAULT_PROMPTS"
fi
export DELIVERANCE_DATASET_ROOT="$PROMPT_ROOT"
export DELIVERANCE_CKPT_ROOT="$CHECKPOINT_ROOT"
export CUTLASS_INCLUDE=${CUTLASS_INCLUDE:-$ADVENT_CUTLASS}
export PYTHONPATH="$ROOT:$PYTHONPATH"
export OMP_NUM_THREADS=2
export NCCL_RUNTIME_CONNECT=0
export TOKENIZERS_PARALLELISM=false
export DELIVERANCE_REQUIRE_GROUPED_GEMM=1
unset DELIVERANCE_FULL_FORWARD DELIVERANCE_TUNING PREFILL_METHOD

if [[ ! -s "$CHECKPOINT_ROOT/$MODEL/deliverance_model.json" ]];then
	echo "Missing checkpoint at $CHECKPOINT_ROOT/$MODEL"
	exit 1
fi
mkdir -p "$(dirname "$OUT")"
mkdir "$OUT"
if [[ $? != 0 ]];then
	echo "Choose a new writable OUT directory. Could not create $OUT"
	exit 1
fi
echo "Writing online results to $OUT"

########################################
# Each dataset and load gets one launch shared by all methods
########################################
for dataset in "${DATASETS[@]}";do
	for rate in "${RATES[@]}";do
		RUN="$OUT"
		if [[ ${#DATASETS[@]} -gt 1 || ${#RATES[@]} -gt 1 ]];then
			RUN="$OUT/$dataset/$rate"
		fi
		export ONLINE_RPS="$rate"
		export DELIVERANCE_ONLINE_OUT="$RUN"
		python -m deliverance.online prepare "$dataset" "$SEED" "$CHECKPOINT_ROOT/$MODEL"
		if [[ $? != 0 ]];then
			echo "Could not prepare $dataset at $rate requests/s"
			exit 1
		fi
		SAMPLES=$(wc -l < "$RUN/prompts.jsonl")

		python -m deliverance.exclusive bash deliverance/scripts/run_moe_inference.sh \
			--model "$MODEL" --ep "$GPUS" --gpus "$GPUS" --dataset "$RUN/prompts.jsonl" \
			--dispatcher alltoall --samples "$SAMPLES" --max-new-tokens "$MAX_NEW_TOKENS" \
			--max-seq-length "$MAX_CONTEXT" --kv-cache-gb "$KV_GIB" --output "$RUN/results.json" \
			-- --seed "$SEED" --seq-length "$MAX_CONTEXT" --moe-grouped-gemm --async-mode \
			--inference-dynamic-batching-max-tokens "$MAX_CONTEXT" --inference-dynamic-batching-block-size 256 \
			--inference-dynamic-batching-max-requests "$MAX_REQUESTS" \
			--inference-dynamic-batching-async-sched-mode legacy 2>&1 | tee "$RUN/run.log"
		STATUS=("${PIPESTATUS[@]}")
		if [[ ${STATUS[0]} != 0 || ${STATUS[1]} != 0 ]];then
			echo "Online run failed. See $RUN/run.log"
			exit 1
		fi

		python -m deliverance.online report "$OUT"
		if [[ $? != 0 ]];then
			echo "Could not validate online results in $RUN"
			exit 1
		fi
	done
done
echo "Online comparison saved in $OUT/summary.tsv"
