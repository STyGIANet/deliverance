#!/usr/bin/env bash
set -euo pipefail

# Run MoE inference with phase timing, then plot the timeline.
# Defaults can be overridden through environment variables, e.g.
#   DISPATCHER=alltoall bash deliverance/scripts/ezrun.sh
# With -i/--interactive, each value is prompted for (Enter keeps the default).

usage() {
    cat <<'EOF'
Usage: ezrun.sh [-i|--interactive] [-h|--help]

  -i, --interactive   Prompt for each value below (Enter keeps the default),
                      then confirm before launching
  -h, --help          Show this help

Values (environment variable: default):
  DISPATCHER   decomposed_alltoall
  MODEL        mistralai/Mixtral-8x7B-v0.1
  DATASET      longbench_qasper
  MAX_TOKENS   128            (--max-new-tokens)
  THRESH       67108864       (--moe-decomposed-thresh, bytes; decomposed only)
  COALESCE     0              (--moe-decomposed-coalesce-tokens; decomposed only)
  WARMUP       0              1 = untimed prefill warmup before the run (--prefill-warmup)
  EXTRA_ARGS   (empty)        extra Megatron flags, space-separated (e.g. --moe-grouped-gemm)
  PREFIX       <DATASET>_<DISPATCHER>
  TIMING_DIR   results/<PREFIX>
  PLOT_DIR     <TIMING_DIR>/plots
EOF
}

interactive=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        -i|--interactive) interactive=1 ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Error: unknown option: %s (see --help)\n' "$1" >&2; exit 2 ;;
    esac
    shift
done

DISPATCHER=${DISPATCHER:-decomposed_alltoall}
MODEL=${MODEL:-mistralai/Mixtral-8x7B-v0.1}
DATASET=${DATASET:-longbench_qasper}
MAX_TOKENS=${MAX_TOKENS:-128}
THRESH=${THRESH:-$((64 * 2**20))}
COALESCE=${COALESCE:-0}
WARMUP=${WARMUP:-0}
EXTRA_ARGS=${EXTRA_ARGS:-}

# ask VAR "Label": prompt with the current value as default.
ask() {
    local ans
    read -rp "$2 [${!1}]: " ans
    printf -v "$1" '%s' "${ans:-${!1}}"
}

if [[ $interactive == 1 ]]; then
    ask DISPATCHER "Dispatcher"
    ask MODEL "Model"
    ask DATASET "Dataset"
    ask MAX_TOKENS "Max new tokens"
    if [[ $DISPATCHER == decomposed_alltoall ]]; then
        ask THRESH "Decomposed threshold (bytes)"
        ask COALESCE "Coalesce tokens"
    fi
    ask WARMUP "Prefill warmup (0/1)"
fi

# Derived defaults follow the values chosen above.
PREFIX=${PREFIX:-${DATASET}_${DISPATCHER}}
[[ $interactive == 1 ]] && ask PREFIX "Prefix"
TIMING_DIR=${TIMING_DIR:-results/${PREFIX}}
[[ $interactive == 1 ]] && ask TIMING_DIR "Timing dir"
PLOT_DIR=${PLOT_DIR:-${TIMING_DIR}/plots}

launcher_args=()
[[ $WARMUP == 1 ]] && launcher_args+=(--prefill-warmup)
megatron_args=()
if [[ $DISPATCHER == decomposed_alltoall ]]; then
    megatron_args+=(--moe-decomposed-thresh "$THRESH"
                    --moe-decomposed-coalesce-tokens "$COALESCE")
fi
# Word-split on purpose: EXTRA_ARGS holds plain flags without spaces inside values.
read -ra extra <<< "$EXTRA_ARGS"
megatron_args+=("${extra[@]}")

cat <<EOF
Dispatcher : $DISPATCHER
Model      : $MODEL
Dataset    : $DATASET
Max tokens : $MAX_TOKENS
Warmup     : $WARMUP
Megatron   : ${megatron_args[*]:-(none)}
Timing dir : $TIMING_DIR
Plot dir   : $PLOT_DIR (prefix $PREFIX)
EOF

if [[ $interactive == 1 ]]; then
    read -rp "Proceed? [Y/n]: " ans
    [[ ${ans:-Y} =~ ^[Yy] ]] || { echo "Aborted."; exit 1; }
fi

if compgen -G "${TIMING_DIR}/rank*.jsonl" >/dev/null; then
    # The timing writer opens rank files exclusively, so the run would fail later.
    echo "Error: ${TIMING_DIR} already has rank*.jsonl; pick another TIMING_DIR." >&2
    exit 2
fi

bash deliverance/scripts/run_moe_inference.sh \
    --model "$MODEL" --dataset "$DATASET" --dispatcher "$DISPATCHER" \
    --max-new-tokens "$MAX_TOKENS" --timing-dir "$TIMING_DIR" "${launcher_args[@]}" \
    -- "${megatron_args[@]}"

python deliverance/scripts/plot_moe_timeline.py "$TIMING_DIR" \
    --step 0 1 10 --layer 1 2 18 \
    --out "$PLOT_DIR" --prefix "$PREFIX" --ranks 0 1 2 3 4 5 6 7 --zoom
