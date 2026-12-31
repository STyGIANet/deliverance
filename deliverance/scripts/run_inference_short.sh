#!/bin/bash

########################################
# Online Qasper prefill. Example: ONLINE_RPS=12 ./run_inference_short.sh
########################################
ROOT=$(cd "$(dirname "$0")" && pwd)
exec bash "$ROOT/run_inference.sh" --short "$@"
