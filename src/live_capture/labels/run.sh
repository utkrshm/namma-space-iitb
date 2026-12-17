#!/bin/bash
# after pose alignment frees the GPU: second-look verification of the landmarks (Qwen3.5-4B, vLLM)
until grep -q "pose_refine exit" /home/utkarsh/final_capture/splat/refine.log; do sleep 10; done
cd /home/utkarsh/final_capture/labeling
VLLM_USE_FLASHINFER_SAMPLER=0 /home/utkarsh/vllm-env/bin/python -I worker.py verify/requests.jsonl verify/results.jsonl /home/utkarsh/utkarsh-r2-submission/weights/qwen3.5-4b --max-new-tokens 80 --long-side 768 2>&1 | grep -v "^INFO\|^(EngineCore\|^DEBUG" | tail -20
status=${PIPESTATUS[0]}
echo "$(date) verify exit $status"
