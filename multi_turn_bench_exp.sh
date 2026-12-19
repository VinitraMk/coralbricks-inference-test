for C in 16 32 64 96 128; do
  for T in 1 2 3 4; do
    FILE="data/multi_turn/mt_c${C}_t${T}.jsonl"
    N=$(wc -l < "$FILE")
    echo "================ Exp 6 APC OFF — C=${C} Turn ${T} (N=${N}) ================"
    vllm bench serve \
      --backend openai-chat --base-url http://127.0.0.1:8000 --endpoint /v1/chat/completions \
      --model Qwen/Qwen3.5-122B-A10B-FP8 --dataset-name custom --dataset-path "$FILE" \
      --custom-output-len 256 --num-prompts "$N" --max-concurrency "$C" \
      --request-rate inf --metric-percentiles 50,95,99 --disable-shuffle \
      --save-result --result-dir results --result-filename "exp6_fp8kv_aot_apc_off_c${C}_t${T}.json"
  done
done