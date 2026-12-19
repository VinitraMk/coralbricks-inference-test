# Once Tab 1 prints Application startup complete:
vllm bench serve \
  --backend openai-chat --base-url http://127.0.0.1:8000 --endpoint /v1/chat/completions \
  --model Qwen/Qwen3.5-122B-A10B-FP8 --dataset-name custom --dataset-path data/openhands_cold_mix.jsonl \
  --custom-output-len 256 --num-warmups 2 --num-prompts 16 --max-concurrency 1 \
  --request-rate inf --metric-percentiles 50,95,99 \
  --save-result --result-dir results --result-filename exp2b_cold_chunk16384_c1.json

for C in 8 16 32 64; do
  vllm bench serve \
    --backend openai-chat --base-url http://127.0.0.1:8000 --endpoint /v1/chat/completions \
    --model Qwen/Qwen3.5-122B-A10B-FP8 --dataset-name custom --dataset-path data/openhands_cold_mix.jsonl \
    --custom-output-len 256 --num-warmups 2 --num-prompts 100 --max-concurrency "$C" \
    --request-rate inf --metric-percentiles 50,95,99 \
    --save-result --result-dir results --result-filename "exp2b_cold_chunk16384_c${C}.json"
done
