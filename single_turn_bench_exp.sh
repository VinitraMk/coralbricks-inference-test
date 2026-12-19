# C=1 (16 prompts)
vllm bench serve \
  --backend openai-chat --base-url http://127.0.0.1:8000 --endpoint /v1/chat/completions \
  --model Qwen/Qwen3.5-122B-A10B-FP8 --dataset-name custom --dataset-path data/openhands_cold_mix.jsonl \
  --custom-output-len 256 --num-warmups 2 --num-prompts 16 --max-concurrency 1 \
  --request-rate inf --metric-percentiles 50,95,99 \
  --save-result --result-dir results --result-filename exp3b_cold_mtp4_c1.json

# C=8, 16, 32, 64 (full 100-prompt cold mix — none skipped)
for C in 8 16 32 64; do
  vllm bench serve \
    --backend openai-chat --base-url http://127.0.0.1:8000 --endpoint /v1/chat/completions \
    --model Qwen/Qwen3.5-122B-A10B-FP8 --dataset-name custom --dataset-path data/openhands_cold_mix.jsonl \
    --custom-output-len 256 --num-warmups 2 --num-prompts 100 --max-concurrency "$C" \
    --request-rate inf --metric-percentiles 50,95,99 \
    --save-result --result-dir results --result-filename "exp3b_cold_mtp4_c${C}.json"
done
