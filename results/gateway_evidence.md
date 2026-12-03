# 网关验证记录（实测）

- 端点：http://127.0.0.1:8000 （UPSTREAM_KIND=ollama, UPSTREAM_MODEL=qwen25-15b-q4km）
- 准入配置：MAX_CONCURRENCY=2, MAX_QUEUE=3, QUEUE_TIMEOUT_S=3

## 1. 健康检查
GET /readyz -> {"status":"ready","upstream":"http://127.0.0.1:11530","kind":"ollama"}

## 2. 非流式
POST /v1/chat/completions (stream=false) -> 200，usage={"prompt_tokens":35,"completion_tokens":14,"total_tokens":49}

## 3. 流式
POST /v1/chat/completions (stream=true) -> SSE，逐 chunk 返回：
data: {"choices":[{"delta":{"content":"在"},"finish_reason":null}]}

## 4. 突发压测（背压）
24 并发瞬时请求 -> {429: 19, 200: 5}，耗时 3.65 s
指标：
llm_requests_total{status="rejected",stream="False"} 19
llm_rejected_total{reason="queue_full"} 19

结论：过载被转化为快速失败（429），已接纳请求的排队时间被限制在 QUEUE_TIMEOUT_S 内，
不会出现"所有请求一起变慢"的雪崩。完整指标快照见 results/gateway_metrics.txt。