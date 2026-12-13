# Chạy EvidenceRoute với Ollama trên Windows

Cấu hình v3.1 nhắm đến laptop có tối đa 4 GB VRAM. Máy đối chiếu là Dell
Precision 5470 với RTX A1000 4 GB (`35–40 W`, `1.072–1.485 MHz`, `~58 token/s`,
`2,3 GB` VRAM chiếm dụng, `100% GPU`), Ollama 0.40.21 cài ở
`D:\Ollama\app` và model ở `D:\Ollama\models`. Số liệu phần cứng và kết quả đo
được ghi nhận tại [mục 10 của plan v3.1](plans/2026-12-09-v3.1-plan.md) và
[báo cáo v3.1_models.md](reports/v3.1_models.md).

## Kiểm tra nguồn và GPU

Chạy lệnh dưới đây trong lúc model đang sinh token. Xem công suất thực tế,
giới hạn công suất, xung GPU hiện tại và VRAM đã dùng.

~~~powershell
nvidia-smi -q -d POWER,CLOCK,MEMORY,PERFORMANCE
~~~

Máy thử từng bị giới hạn ở 15 W và 210 MHz ngay cả ở 58 °C, chỉ sinh khoảng
4 token/s. Nếu gặp hiện tượng tương tự, cắm sạc đủ công suất (máy thử dùng
sạc gốc 130 W), chọn **Best performance** trong Windows, **Ultra Performance**
trong Dell Thermal Management và **Prefer maximum performance** trong NVIDIA
Control Panel cho Ollama. Đo lại dưới tải. [Tham chiếu NVIDIA SMI](https://docs.nvidia.com/deploy/nvidia-smi/index.html).

## Cài Ollama và tạo model ngữ cảnh 2.048 token

Tải trình cài Windows và chạy từ thư mục tải về. Đặt `OLLAMA_MODELS` ở phạm
vi người dùng rồi thoát Ollama từ khay hệ thống và mở lại từ Start menu.
Mở PowerShell mới để dùng `ollama` sau khi cài.
[Tải Ollama](https://ollama.com/download/windows) · [Cấu hình Ollama trên Windows](https://docs.ollama.com/windows).

~~~powershell
.\OllamaSetup.exe /DIR="D:\Ollama\app"
[Environment]::SetEnvironmentVariable("OLLAMA_MODELS", "D:\Ollama\models", "User")
~~~

Kéo model và lưu hai dòng sau vào file `Modelfile` trong thư mục làm việc.

~~~powershell
ollama pull llama3.2:3b
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
~~~

~~~text
FROM llama3.2:3b
PARAMETER num_ctx 2048
~~~

Tạo tag rồi chạy một câu tự soạn để nạp model. Cột `PROCESSOR` của `ollama ps`
cần hiện `100% GPU` trên cấu hình thử.
[Tham chiếu Modelfile](https://docs.ollama.com/modelfile) · [Cách đọc ollama ps](https://docs.ollama.com/faq#how-can-i-tell-if-my-model-was-loaded-onto-the-gpu).

~~~powershell
ollama create llama3.2-3b-2k -f Modelfile
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
ollama run llama3.2-3b-2k "Reply with OK."
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
ollama ps
~~~

Ngữ cảnh 2.048 token giảm bộ nhớ dành cho KV cache, giúp model 3B nằm hoàn
toàn trong 4 GB VRAM trên máy thử. Với `qwen3:4b` và `num_ctx 4096`, Ollama
đẩy 34% sang CPU. Chế độ suy nghĩ qua endpoint tương thích OpenAI còn kéo
dài lượt router đến khoảng 5 phút trước khi trả HTTP 500.

## Cấu hình runner bằng PowerShell 5.1

Đặt các biến sau trong phiên chạy eval, từ thư mục gốc của repo.

~~~powershell
$env:LLM_PROVIDER = "openai"
$env:LLM_BASE_URL = "http://127.0.0.1:11434/v1"
$env:LLM_MODEL = "llama3.2-3b-2k"
$env:LLM_API_KEY = "ollama"
$env:NO_PROXY = "127.0.0.1,localhost"
~~~

`ollama` là giá trị giả khác rỗng để `build_default_llm_client` khởi tạo
client `live`. `NO_PROXY` bảo `httpx` bỏ qua proxy môi trường khi gọi loopback.
Luôn truyền `--local-only` cho eval cục bộ. Trước request đầu tiên, runner
yêu cầu provider đã phân giải là `openai` và `LLM_BASE_URL` là URL HTTP(S)
có hostname thuộc `{127.0.0.1, localhost, ::1}`. Cờ này chặn cả URL rỗng,
trường hợp mà mặc định trong `factory.py` sẽ trỏ tới `https://api.openai.com/v1`.

## Chạy kiểm thử cục bộ trên dữ liệu công khai

Dùng `--llm-timeout-seconds 300` cho mỗi lượt chạy `eval.runner`. Mặc định là
30 giây mỗi request, trong khi bước decomposer trên máy thử có thể mất
34–139 giây khi biên dịch grammar GBNF lần đầu. Chạy tuần tự với concurrency 1,
mỗi lần chỉ mở một tiến trình eval.

### 1. Chạy đánh giá tái lập trên tập công khai `eval/datasets/dev.jsonl` (`$0`)

Tập `eval/datasets/dev.jsonl` (`40` ca tổng hợp mở, sẵn trong repo) dùng trực
tiếp để kiểm chứng `M_v3` và `S_v3` cục bộ với chốt cô lập mạng `--local-only`
mà không cần tự soạn file JSONL thủ công:

~~~powershell
$run = "tmp/local_dev_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
uv run --python 3.12 python -m eval.runner `
    --dataset eval/datasets/dev.jsonl `
    --variants "M_v3,S_v3" `
    --mode live `
    --local-only `
    --llm-timeout-seconds 300 `
    --replay-dir $run `
    --record-replay `
    --output-json "$run/report.json" `
    --output-md "$run/report.md"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
~~~

### 2. Kiểm tra nhanh một truy vấn qua FastAPI `/v1/query`

Sau khi đã làm ấm model (`ollama run llama3.2-3b-2k "Reply with OK."`) ở mức
`35–40 W` (`ollama ps` hiện `100% GPU`), có thể bật API ở chế độ `live` trỏ về
Ollama loopback (lưu ý `api/app.py` dùng timeout HTTP mặc định `30 s`) và gửi
một truy vấn mẫu dùng chứng từ tổng hợp `r0001`:

~~~powershell
# Terminal 1 (đã đặt các biến LLM_* ở trên)
$env:EVIDENCE_ROUTE_MODE = "live"
uv run --python 3.12 uvicorn evidence_route.api.app:app --host 127.0.0.1 --port 8080
~~~

~~~powershell
# Terminal 2 — gọi /v1/query với hóa đơn tổng hợp r0001
$payload = @{
    query = "Hóa đơn r0001 này có vượt hạn mức ví điện tử hàng tháng không?"
    attached_receipt_ids = @("r0001")
    variant = "M"
} | ConvertTo-Json -Depth 3

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8080/v1/query" `
    -ContentType "application/json; charset=utf-8" `
    -Body ([System.Text.Encoding]::UTF8.GetBytes($payload)) | ConvertTo-Json -Depth 5
~~~

## Kết quả đối chứng đã xác minh (`v3.1`, RTX A1000 4 GB)

Trên `dev_v3_check` (`129` ca, `80` cụm, thăm dò không niêm phong; chi tiết tại
[`docs/reports/v3.1_models.md`](reports/v3.1_models.md)):

| Cấu hình (`llama3.2-3b-2k`, `35–40 W`, `2,3 GB` VRAM, `local, $0`) | Task Success (`n=129`) | Đa nguồn (`n=75`) | Grounded Claims | Handoff Error | E2E `p50 / p95` |
|---|---:|---:|---:|---:|---:|
| **`M_v3`** (đa agent + sanitizer tất định) | **`17.83%`** (`23/129`, `+10.85 pp` vs `S_v3`) | **`9.33%`** (`7/75`) | **`100.00%`** (`207/207`) | **`3.21%`** (`13/405`) | `7.56 s / 14.55 s` |
| **`S_v3`** (một agent gọi trực tiếp 6 tool) | `6.98%` (`9/129`, `71.43%` FRR) | `0.00%` (`0/75`) | `100.00%` (`16/16`) | `80.65%` (`100/124`) | `1.89 s / 4.84 s` |

Ràng buộc `json_schema` đạt `0.00%` lỗi cú pháp JSON (`0/129` router, `0/129`
decomposer), nhưng `89.92%` (`116/129`) bản nháp decomposer 3B đề xuất sai cặp
`(agent, tool)` hoặc rỗng và được `_sanitize_llm_plan` sửa tất định.

## Chi phí API

Model cục bộ không có giá API. Ollama bỏ trống `usage.cost_usd` và
`openai_parsers.py` trả `cost_usd=None`. Ghi **local, $0** trong báo cáo
tổng hợp [`docs/reports/v3.1_models.md`](reports/v3.1_models.md). Đặt nhãn ở báo
cáo tổng hợp để đầu ra từ `eval/report/` giữ nguyên từng byte theo G4.
