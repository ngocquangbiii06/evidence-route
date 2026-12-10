# Chạy EvidenceRoute với Ollama trên Windows

Cấu hình v3.1 nhắm đến laptop có tối đa 4 GB VRAM. Máy đối chiếu là Dell
Precision 5470 với RTX A1000 4 GB, Ollama 0.40.21 cài ở
`D:\Ollama\app` và model ở `D:\Ollama\models`. Số liệu dưới đây lấy từ
[mục 10 của plan v3.1](plans/2026-12-09-v3.1-plan.md).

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

## Smoke-test và chạy qua đêm

Dùng `--llm-timeout-seconds 300` cho mỗi lượt. Mặc định là 30 giây mỗi
request, trong khi decomposer trên máy thử mất 34–139 giây mỗi câu. Chạy
tuần tự với concurrency 1, mỗi lần chỉ mở một tiến trình eval.

Trước khi chạy qua đêm, tự soạn đúng ba ca JSONL hợp lệ cho runner tại
`tmp/local_smoke.jsonl`. Chỉ dùng câu hỏi mới và dữ liệu demo tổng hợp khi
thử tay. Chọn ít nhất một ca cần nhiều lượt gọi tool để xác nhận `S_v3`
nhận kết quả tool và tiếp tục xử lý trong `num_ctx 2048`. Kiểm tra cả
`M_v3` và `S_v3` hoàn tất, các tool call hợp lệ và model vẫn nằm trên GPU.

~~~powershell
$smoke = "tmp/local_smoke_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
uv run --python 3.12 python -m eval.runner --dataset tmp/local_smoke.jsonl `
    --variants "M_v3,S_v3" --mode live --local-only --llm-timeout-seconds 300 `
    --replay-dir $smoke --record-replay
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
~~~

Sau khi smoke-test đạt yêu cầu, dùng lệnh sau trong thread chạy eval qua
đêm của B-2. Mỗi lượt có một thư mục riêng dạng `tmp/v3_live/v3.1_<lượt>/`.

~~~powershell
$run = "tmp/v3_live/v3.1_local_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
uv run --python 3.12 python -m eval.runner --dataset eval/datasets/dev_v3_check.jsonl `
    --variants "M_v3,S_v3" --mode live --local-only --llm-timeout-seconds 300 `
    --replay-dir $run --record-replay --output-json "$run/report.json" --output-md "$run/report.md"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
~~~

Đầu ra từng ca của `dev_v3_check` chỉ lưu trong thư mục của lượt đó. Chỉ
thread chạy eval đọc kết quả từng ca để tính điểm tổng và bootstrap CI cặp.
Builder chỉ đọc số liệu tổng hợp. Giữ `case_id`, query, response và evidence
từng ca trong thư mục cô lập.

## Chi phí API

Model cục bộ không có giá API. Ollama bỏ trống `usage.cost_usd` và
`openai_parsers.py` trả `cost_usd=None`. Ghi **local, $0** trong báo cáo
tổng hợp `docs/reports/v3.1_models.md`. Đặt nhãn ở báo cáo tổng hợp để đầu
ra từ `eval/report/` giữ nguyên từng byte theo G4.
