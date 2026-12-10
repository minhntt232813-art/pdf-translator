# Dịch PDF bằng AI

Dịch file PDF sang **bất kỳ ngôn ngữ nào** bằng model AI bạn chọn (Claude, GPT, Gemini, DeepSeek, hoặc model chạy trên máy qua Ollama), **giữ nguyên bố cục**: hình ảnh, bảng, màu nền, cỡ chữ, chữ đậm/nghiêng vẫn nằm đúng chỗ.

Mình làm công cụ này cùng Claude Code (10/2026) để đọc bài báo khoa học tiếng Anh. Chạy được bằng giao diện web hoặc dòng lệnh.

## Cài đặt

Cần Python 3.10 trở lên.

**Cách nhanh (Windows):** bấm đúp `start.bat`. Lần đầu nó tự cài thư viện vào `%USERPROFILE%\.dichpdf` (nằm ngoài thư mục này để Dropbox/OneDrive không phải đồng bộ vài trăm MB), sau đó mở giao diện web. Cửa sổ đen thu nhỏ dưới thanh taskbar là phần chạy công cụ: đóng nó để tắt. Bấm lại khi công cụ đang chạy thì chỉ mở lại trang.

**Cách thủ công:**

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Sau đó copy `.env.example` thành `.env` và điền API key của nhà cung cấp bạn dùng (hoặc nhập key ngay trong giao diện).

## Dùng giao diện web

```bash
python app.py
```

Trình duyệt mở tại http://127.0.0.1:7860: chọn file, ngôn ngữ đích, nhà cung cấp AI, rồi bấm **Dịch**.

## Dùng dòng lệnh

```bash
# Dịch sang tiếng Việt bằng Claude (mặc định)
python pdf_translator.py tai_lieu.pdf -t "Tiếng Việt"

# Dịch thử 3 trang đầu sang tiếng Anh bằng Gemini
python pdf_translator.py tai_lieu.pdf -t English -p gemini --pages 1-3

# Bản song ngữ (gốc bên trái, dịch bên phải), có hướng dẫn thuật ngữ
python pdf_translator.py paper.pdf -t "Tiếng Việt" --bilingual --note "Giữ nguyên các thuật ngữ machine learning bằng tiếng Anh"

# Model chạy trên máy, miễn phí (cần cài Ollama và chạy: ollama pull qwen2.5:7b)
python pdf_translator.py tai_lieu.pdf -t 日本語 -p ollama
```

Các tuỳ chọn chính:

| Tuỳ chọn | Ý nghĩa |
|---|---|
| `-t` | Ngôn ngữ đích, viết thế nào cũng được: `"Tiếng Việt"`, `English`, `中文`, `한국어`... |
| `-s` | Ngôn ngữ gốc (mặc định tự nhận diện) |
| `-p` | Nhà cung cấp: `claude`, `openai`, `gemini`, `deepseek`, `ollama`, `custom` |
| `-m` | Đổi model, ví dụ `-m claude-sonnet-5-5`, `-m gpt-5`, `-m gemini-3.1-pro-preview` |
| `--pages` | Chỉ dịch một số trang: `1-3,7` |
| `--bilingual` | Xuất bản song ngữ đặt cạnh nhau |
| `--note` | Dặn thêm AI về thuật ngữ, văn phong |
| `--base-url` | Địa chỉ server cho `custom` (LM Studio, vLLM, Groq, OpenRouter...) |
| `--workers` | Số yêu cầu chạy song song (mặc định 4, giảm nếu bị giới hạn tốc độ) |

## Nhà cung cấp AI

| Provider | Model mặc định | Biến môi trường | Lấy key ở đâu |
|---|---|---|---|
| `claude` | `claude-opus-5-5` | `ANTHROPIC_API_KEY` | console.anthropic.com |
| `openai` | `gpt-5-mini` | `OPENAI_API_KEY` | platform.openai.com |
| `gemini` | `gemini-3.5-flash` | `GEMINI_API_KEY` | aistudio.google.com |
| `deepseek` | `deepseek-chat` | `DEEPSEEK_API_KEY` | platform.deepseek.com |
| `ollama` | `qwen2.5:7b` | không cần | ollama.com (chạy trên máy) |
| `custom` | tự nhập | `OPENAI_API_KEY` hoặc `--api-key` | server OpenAI-compatible bất kỳ |

Với Claude, nếu bộ lọc an toàn từ chối nhầm một đoạn, API tự chuyển sang model dự phòng do Anthropic chọn (server-side fallback), nên cả file không bị dừng giữa chừng.

**Chi phí:** dịch càng nhiều trang càng tốn. Hãy thử vài trang bằng `--pages 1-2` trước. Muốn rẻ hơn thì đổi sang `-m claude-sonnet-5-5` hoặc `-m claude-haiku-5-5`, hoặc dùng Ollama (miễn phí, chất lượng tuỳ model).

## Key Gemini miễn phí

Key miễn phí chỉ cho khoảng **20 yêu cầu mỗi ngày cho mỗi model** (Google có thể thay đổi con số này). Công cụ gửi nhiều chữ trong mỗi yêu cầu, nên một bài báo khoảng 60 trang cần chừng 10 yêu cầu. Nút "Kiểm tra key" cũng tốn 1 yêu cầu.

Khi hết lượt giữa chừng, công cụ dừng ngay, vẫn xuất PDF với phần đã dịch, và **lưu phần đã dịch lại**. Hôm sau bấm Dịch đúng file đó, nó chỉ dịch tiếp phần còn thiếu. Muốn dịch tiếp ngay: đổi sang model khác (mỗi model có hạn mức riêng) hoặc bật thanh toán cho key trong Google AI Studio.

Bản dịch được lưu trong thư mục `Bản dịch` cạnh công cụ (nút "Mở thư mục bản dịch").

## Giới hạn

- **PDF scan (chỉ là ảnh)** không có lớp chữ nên không dịch được. Cần OCR trước (ví dụ `ocrmypdf`).
- Chữ xoay dọc/nghiêng được giữ nguyên, không dịch.
- Font được thay bằng font tương đương (có dấu tiếng Việt, chữ Trung/Nhật/Hàn, Ả Rập, Thái...). Bản dịch dài hơn bản gốc thì chữ được thu nhỏ một chút cho vừa khung.
- Công thức toán và bố cục rất phức tạp có thể bị lệch.
