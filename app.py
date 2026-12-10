"""Web interface for the PDF translator. Run: python app.py  (opens http://127.0.0.1:7860)"""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import tempfile
import threading
import webbrowser
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # don't send usage statistics to Gradio
import gradio as gr  # noqa: E402

from pdf_translator import RESPONSE_SCHEMA, friendly_error, load_dotenv, translate_pdf
from providers import PRESETS, make_provider

load_dotenv(Path(__file__).with_name(".env"))
PORT = 7860

DATA_DIR = Path.home() / ".dichpdf"
DATA_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = DATA_DIR / "app.log"
SETTINGS_FILE = DATA_DIR / "settings.json"
OUTPUT_DIR = Path(__file__).resolve().parent / "Bản dịch"  # every translation is also saved here
logging.basicConfig(filename=LOG_FILE, encoding="utf-8", level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("dichpdf")

LANGUAGES = [
    "Tiếng Việt", "English", "中文 (简体)", "中文 (繁體)", "日本語", "한국어", "Français", "Deutsch",
    "Español", "Português", "Italiano", "Русский", "ไทย", "Bahasa Indonesia", "Bahasa Melayu",
    "हिन्दी", "العربية", "Türkçe", "Nederlands", "Polski", "Українська", "Tagalog", "ភាសាខ្មែរ", "ລາວ",
]

PROVIDER_HELP = {
    "claude": "Anthropic Claude. Key: ANTHROPIC_API_KEY",
    "openai": "OpenAI GPT. Key: OPENAI_API_KEY",
    "gemini": "Google Gemini. Key lấy ở aistudio.google.com (bắt đầu bằng AIza...)",
    "deepseek": "DeepSeek. Key: DEEPSEEK_API_KEY",
    "ollama": "Model chạy trên máy (miễn phí, cần cài Ollama). Không cần key.",
    "custom": "Server OpenAI-compatible bất kỳ (LM Studio, vLLM, Groq, ...). Cần Base URL.",
}


# --------------------------------------------------------------------------- remembered settings


def load_settings() -> dict:
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(provider: str, model: str, api_key: str, remember: bool, base_url: str = "") -> None:
    settings = load_settings()
    keys = settings.get("keys", {})
    if remember and api_key:
        keys[provider] = api_key
    elif not remember:
        keys.pop(provider, None)
    settings.update(provider=provider, model=model, keys=keys)
    if model:
        settings.setdefault("models", {})[provider] = model
    if base_url:
        settings["base_url"] = base_url
    try:
        SETTINGS_FILE.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        log.exception("Could not save settings")  # not worth failing a translation over


def describe_key(api_key: str) -> str:
    """For the log: enough to spot a wrong or empty key without writing the key itself."""
    return f"{len(api_key)} ký tự, bắt đầu '{api_key[:4]}'" if api_key else "trống"


def initial_values():
    settings = load_settings()
    provider = settings.get("provider") if settings.get("provider") in PRESETS else "claude"
    return (
        provider,
        settings.get("model") or PRESETS[provider].model,
        settings.get("keys", {}).get(provider, ""),
        gr.update(visible=provider == "custom", value=settings.get("base_url", "")),
        gr.update(visible=provider == "claude"),
        PROVIDER_HELP[provider],
        provider,
    )


def on_provider_change(provider: str, shown: str | None):
    if provider == shown:
        # The dropdown was opened and closed on the same provider: keep what the user typed.
        return (gr.update(),) * 5 + (shown,)
    settings = load_settings()
    return (
        settings.get("models", {}).get(provider) or PRESETS[provider].model,
        settings.get("keys", {}).get(provider, ""),
        gr.update(visible=provider == "custom"),
        gr.update(visible=provider == "claude"),
        PROVIDER_HELP[provider],
        provider,
    )


def _text(value) -> str:
    # Gradio sends None (not "") for hidden or untouched textboxes, e.g. Base URL when it isn't shown.
    return (value or "").strip()


def _engine(provider, model, api_key, base_url, effort):
    return make_provider(provider, _text(model) or None, _text(api_key) or None,
                         _text(base_url) or None, None if effort in (None, "mặc định") else effort)


# --------------------------------------------------------------------------- actions


def check_key(provider, model, api_key, base_url, effort, remember):
    """Send one tiny request so the user knows right away whether the key and model work."""
    model, api_key = _text(model), _text(api_key)
    log.info("Check key: provider=%s model=%s key=%s", provider, model, describe_key(api_key))
    save_settings(provider, model, "", remember, _text(base_url))  # remember the choice now, the key once it works
    try:
        engine = _engine(provider, model, api_key, base_url, effort)
        engine.complete(
            'Translate each segment into Vietnamese. Reply with JSON only: {"translations": [{"id": 0, "text": "..."}]}',
            '[{"id": 0, "text": "Hello"}]',
            RESPONSE_SCHEMA,
        )
    except Exception as exc:
        log.exception("Key check failed")
        return f"Lỗi: {friendly_error(exc)}"
    save_settings(provider, model, api_key, remember, _text(base_url))
    log.info("Key check OK")
    return f"Key dùng được với model {engine.model}. Giờ có thể bấm Dịch."


def run(pdf_file, target, source, provider, model, api_key, base_url, effort, pages, bilingual, note, workers,
        remember, progress=gr.Progress()):
    # Never let an exception reach Gradio: it would only show a bare "Error" with no reason.
    # One translation at a time (even from several tabs): two jobs would burn a free key's quota twice as fast.
    if not _busy.acquire(blocking=False):
        return None, "Đang có một bản dịch chạy. Đợi nó xong rồi hãy bấm Dịch lại."
    try:
        return _run(pdf_file, target, source, provider, model, api_key, base_url, effort, pages, bilingual, note,
                    workers, remember, progress)
    except Exception as exc:
        log.exception("Unexpected error")
        return None, f"Lỗi: {friendly_error(exc)}"
    finally:
        _busy.release()


_busy = threading.Lock()


def _run(pdf_file, target, source, provider, model, api_key, base_url, effort, pages, bilingual, note, workers,
         remember, progress):
    # Errors go to the status box (Gradio's pop-up disappears after a few seconds) and to the log file.
    model, api_key, target, source, pages, note = map(_text, (model, api_key, target, source, pages, note))
    log.info("Click Dịch: file=%s target=%s provider=%s model=%s key=%s pages=%r",
             Path(pdf_file).name if pdf_file else None, target, provider, model, describe_key(api_key), pages)
    save_settings(provider, model, "", remember, _text(base_url))

    def fail(message: str):
        log.info("Stopped: %s", message)
        return None, f"Lỗi: {message}"

    if not pdf_file:
        return fail("hãy chọn file PDF (đợi tải lên xong rồi mới bấm Dịch).")
    if not (target or "").strip():
        return fail("hãy chọn ngôn ngữ đích.")
    try:
        engine = _engine(provider, model, api_key, base_url, effort)
    except ValueError as exc:
        return fail(str(exc))

    src = Path(pdf_file)
    safe_target = "".join(ch for ch in target if ch.isalnum()) or "translated"
    output = Path(tempfile.mkdtemp()) / f"{src.stem}_{safe_target}.pdf"

    def report(done: int, total: int, label: str) -> None:
        progress(done / max(total, 1), desc=f"{label} ({done}/{total})")

    try:
        warnings = translate_pdf(
            src, output, engine, target=target, source=source or "auto", pages=pages, note=note,
            bilingual=bilingual, batch_chars=PRESETS[provider].batch_chars, workers=int(workers), progress=report,
        )
    except Exception as exc:
        log.exception("Translation failed")
        return None, f"Lỗi: {friendly_error(exc)}"
    save_settings(provider, model, api_key, remember, _text(base_url))
    saved = _keep_copy(output)
    log.info("Done: %s", saved)
    status = (f"Đã dịch xong. File đã lưu tại:\n{saved}\n"
              "(Bấm \"Mở thư mục bản dịch\", hoặc bấm tên file ở trên để tải về.)")
    if warnings:
        status += "\n" + "\n".join(f"• {w}" for w in warnings)
    return str(output), status


def _keep_copy(output: Path) -> Path:
    """Save the translation in the 'Bản dịch' folder next to this tool, without overwriting older ones."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    target = OUTPUT_DIR / output.name
    n = 2
    while target.exists():
        target = OUTPUT_DIR / f"{output.stem} ({n}){output.suffix}"
        n += 1
    shutil.copy2(output, target)
    return target


def open_output_folder():
    OUTPUT_DIR.mkdir(exist_ok=True)
    os.startfile(OUTPUT_DIR)  # Windows Explorer


# --------------------------------------------------------------------------- layout

with gr.Blocks(title="Dịch PDF bằng AI") as demo:
    gr.Markdown("# Dịch PDF bằng AI\nDịch PDF sang bất kỳ ngôn ngữ nào, giữ nguyên bố cục, hình ảnh và bảng biểu.")
    with gr.Row():
        with gr.Column():
            pdf_file = gr.File(label="File PDF", file_types=[".pdf"], type="filepath")
            with gr.Row():
                target = gr.Dropdown(LANGUAGES, value="Tiếng Việt", label="Dịch sang", allow_custom_value=True)
                source = gr.Textbox(value="auto", label="Ngôn ngữ gốc (auto = tự nhận diện)")
            with gr.Row():
                provider = gr.Dropdown(list(PRESETS), value="claude", label="Nhà cung cấp AI")
                model = gr.Textbox(value=PRESETS["claude"].model, label="Model")
            provider_help = gr.Markdown(PROVIDER_HELP["claude"])
            api_key = gr.Textbox(label="API key (để trống nếu đã đặt trong .env / biến môi trường)", type="password")
            with gr.Row():
                remember = gr.Checkbox(value=True, label="Ghi nhớ nhà cung cấp, model và key trên máy này")
                check_button = gr.Button("Kiểm tra key", size="sm")
            base_url = gr.Textbox(label="Base URL", placeholder="http://localhost:1234/v1", visible=False)
            effort = gr.Dropdown(["mặc định", "low", "medium", "high", "xhigh", "max"], value="mặc định",
                                 label="Mức suy nghĩ (Claude)")
            with gr.Accordion("Tuỳ chọn thêm", open=False):
                pages = gr.Textbox(label="Chỉ dịch các trang (ví dụ 1-3,5). Để trống = tất cả")
                bilingual = gr.Checkbox(label="Xuất song ngữ (bản gốc trái, bản dịch phải)")
                note = gr.Textbox(label="Hướng dẫn thêm cho AI", lines=2,
                                  placeholder='Ví dụ: "Giữ nguyên thuật ngữ machine learning", "Văn phong trang trọng"')
                workers = gr.Slider(1, 8, value=4, step=1, label="Số yêu cầu gửi song song",
                                    info="Giảm xuống 1-2 nếu dùng key miễn phí (dễ bị giới hạn tốc độ)")
            button = gr.Button("Dịch", variant="primary")
        with gr.Column():
            result = gr.File(label="Bản dịch")
            status = gr.Textbox(label="Trạng thái", lines=6, interactive=False)
            open_folder_button = gr.Button("Mở thư mục bản dịch")

    shown_provider = gr.State()  # provider the other fields were last filled for
    demo.load(initial_values, None, [provider, model, api_key, base_url, effort, provider_help, shown_provider])
    # .input (not .change): only when the user picks a provider, not when the saved one is restored.
    provider.input(on_provider_change, [provider, shown_provider],
                   [model, api_key, base_url, effort, provider_help, shown_provider])
    check_button.click(check_key, [provider, model, api_key, base_url, effort, remember], status)
    button.click(run, [pdf_file, target, source, provider, model, api_key, base_url, effort, pages, bilingual, note,
                       workers, remember], [result, status])
    open_folder_button.click(open_output_folder, None, None)


def _already_running(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


if __name__ == "__main__":
    # Clicking the shortcut again while the tool is open just brings the page back.
    if _already_running(PORT):
        webbrowser.open(f"http://127.0.0.1:{PORT}")
    else:
        demo.launch(server_port=PORT, inbrowser=True)
