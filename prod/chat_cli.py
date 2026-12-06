"""Interactive streaming CLI chat for the post-trained Qwen3.5-9B MixRL model.

Reconstructs `Qwen/Qwen3.5-9B` + Stage 1 SFT + Stage 3 Ortho-TIES + Stage 3b MixRL
directly from the private Hugging Face repository. Supports 4-bit NF4 on Colab T4
(15 GB VRAM / 12.7 GB RAM) via PEFT `combination_type="cat"` and full BF16 on
multi-GPU / 24 GB+ GPUs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Iterator, List, Optional, Tuple

DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-9B"
DEFAULT_HF_REPO = "Abhishekghoshalgo/qwen3.5-9b-posttrain"
STAGE_ADAPTER_SUBFOLDERS: Tuple[Tuple[str, str], ...] = (
    ("sft", "sft_lora/checkpoint-157"),
    ("ortho", "merge_sweeps/math_logic_sapo/ortho_ties_w0.5_0.5_d0.6"),
    ("mixrl", "adapters/mixrl_sapo"),
)


@dataclass
class ChatConfig:
    """Mutable generation and session configuration for the CLI loop."""

    base_model: str = DEFAULT_BASE_MODEL
    hf_repo: str = DEFAULT_HF_REPO
    quant: str = "auto"  # "auto" | "4bit" | "bf16" | "fp16"
    max_new_tokens: int = 4096
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 20
    enable_thinking: bool = True
    system_prompt: str = (
        "You are a rigorous mathematical and logical reasoning assistant. "
        "Reason step by step before giving a clear final answer."
    )
    history: List[Dict[str, str]] = field(default_factory=list)


def resolve_quant_and_dtype(quant: str) -> Tuple[str, "torch.dtype"]:
    """Pick safe quantization mode and compute dtype for the current GPU."""
    import torch

    if not torch.cuda.is_available():
        mode = "fp16" if quant == "auto" else quant
        return mode, torch.float32

    major, _ = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    compute_dtype = torch.bfloat16 if major >= 8 else torch.float16

    if quant == "auto":
        # Full BF16 weights (~16.7 GiB) + KV cache need >= 22 GB across visible GPUs.
        total_vram_gb = sum(
            torch.cuda.get_device_properties(i).total_memory / (1024**3)
            for i in range(torch.cuda.device_count())
        )
        return ("bf16" if total_vram_gb >= 22.0 and major >= 8 else "4bit"), compute_dtype
    if quant == "bf16":
        return "bf16", torch.bfloat16
    if quant == "fp16":
        return "fp16", torch.float16
    return "4bit", compute_dtype


def load_posttrained_model(
    cfg: ChatConfig,
    token: Optional[str] = None,
) -> Tuple[object, object]:
    """Load base model + exact concatenated 3-stage LoRA delta (`sft + ortho + mixrl`)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mode, compute_dtype = resolve_quant_and_dtype(cfg.quant)
    tok = AutoTokenizer.from_pretrained(
        cfg.hf_repo,
        subfolder=STAGE_ADAPTER_SUBFOLDERS[-1][1],
        token=token,
    )

    load_kwargs: Dict[str, object] = {
        "low_cpu_mem_usage": True,
        "device_map": "balanced" if torch.cuda.device_count() > 1 else "auto",
        "token": token,
    }
    if mode == "4bit":
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        load_kwargs["torch_dtype"] = compute_dtype

    print(f"[load] Base `{cfg.base_model}` (mode={mode}, compute_dtype={compute_dtype})...")
    base = AutoModelForCausalLM.from_pretrained(cfg.base_model, **load_kwargs)

    first_name, first_sub = STAGE_ADAPTER_SUBFOLDERS[0]
    print(f"[load] Attaching `{first_name}` ({first_sub})...")
    model = PeftModel.from_pretrained(
        base,
        cfg.hf_repo,
        subfolder=first_sub,
        adapter_name=first_name,
        token=token,
    )
    for name, sub in STAGE_ADAPTER_SUBFOLDERS[1:]:
        print(f"[load] Attaching `{name}` ({sub})...")
        model.load_adapter(cfg.hf_repo, subfolder=sub, adapter_name=name, token=token)

    adapter_names = [name for name, _ in STAGE_ADAPTER_SUBFOLDERS]
    # Exact algebraic sum: [B1, B2, B3] @ [A1; A2; A3] == sum_i B_i @ A_i without materializing BF16 weights.
    model.add_weighted_adapter(
        adapters=adapter_names,
        weights=[1.0] * len(adapter_names),
        adapter_name="posttrained",
        combination_type="cat",
    )
    model.set_adapter("posttrained")
    for name in adapter_names:
        model.delete_adapter(name)

    model.eval()
    print("[load] Ready (combined 3-stage post-trained LoRA active).")
    return model, tok


def export_combined_lora(
    hf_repo: str,
    out_dir: str,
    token: Optional[str] = None,
    adapter_dirs: Optional[List[str]] = None,
) -> str:
    """Concatenate all 3 rank-r LoRA stages into one exact rank-3r PEFT directory on CPU (<1 GB RAM)."""
    from pathlib import Path
    import shutil
    import torch
    from safetensors.torch import load_file, save_file

    src_dirs: List[Path] = []
    if adapter_dirs:
        src_dirs = [Path(d) for d in adapter_dirs]
    else:
        from huggingface_hub import snapshot_download

        snap = Path(
            snapshot_download(
                hf_repo,
                allow_patterns=[f"{sub}/*" for _, sub in STAGE_ADAPTER_SUBFOLDERS],
                token=token,
            )
        )
        src_dirs = [snap / sub for _, sub in STAGE_ADAPTER_SUBFOLDERS]

    configs = [json.loads((d / "adapter_config.json").read_text()) for d in src_dirs]
    states = [load_file(str(d / "adapter_model.safetensors")) for d in src_dirs]

    # Exact rank-concatenation when every stage shares the same scaling = alpha / r:
    # sum_i (alpha/r) * (B_i @ A_i) == (sum_alpha / sum_r) * [B_1, B_2, B_3] @ [A_1; A_2; A_3].
    ranks = [int(c["r"]) for c in configs]
    alphas = [float(c["lora_alpha"]) for c in configs]
    scalings = [a / r for a, r in zip(alphas, ranks)]
    if max(abs(s - scalings[0]) for s in scalings) > 1e-6:
        raise ValueError(f"Mismatched LoRA alpha/r scalings across stages: {scalings}")

    sum_r = sum(ranks)
    merged_state: Dict[str, torch.Tensor] = {}
    for key in states[0]:
        tensors = [st[key] for st in states]
        if ".lora_A." in key:
            merged_state[key] = torch.cat(tensors, dim=0)
        elif ".lora_B." in key:
            merged_state[key] = torch.cat(tensors, dim=1)
        else:
            merged_state[key] = tensors[0]

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    save_file(merged_state, str(out_path / "adapter_model.safetensors"))

    out_cfg = dict(configs[-1])
    out_cfg["r"] = sum_r
    out_cfg["lora_alpha"] = int(round(scalings[0] * sum_r))
    (out_path / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2))
    for fname in ("tokenizer_config.json", "tokenizer.json", "chat_template.jinja"):
        src_f = src_dirs[-1] / fname
        if src_f.exists():
            shutil.copy2(src_f, out_path / fname)
    print(f"[export] Saved exact combined LoRA (r={sum_r}, alpha={out_cfg['lora_alpha']}) to {out_path}")
    return str(out_path)


def _apply_chat_template(tokenizer: object, messages: List[Dict[str, str]], enable_thinking: bool) -> str:
    """Apply chat template with `enable_thinking` fallback for older tokenizer releases."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def format_chat_inputs(tokenizer: object, cfg: ChatConfig, user_text: str) -> str:
    """Build chat-template prompt text from conversation history and the new turn."""
    messages = [{"role": "system", "content": cfg.system_prompt}]
    messages.extend(cfg.history)
    messages.append({"role": "user", "content": user_text})
    return _apply_chat_template(tokenizer, messages, cfg.enable_thinking)


def _start_generation_stream(
    model: object,
    tokenizer: object,
    prompt_text: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> Tuple[object, threading.Thread]:
    """Launch non-blocking `model.generate` feeding a `TextIteratorStreamer`."""
    from transformers import TextIteratorStreamer

    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs: Dict[str, object] = {
        **inputs,
        "max_new_tokens": max_new_tokens,
        "streamer": streamer,
        "do_sample": temperature > 0.0,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
        gen_kwargs["top_k"] = top_k

    thread = threading.Thread(target=lambda: _run_generate(model, gen_kwargs), daemon=True)
    thread.start()
    return streamer, thread


def _display_stream_and_record(cfg: ChatConfig, user_text: str, token_iter: Iterator[str]) -> str:
    """Render streamed `<think>` and final answer cleanly and append turn to history."""
    chunks: List[str] = []
    in_think = cfg.enable_thinking
    printed_len = 0
    if in_think:
        sys.stdout.write("\n\033[2m[thinking]\n")
        sys.stdout.flush()

    for piece in token_iter:
        chunks.append(piece)
        full_so_far = "".join(chunks)
        if in_think and "</think>" in full_so_far:
            end_idx = full_so_far.index("</think>")
            if end_idx > printed_len:
                sys.stdout.write(full_so_far[printed_len:end_idx])
            sys.stdout.write("\033[0m\n\n\033[1m[answer]\033[0m\n")
            after = full_so_far[end_idx + len("</think>") :].lstrip("\n")
            if after:
                sys.stdout.write(after)
            printed_len = len(full_so_far)
            in_think = False
        elif in_think:
            # Keep a tiny guard tail so split `</think>` tokens never print halfway before switching styles.
            safe_end = max(printed_len, len(full_so_far) - len("</think>"))
            if safe_end > printed_len:
                sys.stdout.write(full_so_far[printed_len:safe_end])
                printed_len = safe_end
        else:
            sys.stdout.write(piece)
            printed_len = len(full_so_far)
        sys.stdout.flush()

    full_text = "".join(chunks)
    if printed_len < len(full_text):
        sys.stdout.write(full_text[printed_len:])
    if in_think:
        sys.stdout.write("\033[0m")
    sys.stdout.write("\n")
    sys.stdout.flush()

    _, _, final_answer = full_text.partition("</think>")
    cfg.history.append({"role": "user", "content": user_text})
    cfg.history.append({"role": "assistant", "content": (final_answer or full_text).strip()})
    return full_text


def stream_reply(model: object, tokenizer: object, cfg: ChatConfig, user_text: str) -> str:
    """Generate and stream one local assistant turn, recording conversation history."""
    prompt_text = format_chat_inputs(tokenizer, cfg, user_text)
    streamer, thread = _start_generation_stream(
        model,
        tokenizer,
        prompt_text,
        cfg.max_new_tokens,
        cfg.temperature,
        cfg.top_p,
        cfg.top_k,
    )
    try:
        return _display_stream_and_record(cfg, user_text, streamer)
    finally:
        thread.join()


def iter_remote_tokens(
    url: str,
    cfg: ChatConfig,
    user_text: str,
    openai_model: str = "",
) -> Iterator[str]:
    """Stream tokens over SSE from `--serve` (`/chat/stream`) or OpenAI-compatible vLLM/SGLang."""
    messages = [{"role": "system", "content": cfg.system_prompt}]
    messages.extend(cfg.history)
    messages.append({"role": "user", "content": user_text})

    base = url.rstrip("/")
    if openai_model:
        endpoint = f"{base}/v1/chat/completions"
        body: Dict[str, object] = {
            "model": openai_model,
            "messages": messages,
            "stream": True,
            "max_tokens": cfg.max_new_tokens,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "chat_template_kwargs": {"enable_thinking": cfg.enable_thinking},
        }
    else:
        endpoint = f"{base}/chat/stream"
        body = {
            "messages": messages,
            "max_new_tokens": cfg.max_new_tokens,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "top_k": cfg.top_k,
            "enable_thinking": cfg.enable_thinking,
        }

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    saw_think_open = False
    saw_think_close = False
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            if openai_model:
                delta = (chunk.get("choices") or [{}])[0].get("delta", {})
                rc = delta.get("reasoning_content") or ""
                ct = delta.get("content") or ""
                if rc:
                    if not saw_think_open:
                        saw_think_open = True
                    yield rc
                if ct:
                    if saw_think_open and not saw_think_close:
                        saw_think_close = True
                        yield "</think>\n"
                    yield ct
            elif "delta" in chunk:
                yield chunk["delta"]


def stream_remote_reply(
    url: str,
    cfg: ChatConfig,
    user_text: str,
    openai_model: str = "",
) -> str:
    """Display streamed `<think>` and answer from a remote server, updating history."""
    return _display_stream_and_record(
        cfg, user_text, iter_remote_tokens(url, cfg, user_text, openai_model=openai_model)
    )


def start_stream_server(model: object, tokenizer: object, host: str = "127.0.0.1", port: int = 8000) -> None:
    """Serve streaming SSE chat completions over HTTP for Cloudflare Tunnel forwarding."""
    gen_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/chat/stream":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = body["messages"]
            enable_thinking = bool(body.get("enable_thinking", True))
            max_new_tokens = int(body.get("max_new_tokens", 4096))
            temperature = float(body.get("temperature", 0.7))
            top_p = float(body.get("top_p", 0.95))
            top_k = int(body.get("top_k", 20))

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            try:
                with gen_lock:
                    prompt_text = _apply_chat_template(tokenizer, messages, enable_thinking)
                    streamer, t = _start_generation_stream(
                        model, tokenizer, prompt_text, max_new_tokens, temperature, top_p, top_k
                    )
                    try:
                        for piece in streamer:
                            self.wfile.write(f"data: {json.dumps({'delta': piece})}\n\n".encode("utf-8"))
                            self.wfile.flush()
                    finally:
                        t.join()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except Exception as exc:
                self.wfile.write(f"data: {json.dumps({'error': str(exc)})}\n\n".encode("utf-8"))
                self.wfile.flush()

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"[serve] Listening on http://{host}:{port} (/health, POST /chat/stream)")
    server.serve_forever()


def _run_generate(model: object, gen_kwargs: Dict[str, object]) -> None:
    import torch

    with torch.inference_mode():
        model.generate(**gen_kwargs)


def handle_slash_command(line: str, cfg: ChatConfig) -> bool:
    """Handle interactive CLI commands; return True to keep REPL running, False to quit."""
    parts = line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in {"/quit", "/exit", "/q"}:
        return False
    if cmd == "/help":
        print(
            "Commands: /clear | /think (toggle) | /max <tokens> | /temp <float> | /quit"
        )
    elif cmd == "/clear":
        cfg.history.clear()
        print("[chat] History cleared.")
    elif cmd == "/think":
        cfg.enable_thinking = not cfg.enable_thinking
        print(f"[chat] enable_thinking={cfg.enable_thinking}")
    elif cmd == "/max" and arg.isdigit():
        cfg.max_new_tokens = max(64, int(arg))
        print(f"[chat] max_new_tokens={cfg.max_new_tokens}")
    elif cmd == "/temp":
        try:
            cfg.temperature = max(0.0, float(arg))
            print(f"[chat] temperature={cfg.temperature}")
        except ValueError:
            print("[chat] Usage: /temp 0.7  (0.0 = greedy)")
    else:
        print(f"[chat] Unknown command: {line} (try /help)")
    return True


def run_repl(
    cfg: ChatConfig,
    model: Optional[object] = None,
    tokenizer: Optional[object] = None,
    remote_url: str = "",
    openai_model: str = "",
) -> None:
    """Run an interactive terminal chat session (local GPU or remote Cloudflare Tunnel)."""
    mode_label = f"Remote: {remote_url}" if remote_url else "Local GPU"
    print(f"\n=== Qwen3.5-9B Post-Trained MixRL CLI Chat [{mode_label}] (/help for commands) ===")
    while True:
        try:
            user_text = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[chat] Exiting.")
            break
        if not user_text:
            continue
        if user_text.startswith("/"):
            if not handle_slash_command(user_text, cfg):
                break
            continue
        if remote_url:
            stream_remote_reply(remote_url, cfg, user_text, openai_model=openai_model)
        else:
            stream_reply(model, tokenizer, cfg, user_text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive CLI chat for Qwen3.5-9B MixRL")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO)
    parser.add_argument("--quant", choices=["auto", "4bit", "bf16", "fp16"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--prompt", default="", help="Optional single-turn test prompt then exit")
    parser.add_argument("--export-lora", default="", help="Export exact combined 3-stage LoRA to dir and exit")
    parser.add_argument("--serve", action="store_true", help="Run HTTP SSE server for Cloudflare Tunnel")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--url", default="", help="Connect CLI chat to remote --serve or vLLM/SGLang URL")
    parser.add_argument("--openai-model", default="", help="Use /v1/chat/completions with this served model name")
    args = parser.parse_args()

    cfg = ChatConfig(
        base_model=args.base_model,
        hf_repo=args.hf_repo,
        quant=args.quant,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        enable_thinking=not args.no_think,
    )

    token = os.environ.get("HF_TOKEN") or None
    if args.export_lora:
        export_combined_lora(cfg.hf_repo, args.export_lora, token=token)
        return

    if args.url:
        if args.prompt:
            stream_remote_reply(args.url, cfg, args.prompt, openai_model=args.openai_model)
        else:
            run_repl(cfg, remote_url=args.url, openai_model=args.openai_model)
        return

    model, tok = load_posttrained_model(cfg, token=token)

    if args.serve:
        start_stream_server(model, tok, host=args.host, port=args.port)
    elif args.prompt:
        stream_reply(model, tok, cfg, args.prompt)
    else:
        run_repl(cfg, model=model, tokenizer=tok)


if __name__ == "__main__":
    main()
