"""
FoldMind OpenAI-Compatible API Server for Pi & Coding Agent Harnesses.

Zero external web-framework dependencies (stdlib ThreadingHTTPServer + PyTorch).
Supports:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions
      * Non-streaming JSON & Streaming SSE (stream: true)
      * Full OpenAI Function / Tool Calling (`tools`, `tool_calls`, `role: "tool"`)
      * Native Instructional Decoding (<|inst_begin|>...<|inst_end|>) expansion in text responses
      * Automatic tool-name mapping for Pi's standard tools (bash, read, write, edit)

Usage:
  .venv/bin/python server/foldmind_openai_server.py \
      --checkpoint out/foldmind_agent_256.pth \
      --config out/foldmind_agent_256_config.json \
      --host 0.0.0.0 --port 8000
"""
import argparse
import json
import os
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model.model_foldmind import FoldMindConfig, FoldMindForCausalLM
from model.omni_modal import load_wav_tensor, load_video_frames_tensor
from model.instruction_decoding import BufferRegistry, ExecutionBudget
from model.infinite_context import InfiniteContextSession
from trainer.train_agent_sft import format_chat_prompt, TOOL_CALL_RE


MODEL_LOCK = threading.Lock()
RUNTIME_CTX: Dict[str, Any] = {}


def extract_tool_calls(text: str, allowed_tool_names: Optional[List[str]] = None) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Parse <tool_call>{"name": "...", "arguments": {...}}</tool_call> blocks into
    standard OpenAI tool_calls list.
    """
    tool_calls = []
    matches = list(TOOL_CALL_RE.finditer(text))
    if not matches:
        return text, []

    for m in matches:
        try:
            obj = json.loads(m.group(1).strip())
            if isinstance(obj, dict) and isinstance(obj.get("name"), str) and isinstance(obj.get("arguments"), dict):
                name = obj["name"]
                if allowed_tool_names and name not in allowed_tool_names:
                    # Try case-insensitive match if Pi uses slightly different casing
                    lower_map = {n.lower(): n for n in allowed_tool_names}
                    name = lower_map.get(name.lower(), name)
                tool_calls.append({
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(obj["arguments"], ensure_ascii=False, separators=(",", ":")),
                    },
                })
        except Exception:
            continue

    clean_text = TOOL_CALL_RE.sub("", text).strip()
    return clean_text, tool_calls


ACP_TAG_RE = re.compile(r"\s*<acp\b[^>]*>.*?</acp>\s*", re.DOTALL | re.IGNORECASE)


def _strip_harness_tags(text: str) -> str:
    """Remove Pi/ACP harness metadata tags (e.g. <acp tokens="2" type="text">m00001</acp>) from message text."""
    if not text:
        return ""
    return ACP_TAG_RE.sub("", text).strip()


def extract_multimodal_inputs(messages: List[Dict[str, Any]], device):
    """
    Normalizes OpenAI multimodal content arrays (text / image_url / input_audio / video_url)
    into text-only messages + optional raw sensory tensors (pixel_values, audio_values, video_values).
    """
    norm_msgs = []
    pixel_values = None
    audio_values = None
    video_values = None

    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            text_parts = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    text_parts.append(part.get("text", ""))
                elif ptype == "input_audio":
                    ia = part.get("input_audio", {})
                    if ia.get("data"):
                        import base64
                        raw_wav = base64.b64decode(ia["data"])
                        audio_values = load_wav_tensor(raw_wav).to(device)
                        text_parts.append("[AUDIO]")
                elif ptype == "video_url":
                    vurl = part.get("video_url", {}).get("url", "")
                    if vurl and os.path.exists(vurl):
                        vt = load_video_frames_tensor(vurl)
                        if vt is not None:
                            video_values = vt.to(device)
                    text_parts.append(f"[VIDEO:{os.path.basename(vurl)}]")
                elif ptype == "image_url":
                    text_parts.append("[IMAGE]")
            nm = dict(m)
            nm["content"] = _strip_harness_tags("\n".join(p for p in text_parts if p))
            norm_msgs.append(nm)
        elif isinstance(content, str):
            nm = dict(m)
            nm["content"] = _strip_harness_tags(content)
            norm_msgs.append(nm)
        else:
            norm_msgs.append(m)

    return norm_msgs, pixel_values, audio_values, video_values


def run_inference(messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]], max_tokens: int, temperature: float, top_p: float):
    model = RUNTIME_CTX["model"]
    tokenizer = RUNTIME_CTX["tokenizer"]
    device = RUNTIME_CTX["device"]

    norm_msgs, pixel_values, audio_values, video_values = extract_multimodal_inputs(messages, device)
    prompt_str, _ = format_chat_prompt(norm_msgs, include_last_assistant=True)
    max_prompt = max(32, model.config.max_position_embeddings - min(max_tokens, 96))

    # Count total non-system/developer conversation tokens to decide direct vs InfiniteContextSession
    conv_msgs = [m for m in norm_msgs if m.get("role") not in ("system", "developer")]
    full_conv_str = "\n".join(
        f"<|{m.get('role', 'user')}|>\n{m.get('content') or ''}" for m in conv_msgs
    )
    full_conv_ids = tokenizer.encode(full_conv_str, add_special_tokens=False)

    inf_meta: Dict[str, Any] = {
        "used": False,
        "total_input_tokens": len(full_conv_ids),
        "archived_chunks": 0,
        "retrieved_chunks": 0,
        "gpu_working_tokens": 0,
        "output_decoupled": True,
    }

    if len(full_conv_ids) > max_prompt:
        # Unbounded input stream -> CPU InfiniteEpisodicMemory -> bounded GPU working window (<= 128 for fast O(W^3)!)
        work_win = min(max_prompt, 128)
        session = InfiniteContextSession(
            model,
            tokenizer,
            device,
            working_window=work_win,
            chunk_tokens=32,
            retrieve_top_k=2,
        )
        # Ingest all prior turns (and long prefix of final turn if needed) into CPU episodic memory
        history_msgs = conv_msgs[:-1]
        last_msg = conv_msgs[-1] if conv_msgs else {"role": "user", "content": ""}
        for hm in history_msgs:
            session.ingest_text(f"<|{hm.get('role', 'user')}|>\n{hm.get('content') or ''}\n")

        last_text = str(last_msg.get("content") or "")
        last_ids = tokenizer.encode(last_text, add_special_tokens=False)
        if len(last_ids) > max_prompt // 2:
            # Very long single user turn: stream prefix into episodic memory, keep tail as query
            split_at = len(last_ids) - (max_prompt // 3)
            prefix_txt = tokenizer.decode(last_ids[:split_at], skip_special_tokens=True)
            tail_txt = tokenizer.decode(last_ids[split_at:], skip_special_tokens=True)
            session.ingest_text(prefix_txt)
            query_prompt = f"<|user|>\n{tail_txt}\n<|assistant|>\n"
        else:
            query_prompt = f"<|user|>\n{last_text}\n<|assistant|>\n"

        p_ids, retrieved = session.build_bounded_working_prompt(query_prompt)
        inf_meta.update({
            "used": True,
            "total_input_tokens": session.total_input_tokens + len(tokenizer.encode(query_prompt, add_special_tokens=False)),
            "archived_chunks": len(session.memory.chunks),
            "retrieved_chunks": len(retrieved),
            "retrieved_chunk_ids": [ch.chunk_id for ch in retrieved],
            "retrieved_preview": [ch.text[:80] for ch in retrieved],
            "gpu_working_tokens": len(p_ids),
            "output_decoupled": True,
        })
    else:
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        if len(p_ids) > max_prompt:
            p_ids = p_ids[-max_prompt:]
        inf_meta["gpu_working_tokens"] = len(p_ids)

    inp = torch.tensor([p_ids], dtype=torch.long, device=device)
    attn_mask = torch.ones_like(inp)

    allowed_names = None
    if tools:
        allowed_names = [t.get("function", {}).get("name") for t in tools if isinstance(t, dict) and t.get("function")]
        allowed_names = [n for n in allowed_names if n]

    stats: Dict[str, Any] = {}
    with MODEL_LOCK:
        chunks = list(
            model.generate_stream(
                inputs=inp,
                tokenizer=tokenizer,
                attention_mask=attn_mask,
                max_new_tokens=min(max_tokens, model.config.max_position_embeddings - len(p_ids)),
                do_sample=(temperature > 0.05),
                repetition_penalty=1.12,
                temperature=max(temperature, 1e-4),
                top_p=top_p,
                eos_token_id=tokenizer.eos_token_id,
                registry=BufferRegistry(),
                budget=ExecutionBudget(),
                stream_mode="text",
                stats=stats,
            )
        )

    full_text = "".join(chunks)
    clean_text, tool_calls = extract_tool_calls(full_text, allowed_tool_names=allowed_names)

    first_ent = stats.get("first_entropy", 0.0)
    mean_conf = stats.get("mean_top1_prob", 1.0)
    malformed_tc = ("<tool_call>" in clean_text) or ("</tool_call>" in clean_text)
    low_conf_tool = bool(tool_calls) and (first_ent > 0.25)

    # Never censor plain text (user allows guessing/fabricating),
    # BUT if the model tries to fire a low-confidence or malformed <tool_call> on chat/QA,
    # suppress the `<` opening token at step 0 and re-generate a clean plain-text reply!
    if malformed_tc or low_conf_tool:
        lt_ids = tokenizer.encode("<", add_special_tokens=False)
        tc_ids = tokenizer.encode("<tool_call>", add_special_tokens=False)
        ban_ids = list({i for i in (lt_ids[:1] + tc_ids[:1])})

        def _ban_tool_start(step, _ids, logits):
            if step == 0 and ban_ids:
                logits = logits.clone()
                logits[:, ban_ids] = -1e9
            return logits

        retry_stats: Dict[str, Any] = {}
        with MODEL_LOCK:
            retry_chunks = list(
                model.generate_stream(
                    inputs=inp,
                    tokenizer=tokenizer,
                    attention_mask=attn_mask,
                    max_new_tokens=min(max_tokens, model.config.max_position_embeddings - len(p_ids)),
                    do_sample=(temperature > 0.05),
                    repetition_penalty=1.15,
                    temperature=max(temperature, 1e-4),
                    top_p=top_p,
                    eos_token_id=tokenizer.eos_token_id,
                    registry=BufferRegistry(),
                    budget=ExecutionBudget(),
                    stream_mode="text",
                    logits_processor=_ban_tool_start,
                    stats=retry_stats,
                )
            )
        retry_text = "".join(retry_chunks)
        clean_text, tool_calls = extract_tool_calls(retry_text, allowed_tool_names=allowed_names)
        if "<tool_call>" in clean_text or "</tool_call>" in clean_text:
            clean_text = clean_text.replace("<tool_call>", "").replace("</tool_call>", "").strip()
        stats["tool_suppressed_retry"] = True
    stats["abstained"] = False

    stats["infinite_context"] = inf_meta

    if RUNTIME_CTX.get("verbose", True):
        last_u = next((m.get("content", "")[:60] for m in reversed(norm_msgs) if m.get("role") == "user"), "")
        print(
            f"[FoldMind] user={last_u!r} | first_ent={first_ent:.3f} | mean_conf={mean_conf:.2f} | "
            f"malformed={malformed_tc} | abst={stats['abstained']} | "
            f"tools={[t['function']['name'] for t in tool_calls]} | out={clean_text[:50]!r}",
            flush=True,
        )

    return clean_text, tool_calls, stats


class OpenAIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        if RUNTIME_CTX.get("verbose", True):
            super().log_message(format, *args)

    def _send_json(self, code: int, obj: Dict[str, Any]):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {
                "status": "ok",
                "model": RUNTIME_CTX["model_id"],
                "arch": "foldmind-2simplicial-v1",
                "infinite_context": True,
                "stream_decoupled": True,
            })
            return
        if self.path == "/v1/models":
            self._send_json(200, {
                "object": "list",
                "data": [{
                    "id": RUNTIME_CTX["model_id"],
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "foldmind",
                }],
            })
            return
        self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception as e:
            self._send_json(400, {"error": {"message": f"Invalid JSON: {e}"}})
            return

        messages = req.get("messages", [])
        tools = req.get("tools")
        stream = bool(req.get("stream", False))
        max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 160)
        temperature = float(req.get("temperature", 0.0))
        top_p = float(req.get("top_p", 0.9))
        model_name = req.get("model") or RUNTIME_CTX["model_id"]

        clean_text, tool_calls, stats = run_inference(messages, tools, max_tokens, temperature, top_p)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        finish_reason = "tool_calls" if tool_calls else "stop"

        if not stream:
            msg: Dict[str, Any] = {"role": "assistant", "content": clean_text if clean_text else (None if tool_calls else "")}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            self._send_json(200, {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": stats.get("prompt_tokens", 0),
                    "completion_tokens": stats.get("model_generated_tokens", 0),
                    "total_tokens": stats.get("prompt_tokens", 0) + stats.get("model_generated_tokens", 0),
                },
                "foldmind_context": stats.get("infinite_context", {}),
            })
            return

        # OpenAI SSE Streaming Response
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        def _sse(payload: Dict[str, Any]):
            line = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(line)
            self.wfile.flush()

        # First delta: role
        _sse({
            "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        })
        if clean_text:
            _sse({
                "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                "choices": [{"index": 0, "delta": {"content": clean_text}, "finish_reason": None}],
            })
        if tool_calls:
            for idx, tc_obj in enumerate(tool_calls):
                _sse({
                    "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": {"tool_calls": [{"index": idx, **tc_obj}]},
                        "finish_reason": None,
                    }],
                })
        _sse({
            "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        })
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def load_model_for_server(checkpoint: str, config_path: Optional[str], device_str: str):
    device = torch.device(device_str)
    tokenizer_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "model"))
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    if config_path and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = FoldMindConfig(**json.load(f))
    else:
        cfg = FoldMindConfig(hidden_size=256, num_hidden_layers=4, num_attention_heads=4, vocab_size=len(tokenizer), max_position_embeddings=256)

    if checkpoint.endswith(".zst"):
        model = FoldMindForCausalLM.load_zstd(cfg, checkpoint, device=device)
    else:
        model = FoldMindForCausalLM(cfg)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
        model = model.to(device)
    if device.type == "cuda":
        model = model.to(torch.bfloat16)
    return model.eval(), tokenizer, device


def main():
    parser = argparse.ArgumentParser(description="FoldMind OpenAI-Compatible API Server (for Pi / VM Agents)")
    parser.add_argument("--checkpoint", type=str, default="out/foldmind_agent_256.zst")
    parser.add_argument("--config", type=str, default="out/foldmind_agent_256_config.json")
    parser.add_argument("--model_id", type=str, default="foldmind-2simplicial-agent")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    model, tokenizer, device = load_model_for_server(args.checkpoint, args.config, args.device)
    RUNTIME_CTX.update({
        "model": model,
        "tokenizer": tokenizer,
        "device": device,
        "model_id": args.model_id,
        "verbose": not args.quiet,
    })

    server = ThreadingHTTPServer((args.host, args.port), OpenAIHandler)
    print(f"[FoldMind OpenAI Server] Listening on http://{args.host}:{args.port}/v1 (model={args.model_id}, device={device})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down FoldMind server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
