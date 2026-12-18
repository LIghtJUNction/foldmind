"""
FoldMind Native Instructional Decoding Runtime:
  - Declarative Atomic IR: LIT, REF, SEQ, REPEAT, MAP
  - Built-in deterministic encoders: raw, json_escape, json_string, decimal
  - Pre-flight static validator (exact byte count, nesting depth, node count, bounds, cycle check)
    enforced BEFORE allocating any output buffer.
  - Pull-based chunked streaming executor with backpressure & cancellation.
  - Versioned compact wire format (foldmind-inst-v1) for local-expanding clients.
  - Zero eval / shell / network / arbitrary code execution.
"""
import codecs
import json
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

INST_BEGIN = "<|inst_begin|>"
INST_END = "<|inst_end|>"
COMPACT_WIRE_VERSION = "foldmind-inst-v1"

ALLOWED_ENCODERS = frozenset({"raw", "json_escape", "json_string", "decimal"})


class ProgramValidationError(ValueError):
    """Raised when an instruction program violates schema, bounds, cycle, or resource budgets."""


class ProgramCancelledError(RuntimeError):
    """Raised or caught cleanly when streaming expansion is cancelled."""


@dataclass
class ExecutionBudget:
    max_output_bytes: int = 16 * 1024 * 1024   # 16 MiB default cap
    max_depth: int = 16
    max_nodes: int = 1024
    max_repeat_count: int = 100_000
    max_map_rows: int = 100_000
    max_inspect_bytes: int = 4096              # bounded inspection cap for model reads


# ============================================================================
# Deterministic Built-in Encoders (NO eval / arbitrary code)
# ============================================================================
def apply_encoder(raw_bytes: bytes, encoder: str = "raw") -> bytes:
    if encoder == "raw" or encoder is None:
        return raw_bytes
    if encoder == "json_escape":
        text = raw_bytes.decode("utf-8")
        # json.dumps produces "..." -> strip outer quotes for inner JSON escaping
        return json.dumps(text, ensure_ascii=False)[1:-1].encode("utf-8")
    if encoder == "json_string":
        text = raw_bytes.decode("utf-8")
        return json.dumps(text, ensure_ascii=False).encode("utf-8")
    if encoder == "decimal":
        text = raw_bytes.decode("utf-8").strip()
        try:
            # Exact integer formatting if integer, else strict decimal float
            if text.lstrip("+-").isdigit():
                return str(int(text)).encode("ascii")
            val = float(text)
            if not (val == val and abs(val) != float("inf")):
                raise ValueError("non-finite")
            return f"{val:g}".encode("ascii")
        except Exception as e:
            raise ProgramValidationError(f"decimal encoder failed on {raw_bytes!r}: {e}") from e
    raise ProgramValidationError(f"Unsupported encoder {encoder!r}; allowed: {sorted(ALLOWED_ENCODERS)}")


# ============================================================================
# Buffer & Structured Row Registry (Byte-Exact, Bounded Inspection)
# ============================================================================
class BufferRegistry:
    """
    Holds registered byte buffers (inputs, templates, completed output handles)
    and structured tables (for MAP). All REF offsets/lengths are strictly in BYTES.
    """

    def __init__(self):
        self._buffers: Dict[str, bytes] = {}
        self._tables: Dict[str, List[Dict[str, bytes]]] = {}
        self._active_handles: set = set()  # guards against circular references

    def register_bytes(self, buf_id: str, data: Union[bytes, str]) -> str:
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        self._buffers[buf_id] = raw
        return buf_id

    def register_table(self, table_id: str, rows: List[Dict[str, Any]]) -> str:
        norm_rows: List[Dict[str, bytes]] = []
        for row in rows:
            if not isinstance(row, dict):
                raise ProgramValidationError(f"Table {table_id!r} row must be dict, got {type(row)}")
            norm_row: Dict[str, bytes] = {}
            for k, v in row.items():
                if isinstance(v, bytes):
                    norm_row[str(k)] = v
                elif isinstance(v, str):
                    norm_row[str(k)] = v.encode("utf-8")
                else:
                    norm_row[str(k)] = str(v).encode("utf-8")
            norm_rows.append(norm_row)
        self._tables[table_id] = norm_rows
        return table_id

    def has_buffer(self, buf_id: str) -> bool:
        return buf_id in self._buffers

    def has_table(self, table_id: str) -> bool:
        return table_id in self._tables

    def get_table(self, table_id: str) -> List[Dict[str, bytes]]:
        if table_id not in self._tables:
            raise ProgramValidationError(f"Unknown table id: {table_id!r}")
        return self._tables[table_id]

    def resolve_ref_bytes(
        self,
        ref_id: str,
        start: int,
        length: Optional[int],
        row_scope: Optional[Dict[str, bytes]] = None,
    ) -> bytes:
        if ref_id in self._active_handles:
            raise ProgramValidationError(f"Circular reference detected for handle {ref_id!r}")

        buf: Optional[bytes] = None
        if row_scope is not None:
            if ref_id.startswith("row.") and ref_id[4:] in row_scope:
                buf = row_scope[ref_id[4:]]
            elif ref_id in row_scope:
                buf = row_scope[ref_id]
        if buf is None and ref_id in self._buffers:
            buf = self._buffers[ref_id]
        if buf is None:
            raise ProgramValidationError(f"Unknown REF id: {ref_id!r}")

        if not isinstance(start, int) or start < 0:
            raise ProgramValidationError(f"REF {ref_id!r} invalid start={start}")
        if length is None:
            if start > len(buf):
                raise ProgramValidationError(f"REF {ref_id!r} start={start} exceeds buffer len={len(buf)}")
            return buf[start:]
        if not isinstance(length, int) or length < 0:
            raise ProgramValidationError(f"REF {ref_id!r} invalid len={length}")
        if start + length > len(buf):
            raise ProgramValidationError(
                f"REF {ref_id!r} out of bounds: start({start}) + len({length}) > buffer_len({len(buf)})"
            )
        return buf[start : start + length]

    def read_bounded(self, buf_id: str, start: int, length: int, budget: ExecutionBudget) -> bytes:
        """Explicit bounded read for model inspection when needed."""
        if length > budget.max_inspect_bytes:
            raise ProgramValidationError(
                f"Bounded read length {length} exceeds max_inspect_bytes={budget.max_inspect_bytes}"
            )
        return self.resolve_ref_bytes(buf_id, start, length)

    def mark_active(self, handle_id: str):
        self._active_handles.add(handle_id)

    def unmark_active(self, handle_id: str):
        self._active_handles.discard(handle_id)


# ============================================================================
# Atomic Instruction IR Parsing & Pre-Flight Static Validation
# ============================================================================
def parse_program_json(text: str) -> Dict[str, Any]:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise ProgramValidationError(f"Invalid instruction JSON: {e}") from e
    if not isinstance(obj, dict) or "op" not in obj:
        raise ProgramValidationError("Instruction node must be a JSON object with an 'op' field")
    return obj


def _lit_to_bytes(node: Dict[str, Any]) -> bytes:
    if "bytes" in node:
        val = node["bytes"]
        if isinstance(val, bytes):
            return val
        if isinstance(val, str):
            return val.encode("utf-8")
        if isinstance(val, list) and all(isinstance(x, int) and 0 <= x <= 255 for x in val):
            return bytes(val)
        raise ProgramValidationError(f"LIT 'bytes' must be str, bytes, or byte-list, got {type(val)}")
    if "text" in node and isinstance(node["text"], str):
        return node["text"].encode("utf-8")
    raise ProgramValidationError("LIT requires 'bytes' (or 'text') field")


@dataclass
class ValidationReport:
    total_output_bytes: int
    max_depth: int
    total_nodes: int


def validate_program(
    program: Dict[str, Any],
    registry: BufferRegistry,
    budget: ExecutionBudget = ExecutionBudget(),
    target_handle: Optional[str] = None,
) -> ValidationReport:
    """
    Pre-flight static validation of the entire AST BEFORE allocating any output buffer.
    Computes exact output byte size, max nesting depth, total node count, and verifies
    all REF ids, byte bounds, encoders, and absence of circular references.
    """
    if target_handle is not None:
        registry.mark_active(target_handle)
    try:
        node_count = 0
        peak_depth = 0

        def _check(node: Any, depth: int, row_scope: Optional[Dict[str, bytes]]) -> int:
            nonlocal node_count, peak_depth
            if not isinstance(node, dict) or "op" not in node:
                raise ProgramValidationError("Every instruction node must be a dict with 'op'")
            if depth > budget.max_depth:
                raise ProgramValidationError(f"Nesting depth {depth} exceeds max_depth={budget.max_depth}")
            peak_depth = max(peak_depth, depth)
            node_count += 1
            if node_count > budget.max_nodes:
                raise ProgramValidationError(f"Instruction node count {node_count} exceeds max_nodes={budget.max_nodes}")

            op = node["op"]
            if op == "LIT":
                raw = _lit_to_bytes(node)
                return len(raw)

            elif op == "REF":
                ref_id = node.get("id")
                if not isinstance(ref_id, str) or not ref_id:
                    raise ProgramValidationError("REF requires non-empty string 'id'")
                start = node.get("start", 0)
                length = node.get("len", None)
                enc = node.get("enc", node.get("encoder", "raw"))
                if enc not in ALLOWED_ENCODERS:
                    raise ProgramValidationError(f"Invalid encoder {enc!r}")
                raw = registry.resolve_ref_bytes(ref_id, start, length, row_scope=row_scope)
                encoded = apply_encoder(raw, enc)
                return len(encoded)

            elif op == "SEQ":
                parts = node.get("parts")
                if not isinstance(parts, list):
                    raise ProgramValidationError("SEQ requires list 'parts'")
                total = 0
                for p in parts:
                    total += _check(p, depth + 1, row_scope)
                    if total > budget.max_output_bytes:
                        raise ProgramValidationError(
                            f"Program output size {total}B exceeds max_output_bytes={budget.max_output_bytes}B"
                        )
                return total

            elif op == "REPEAT":
                count = node.get("count")
                if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                    raise ProgramValidationError(f"REPEAT requires non-negative int 'count', got {count!r}")
                if count > budget.max_repeat_count:
                    raise ProgramValidationError(
                        f"REPEAT count {count} exceeds max_repeat_count={budget.max_repeat_count}"
                    )
                part = node.get("part")
                part_bytes = _check(part, depth + 1, row_scope)
                total = part_bytes * count
                if total > budget.max_output_bytes:
                    raise ProgramValidationError(
                        f"REPEAT output size {total}B ({part_bytes}B x {count}) exceeds max_output_bytes={budget.max_output_bytes}B"
                    )
                return total

            elif op == "MAP":
                rows_spec = node.get("rows")
                if isinstance(rows_spec, str):
                    rows = registry.get_table(rows_spec)
                elif isinstance(rows_spec, list):
                    # Inline structured rows
                    rows = []
                    for r in rows_spec:
                        if not isinstance(r, dict):
                            raise ProgramValidationError("Inline MAP rows must be dicts")
                        rows.append({str(k): (v if isinstance(v, bytes) else str(v).encode("utf-8")) for k, v in r.items()})
                else:
                    raise ProgramValidationError("MAP 'rows' must be a registered table id (str) or list of dicts")

                if len(rows) > budget.max_map_rows:
                    raise ProgramValidationError(f"MAP rows {len(rows)} exceeds max_map_rows={budget.max_map_rows}")

                body = node.get("body")
                sep = node.get("sep")
                if len(rows) == 0:
                    # Still validate AST shape on empty scope if sep exists
                    if sep is not None:
                        _check(sep, depth + 1, row_scope)
                    return 0

                sep_bytes = _check(sep, depth + 1, row_scope) if sep is not None else 0
                total = 0
                # Check AST node budget once for body template, then check exact byte sizes per row
                saved_nodes = node_count
                for idx, r in enumerate(rows):
                    if idx > 0:
                        node_count = saved_nodes  # body AST is reused per row, not duplicated
                        total += sep_bytes
                    total += _check(body, depth + 1, r)
                    if total > budget.max_output_bytes:
                        raise ProgramValidationError(
                            f"MAP output size {total}B exceeds max_output_bytes={budget.max_output_bytes}B"
                        )
                return total

            else:
                raise ProgramValidationError(f"Unknown instruction op: {op!r}")

        total_bytes = _check(program, 1, None)
        return ValidationReport(total_output_bytes=total_bytes, max_depth=peak_depth, total_nodes=node_count)
    finally:
        if target_handle is not None:
            registry.unmark_active(target_handle)


# ============================================================================
# Pull-Based Chunked Streaming Executor (Backpressure + Cancellation)
# ============================================================================
def stream_execute_bytes(
    program: Dict[str, Any],
    registry: BufferRegistry,
    budget: ExecutionBudget = ExecutionBudget(),
    chunk_size: int = 4096,
    cancel_event: Optional[threading.Event] = None,
    validate_first: bool = True,
    target_handle: Optional[str] = None,
) -> Iterator[bytes]:
    """
    Deterministically executes a validated instruction program, yielding bounded
    byte chunks (<= chunk_size). Supports pull-based backpressure and cancellation.
    """
    if validate_first:
        validate_program(program, registry, budget=budget, target_handle=target_handle)

    buf = bytearray()

    def _check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            raise ProgramCancelledError("Instruction expansion cancelled")

    def _emit(data: bytes) -> Iterator[bytes]:
        if not data:
            return
        mv = memoryview(data)
        pos = 0
        n = len(mv)
        while pos < n:
            _check_cancel()
            space = chunk_size - len(buf)
            take = min(space, n - pos)
            buf.extend(mv[pos : pos + take])
            pos += take
            if len(buf) >= chunk_size:
                yield bytes(buf)
                buf.clear()

    def _run(node: Dict[str, Any], row_scope: Optional[Dict[str, bytes]]) -> Iterator[bytes]:
        _check_cancel()
        op = node["op"]
        if op == "LIT":
            yield from _emit(_lit_to_bytes(node))
        elif op == "REF":
            raw = registry.resolve_ref_bytes(
                node["id"], node.get("start", 0), node.get("len", None), row_scope=row_scope
            )
            yield from _emit(apply_encoder(raw, node.get("enc", node.get("encoder", "raw"))))
        elif op == "SEQ":
            for p in node["parts"]:
                yield from _run(p, row_scope)
        elif op == "REPEAT":
            count = node["count"]
            part = node["part"]
            # Fast path: if part is pure LIT, emit in chunked slices without Python per-iter overhead
            if part["op"] == "LIT" and count > 0:
                unit = _lit_to_bytes(part)
                if unit:
                    # Build a modest repeat block <= chunk_size to stream efficiently
                    reps_per_blk = max(1, chunk_size // max(1, len(unit)))
                    blk = unit * min(count, reps_per_blk)
                    rem = count
                    while rem > 0:
                        _check_cancel()
                        if rem >= reps_per_blk:
                            yield from _emit(blk)
                            rem -= reps_per_blk
                        else:
                            yield from _emit(unit * rem)
                            rem = 0
            else:
                for _ in range(count):
                    yield from _run(part, row_scope)
        elif op == "MAP":
            rows_spec = node["rows"]
            if isinstance(rows_spec, str):
                rows = registry.get_table(rows_spec)
            else:
                rows = [
                    {str(k): (v if isinstance(v, bytes) else str(v).encode("utf-8")) for k, v in r.items()}
                    for r in rows_spec
                ]
            body = node["body"]
            sep = node.get("sep")
            for idx, r in enumerate(rows):
                if idx > 0 and sep is not None:
                    yield from _run(sep, row_scope)
                yield from _run(body, r)

    yield from _run(program, None)
    if buf:
        _check_cancel()
        yield bytes(buf)
        buf.clear()


def execute_to_bytes(
    program: Dict[str, Any],
    registry: BufferRegistry,
    budget: ExecutionBudget = ExecutionBudget(),
    chunk_size: int = 4096,
    cancel_event: Optional[threading.Event] = None,
) -> bytes:
    return b"".join(
        stream_execute_bytes(program, registry, budget=budget, chunk_size=chunk_size, cancel_event=cancel_event)
    )


# ============================================================================
# Versioned Compact Wire Format (for local-expanding clients)
# ============================================================================
def encode_compact_frame(kind: str, payload: Any) -> bytes:
    """
    NDJSON versioned compact wire frame:
      kind='lit':  {"v": "foldmind-inst-v1", "k": "lit", "d": "<text>"}
      kind='prog': {"v": "foldmind-inst-v1", "k": "prog", "p": <program_ast>, "h": "<handle_id>"}
    """
    frame = {"v": COMPACT_WIRE_VERSION, "k": kind}
    if kind == "lit":
        frame["d"] = payload
    elif kind == "prog":
        frame["p"] = payload["program"]
        if payload.get("handle"):
            frame["h"] = payload["handle"]
    else:
        raise ValueError(f"Unknown compact frame kind: {kind}")
    return (json.dumps(frame, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def expand_compact_wire(
    wire_frames: Iterator[bytes],
    registry: BufferRegistry,
    budget: ExecutionBudget = ExecutionBudget(),
    chunk_size: int = 4096,
    cancel_event: Optional[threading.Event] = None,
) -> Iterator[bytes]:
    """Client-side local expander for versioned compact wire frames."""
    for raw_line in wire_frames:
        frame = json.loads(raw_line.decode("utf-8"))
        if frame.get("v") != COMPACT_WIRE_VERSION:
            raise ProgramValidationError(f"Unsupported compact wire version: {frame.get('v')}")
        if frame["k"] == "lit":
            yield frame["d"].encode("utf-8")
        elif frame["k"] == "prog":
            yield from stream_execute_bytes(
                frame["p"], registry, budget=budget, chunk_size=chunk_size, cancel_event=cancel_event
            )
        else:
            raise ProgramValidationError(f"Unknown compact frame kind: {frame['k']}")


# ============================================================================
# Dual-Stream Boundary Parser (Separates Model Stream vs User Stream)
# ============================================================================
class DualStreamExecutor:
    """
    Incremental state machine attached directly to token-by-token generation.
    - Free text is streamed immediately to the User Stream (never misparsed as instruction).
    - Text enclosed in <|inst_begin|> ... <|inst_end|> is buffered, validated as a complete
      instruction program, and expanded chunk-by-chunk to the User Stream (or emitted as a
      compact wire frame in mode='compact').
    - Expanded output is NEVER fed back into the model's context or AB-UV cache.
    - Optionally registers a compact output handle ('out_0', 'out_1', ...) for later bounded REF.
    """

    def __init__(
        self,
        registry: BufferRegistry,
        budget: ExecutionBudget = ExecutionBudget(),
        mode: str = "text",  # "text" (full UTF-8 user stream) or "compact" (versioned wire frames)
        chunk_size: int = 4096,
        cancel_event: Optional[threading.Event] = None,
        store_output_handles: bool = False,
    ):
        assert mode in ("text", "compact")
        self.registry = registry
        self.budget = budget
        self.mode = mode
        self.chunk_size = chunk_size
        self.cancel_event = cancel_event
        self.store_output_handles = store_output_handles

        self._in_inst = False
        self._pending_text = ""
        self._inst_buf = ""
        self._prog_count = 0
        self.programs_executed: List[Dict[str, Any]] = []
        self.total_expanded_bytes: int = 0
        self.total_wire_bytes: int = 0

    def feed_model_text(self, piece: str) -> Iterator[Union[str, bytes]]:
        """
        Feed newly decoded model token text. Yields:
          - str chunks when mode='text' (safe incremental UTF-8 decoding across chunk boundaries)
          - bytes NDJSON wire frames when mode='compact'
        """
        if not piece:
            return
        self._pending_text += piece

        while self._pending_text:
            if not self._in_inst:
                idx = self._pending_text.find(INST_BEGIN)
                if idx != -1:
                    if idx > 0:
                        lit = self._pending_text[:idx]
                        yield from self._emit_literal(lit)
                    self._pending_text = self._pending_text[idx + len(INST_BEGIN) :]
                    self._in_inst = True
                    self._inst_buf = ""
                else:
                    # Keep potential partial prefix of INST_BEGIN buffered
                    keep = self._partial_marker_len(self._pending_text, INST_BEGIN)
                    flush_len = len(self._pending_text) - keep
                    if flush_len > 0:
                        lit = self._pending_text[:flush_len]
                        self._pending_text = self._pending_text[flush_len:]
                        yield from self._emit_literal(lit)
                    break
            else:
                idx = self._pending_text.find(INST_END)
                if idx != -1:
                    self._inst_buf += self._pending_text[:idx]
                    self._pending_text = self._pending_text[idx + len(INST_END) :]
                    self._in_inst = False
                    yield from self._execute_block(self._inst_buf.strip())
                    self._inst_buf = ""
                else:
                    keep = self._partial_marker_len(self._pending_text, INST_END)
                    flush_len = len(self._pending_text) - keep
                    if flush_len > 0:
                        self._inst_buf += self._pending_text[:flush_len]
                        self._pending_text = self._pending_text[flush_len:]
                    break

    def finish(self) -> Iterator[Union[str, bytes]]:
        if self._in_inst:
            raise ProgramValidationError("Unterminated instruction block (missing <|inst_end|>)")
        if self._pending_text:
            lit = self._pending_text
            self._pending_text = ""
            yield from self._emit_literal(lit)

    @staticmethod
    def _partial_marker_len(text: str, marker: str) -> int:
        max_k = min(len(text), len(marker) - 1)
        for k in range(max_k, 0, -1):
            if text.endswith(marker[:k]):
                return k
        return 0

    def _emit_literal(self, text: str) -> Iterator[Union[str, bytes]]:
        raw_len = len(text.encode("utf-8"))
        self.total_expanded_bytes += raw_len
        if self.mode == "text":
            self.total_wire_bytes += raw_len
            yield text
        else:
            frame = encode_compact_frame("lit", text)
            self.total_wire_bytes += len(frame)
            yield frame

    def _execute_block(self, raw_json: str) -> Iterator[Union[str, bytes]]:
        prog = parse_program_json(raw_json)
        handle_id = f"out_{self._prog_count}"
        report = validate_program(prog, self.registry, budget=self.budget, target_handle=handle_id)
        self._prog_count += 1
        self.programs_executed.append({"handle": handle_id, "program": prog, "bytes": report.total_output_bytes})

        if self.mode == "compact":
            frame = encode_compact_frame("prog", {"program": prog, "handle": handle_id})
            self.total_expanded_bytes += report.total_output_bytes
            self.total_wire_bytes += len(frame)
            if self.store_output_handles:
                # Only materialize handle if explicitly requested & within inspectable/budget limits
                self.registry.register_bytes(
                    handle_id,
                    execute_to_bytes(prog, self.registry, budget=self.budget, chunk_size=self.chunk_size, cancel_event=self.cancel_event),
                )
            yield frame
        else:
            utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
            captured = bytearray() if self.store_output_handles else None
            for chunk in stream_execute_bytes(
                prog,
                self.registry,
                budget=self.budget,
                chunk_size=self.chunk_size,
                cancel_event=self.cancel_event,
                validate_first=False,
            ):
                self.total_expanded_bytes += len(chunk)
                self.total_wire_bytes += len(chunk)
                if captured is not None:
                    captured.extend(chunk)
                decoded = utf8_decoder.decode(chunk, final=False)
                if decoded:
                    yield decoded
            tail = utf8_decoder.decode(b"", final=True)
            if tail:
                yield tail
            if captured is not None:
                self.registry.register_bytes(handle_id, bytes(captured))
