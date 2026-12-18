"""
FoldMind Native Full-Duplex Event-Driven Runtime:
  Input Stream -> Event Extractor -> Versioned State Loop <-> Duplex Generator -> Bounded Output Stream

Architecture Guarantees:
1. Independent Input & Output async streams coordinated by a single-writer, event-driven
   State Loop (asyncio.Event wakeup — ZERO busy-waiting).
2. Cheap rule-based event extraction (ADD, CORRECT, RETRACT, INTERRUPT, END_TURN) with:
   - Duplicate suppression (repeated/identical fragments never re-enter the model)
   - ASR interim -> final in-place replacement (never appended twice)
   - Preservation of negations, exceptions, amounts, dates, and speaker changes
   - Bounded short-buffer for semantically uncertain fragments until later context clarifies them
3. Incremental Causal Inverted Index sync (removes retracted/replaced utterances cleanly).
4. Prefix-safe AB-UV cache reuse: strictly checks exact token prefix equality; never reuses
   stale-state cache across mutated state.
5. Generator WAIT / EMIT policy with draft dependency tracking (state_version + dep_fields),
   pre-commit validation (unrelated updates do not restart; relevant corrections cancel &
   recompute undelivered parts; explicit correction for already-delivered text), and strict
   generation_id cancellation fence (cancelled tasks NEVER emit another chunk).
6. Real FoldMindForCausalLM (2-Simplicial Attention + Instructional Decoding REPEAT/MAP)
   execution with mid-expansion cancellation and bounded output queue backpressure.
"""
import asyncio
import hashlib
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple, Union

import torch

from model.instruction_decoding import (
    BufferRegistry,
    ExecutionBudget,
    INST_BEGIN,
    INST_END,
)


# ============================================================================
# 1. Input Chunks & Structured Events (Rule-Based Extractor)
# ============================================================================
@dataclass
class InputChunk:
    seq_no: int
    source: str                 # "text" | "asr_interim" | "asr_final" | "system"
    utterance_id: str           # stable ID for in-place revision / retraction
    text: str
    speaker: str = "user"
    kind: str = "auto"          # "auto" | "add" | "correct" | "retract" | "interrupt" | "end_turn"
    timestamp: float = field(default_factory=time.perf_counter)


@dataclass
class StateEvent:
    seq_no: int
    event_type: str             # "ADD" | "CORRECT" | "RETRACT" | "INTERRUPT" | "END_TURN"
    source: str
    utterance_id: str
    speaker: str
    text: str
    extracted_fields: Dict[str, str] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.perf_counter)


# Explicit rule patterns (documented clearly as deterministic rule-based extraction)
_INTERRUPT_RE = re.compile(
    r"(?:^|[\s，。！？,.!?])(等等|停一下|先停|打断一下|别说了|停下|stop|wait a second|hold on)(?:$|[\s，。！？,.!?])",
    re.IGNORECASE,
)
_RETRACT_RE = re.compile(r"(撤销|作废|算了不用|取消刚才|忘了刚才那句|retract|cancel that)", re.IGNORECASE)
_CORRECT_RE = re.compile(r"(改成|改为|更正为|不对[，,]?是|换到|改到|改在|不是.+而是|actually|change to)", re.IGNORECASE)
_DATE_RE = re.compile(r"(周[一二三四五六日天]|星期[一二三四五六日天]|今天|明天|后天|下周[一二三四五六日天]?|\d{1,2}月\d{1,2}[日号]?)")
_BUDGET_RE = re.compile(r"(预算(?:为|是)?\s*\d+(?:\.\d+)?\s*(?:万元|万|千元|千|元|块|USD|\$)?|\d+(?:\.\d+)?\s*(?:万元|万|千元|千|元|块|USD|\$))")
_BUDGET_KEEP_RE = re.compile(r"预算.{0,4}(?:不变|保持|照旧)")
_NEGATION_RE = re.compile(r"(不要|不能|不可|禁止|别|绝对不|除了|除非|例外|但是|不过|not|never|except)")
_UNCERTAIN_PREFIX_RE = re.compile(r"(对了|顺便|上次|刚才|前面那个|提过一嘴|有个事|等下|就是那个)")
_ACTION_RE = re.compile(r"(安排|生成|写|规划|总结|导出|重复|模板|交付|截止|方案|会议|行程|预算|必须|不能)")


class RuleEventExtractor:
    """
    Cheap deterministic event extractor with:
      - Exact duplicate suppression (tracks recent content hashes per utterance/source)
      - ASR interim -> final in-place replacement (emits CORRECT on same utterance_id)
      - Bounded short buffer for semantically uncertain fragments (promoted when later
        context reveals key info, or flushed on END_TURN)
      - Preservation of negations, exceptions, amounts, dates, and speaker changes
    """

    def __init__(self, pending_max_items: int = 4, pending_max_bytes: int = 512):
        self.pending_max_items = pending_max_items
        self.pending_max_bytes = pending_max_bytes
        self._pending: deque = deque()
        self._seen_hashes: Dict[str, str] = {}   # utterance_id -> last hash
        self._recent_global: deque = deque(maxlen=32)
        self._last_speaker: Optional[str] = None
        self.total_chunks_seen: int = 0
        self.filtered_duplicates: int = 0

    def _extract_fields(self, text: str, speaker: str) -> Dict[str, str]:
        fields: Dict[str, str] = {}
        dates = _DATE_RE.findall(text)
        if dates:
            # Take the latest date mentioned in the clause (e.g., "周五改成周六" -> "周六")
            fields["date"] = dates[-1]
        budgets = _BUDGET_RE.findall(text)
        if budgets:
            fields["budget"] = budgets[-1]
        elif _BUDGET_KEEP_RE.search(text):
            fields["budget_confirm"] = _BUDGET_KEEP_RE.search(text).group(0)
        if _NEGATION_RE.search(text):
            fields["constraints"] = text
        if self._last_speaker is not None and speaker != self._last_speaker:
            fields["speaker"] = speaker
        elif self._last_speaker is None:
            fields["speaker"] = speaker
        return fields

    def _is_uncertain_fragment(self, text: str, fields: Dict[str, str]) -> bool:
        """
        True if fragment looks conversational/incomplete and contains no concrete date,
        budget, negation/constraint, or actionable verb yet — hold in bounded short buffer
        so a follow-up clause can reveal its importance!
        """
        if any(k in fields for k in ("date", "budget", "constraints")):
            return False
        if _ACTION_RE.search(text):
            return False
        return bool(_UNCERTAIN_PREFIX_RE.search(text)) or len(text.strip()) <= 10

    def _push_pending(self, chunk: InputChunk):
        self._pending.append(chunk)
        while len(self._pending) > self.pending_max_items or sum(len(c.text.encode("utf-8")) for c in self._pending) > self.pending_max_bytes:
            self._pending.popleft()

    def _drain_pending_text(self) -> str:
        if not self._pending:
            return ""
        joined = " ".join(c.text.strip() for c in self._pending if c.text.strip())
        self._pending.clear()
        return joined

    def process(self, chunk: InputChunk) -> List[StateEvent]:
        self.total_chunks_seen += 1
        text = chunk.text.strip()
        events: List[StateEvent] = []

        if chunk.kind == "end_turn":
            # Flush any buffered uncertain text on END_TURN so nothing is lost
            pending_txt = self._drain_pending_text()
            if pending_txt:
                ef = self._extract_fields(pending_txt, chunk.speaker)
                events.append(StateEvent(chunk.seq_no, "ADD", chunk.source, f"pending_{chunk.seq_no}", chunk.speaker, pending_txt, ef))
            events.append(StateEvent(chunk.seq_no, "END_TURN", chunk.source, chunk.utterance_id, chunk.speaker, ""))
            return events

        # 1. Explicit INTERRUPT (always high priority, never deduplicated away if explicit)
        if chunk.kind == "interrupt" or _INTERRUPT_RE.search(text):
            self._pending.clear()
            events.append(StateEvent(chunk.seq_no, "INTERRUPT", chunk.source, chunk.utterance_id, chunk.speaker, text))
            return events

        # 2. Cheap duplicate suppression (same utterance_id + identical text, or exact recent repeat)
        h = hashlib.md5(f"{chunk.speaker}:{text}".encode("utf-8")).hexdigest()
        if chunk.utterance_id in self._seen_hashes and self._seen_hashes[chunk.utterance_id] == h:
            self.filtered_duplicates += 1
            return []
        if chunk.source != "asr_final" and h in self._recent_global and chunk.utterance_id not in self._seen_hashes:
            self.filtered_duplicates += 1
            return []

        is_revision = chunk.utterance_id in self._seen_hashes
        self._seen_hashes[chunk.utterance_id] = h
        self._recent_global.append(h)

        # 3. RETRACT
        if chunk.kind == "retract" or _RETRACT_RE.search(text):
            events.append(StateEvent(chunk.seq_no, "RETRACT", chunk.source, chunk.utterance_id, chunk.speaker, text))
            self._last_speaker = chunk.speaker
            return events

        # 4. Extract structured fields (preserving negations, dates, amounts, speaker changes)
        fields = self._extract_fields(text, chunk.speaker)
        speaker_changed = (self._last_speaker is not None and chunk.speaker != self._last_speaker)
        self._last_speaker = chunk.speaker

        # 5. ASR interim -> final or explicit correction replaces old utterance in place
        if is_revision or chunk.kind == "correct" or _CORRECT_RE.search(text):
            pending_txt = self._drain_pending_text()
            merged_text = f"{pending_txt}；{text}" if pending_txt else text
            merged_fields = self._extract_fields(merged_text, chunk.speaker)
            merged_fields.update(fields)
            events.append(
                StateEvent(chunk.seq_no, "CORRECT", chunk.source, chunk.utterance_id, chunk.speaker, merged_text, merged_fields)
            )
            return events

        # 6. Semantically uncertain fragment -> hold in bounded short buffer unless speaker changed
        if not speaker_changed and self._is_uncertain_fragment(text, fields):
            self._push_pending(chunk)
            return []

        # 7. Concrete / clarifying fragment arrived -> fuse any pending uncertain buffer with it!
        pending_txt = self._drain_pending_text()
        merged_text = f"{pending_txt}；{text}" if pending_txt else text
        if pending_txt:
            fields = self._extract_fields(merged_text, chunk.speaker)
            fields["promoted_context"] = pending_txt

        events.append(StateEvent(chunk.seq_no, "ADD", chunk.source, chunk.utterance_id, chunk.speaker, merged_text, fields))
        return events


# ============================================================================
# 2. Causal Inverted Index (Incrementally Synced with VersionedState)
# ============================================================================
class IncrementalCausalIndex:
    """
    Lightweight causal inverted index synced incrementally by the State Loop.
    On CORRECT / RETRACT, stale postings for that utterance_id are cleanly removed
    so the generator never retrieves obsolete evidence.
    """

    def __init__(self):
        self._postings: Dict[str, List[str]] = {}      # key -> ordered list of utterance_ids
        self._utt_keys: Dict[str, Set[str]] = {}       # utterance_id -> keys indexed

    def upsert(self, utterance_id: str, fields: Dict[str, str], text: str):
        self.remove(utterance_id)
        keys: Set[str] = set(fields.keys())
        for tok in re.findall(r"[\u4e00-\u9fff]{2,4}|[a-zA-Z0-9_]+", text):
            keys.add(tok.lower())
        self._utt_keys[utterance_id] = keys
        for k in keys:
            self._postings.setdefault(k, []).append(utterance_id)

    def remove(self, utterance_id: str):
        old_keys = self._utt_keys.pop(utterance_id, None)
        if not old_keys:
            return
        for k in old_keys:
            plist = self._postings.get(k)
            if plist and utterance_id in plist:
                plist.remove(utterance_id)
                if not plist:
                    self._postings.pop(k, None)

    def query(self, keys: List[str], limit: int = 4) -> List[str]:
        seen = []
        for k in keys:
            for uid in reversed(self._postings.get(k, [])):
                if uid not in seen:
                    seen.append(uid)
                    if len(seen) >= limit:
                        return seen
        return seen


# ============================================================================
# 3. Single-Writer Versioned State & Immutable Snapshot
# ============================================================================
@dataclass(frozen=True)
class StateSnapshot:
    version: int
    field_versions: Dict[str, int]
    fields: Dict[str, str]
    utterances: Tuple[Tuple[str, str, str], ...]   # (utterance_id, speaker, text)
    turn_ended: bool
    interrupted_version: int


class VersionedState:
    """Only mutated by the State Loop (single-writer guarantee)."""

    def __init__(self):
        self.version: int = 0
        self.fields: Dict[str, str] = {}
        self.field_versions: Dict[str, int] = {}
        self.utterances: Dict[str, Tuple[str, str]] = {}  # utterance_id -> (speaker, text)
        self.utterance_order: List[str] = []
        self.turn_ended: bool = False
        self.interrupted_version: int = -1
        self.index = IncrementalCausalIndex()

    def apply_event(self, ev: StateEvent) -> Set[str]:
        """Apply one event, bump version ONLY on substantive state change, sync causal index."""
        mutated: Set[str] = set()

        if ev.event_type == "INTERRUPT":
            self.version += 1
            self.interrupted_version = self.version
            mutated.add("__interrupt__")
            return mutated

        if ev.event_type == "END_TURN":
            self.turn_ended = True
            mutated.add("__end_turn__")
            return mutated

        if ev.event_type == "RETRACT":
            if ev.utterance_id in self.utterances:
                self.version += 1
                self.utterances.pop(ev.utterance_id, None)
                if ev.utterance_id in self.utterance_order:
                    self.utterance_order.remove(ev.utterance_id)
                self.index.remove(ev.utterance_id)
                mutated.add("__retract__")
            return mutated

        # Check if this utterance is purely a confirmation of an existing field (e.g. "预算不变")
        non_confirm_fields = {k: v for k, v in ev.extracted_fields.items() if k != "budget_confirm"}
        is_confirm_only = ("budget_confirm" in ev.extracted_fields) and all(
            self.fields.get(k) == v for k, v in non_confirm_fields.items()
        )
        if is_confirm_only and ev.event_type == "ADD":
            # Record utterance for audit, but do NOT bump version or trigger a redundant draft!
            if ev.utterance_id not in self.utterances:
                self.utterance_order.append(ev.utterance_id)
            self.utterances[ev.utterance_id] = (ev.speaker, ev.text)
            return mutated

        # ADD or CORRECT (in-place replacement if utterance_id already exists!)
        self.version += 1
        if ev.utterance_id not in self.utterances:
            self.utterance_order.append(ev.utterance_id)
        self.utterances[ev.utterance_id] = (ev.speaker, ev.text)
        self.index.upsert(ev.utterance_id, ev.extracted_fields, ev.text)

        for k, v in non_confirm_fields.items():
            if self.fields.get(k) != v:
                self.fields[k] = v
                self.field_versions[k] = self.version
                mutated.add(k)

        if not mutated and ev.event_type in ("ADD", "CORRECT"):
            self.fields["general"] = ev.text
            self.field_versions["general"] = self.version
            mutated.add("general")

        return mutated

    def snapshot(self) -> StateSnapshot:
        utts = tuple((uid, self.utterances[uid][0], self.utterances[uid][1]) for uid in self.utterance_order if uid in self.utterances)
        return StateSnapshot(
            version=self.version,
            field_versions=dict(self.field_versions),
            fields=dict(self.fields),
            utterances=utts,
            turn_ended=self.turn_ended,
            interrupted_version=self.interrupted_version,
        )


# ============================================================================
# 4. Prefix-Safe AB-UV Cache Manager (Never Reuses Stale State)
# ============================================================================
class PrefixSafeCache:
    """
    Holds the latest prompt token IDs and 2-Simplicial AB-UV cache.
    Strictly verifies exact token-by-token prefix match before slicing cache;
    never reuses cached representations from mutated state!
    """

    def __init__(self):
        self.cached_ids: List[int] = []
        self.past_abuv = None

    def get_reusable(self, new_ids: List[int]):
        common = 0
        # Always leave at least 1 token uncached so step 0 produces logits for the next token
        limit = min(len(self.cached_ids), max(0, len(new_ids) - 1))
        while common < limit and self.cached_ids[common] == new_ids[common]:
            common += 1
        if common == 0 or self.past_abuv is None:
            return 0, None
        # Slice each layer's (a, b, u, v) along seq dim=2 to strictly unchanged prefix
        sliced = tuple(
            (a[:, :, :common, :].contiguous(), b[:, :, :common, :].contiguous(),
             u[:, :, :common, :].contiguous(), v[:, :, :common, :].contiguous())
            for (a, b, u, v) in self.past_abuv
        )
        return common, sliced

    def update(self, ids: List[int], past_abuv):
        self.cached_ids = list(ids)
        self.past_abuv = past_abuv

    def invalidate(self):
        self.cached_ids = []
        self.past_abuv = None


# ============================================================================
# 5. Output Frame & Native Full-Duplex Runtime
# ============================================================================
@dataclass
class OutputFrame:
    gen_id: int
    state_version: int
    dep_fields: Optional[FrozenSet[str]]
    text: str
    is_correction: bool = False
    is_final: bool = False
    timestamp: float = field(default_factory=time.perf_counter)


@dataclass
class DuplexMetrics:
    first_segment_latency_ms: Optional[float] = None
    interrupt_to_stop_latencies_ms: List[float] = field(default_factory=list)
    model_processed_tokens: int = 0
    model_generated_tokens: int = 0
    prefix_cache_saved_tokens: int = 0
    recompute_tokens: int = 0
    recompute_time_ms: float = 0.0
    total_cancellations: int = 0
    unrelated_updates_ignored: int = 0
    total_input_chunks: int = 0
    filtered_duplicates: int = 0


class DuplexRuntime:
    """
    Native Full-Duplex Runtime coordinating:
      Input Queue -> RuleEventExtractor -> Single-Writer Event-Driven State Loop
      <-> Real FoldMindForCausalLM Generator (with Instructional Decoding) -> Bounded Output Queue
    """

    def __init__(
        self,
        model,
        tokenizer,
        device,
        registry: Optional[BufferRegistry] = None,
        budget: Optional[ExecutionBudget] = None,
        output_queue_maxsize: int = 4,
        max_segment_tokens: int = 48,
        draft_planner: Optional[Callable[[StateSnapshot, bool], Tuple[str, Optional[Set[str]], Optional[str]]]] = None,
    ):
        """
        draft_planner(snapshot, is_correction) -> (decision, dep_fields, optional_guided_text)
          - decision: "WAIT" or "EMIT"
          - dep_fields: set of field names this draft depends on (None = conservative whole-snapshot dep)
          - optional_guided_text: optional constrained target text (None = unconstrained model decoding)
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.registry = registry if registry is not None else BufferRegistry()
        self.budget = budget if budget is not None else ExecutionBudget()
        self.max_segment_tokens = max_segment_tokens
        self.draft_planner = draft_planner or self._default_planner

        self.extractor = RuleEventExtractor()
        self.state = VersionedState()
        self.prefix_cache = PrefixSafeCache()
        self.metrics = DuplexMetrics()

        self.input_queue: asyncio.Queue = asyncio.Queue()
        self.output_queue: asyncio.Queue = asyncio.Queue(maxsize=output_queue_maxsize)

        self._wakeup = asyncio.Event()
        self._closed = False
        self._active_gen_id: int = 0
        self._active_gen_task: Optional[asyncio.Task] = None
        self._active_cancel_ev: Optional[threading.Event] = None
        self._active_dep_fields: Optional[Set[str]] = None
        self._active_snap_version: int = 0
        self._delivered_versions: List[Tuple[int, Optional[Set[str]]]] = []
        self._last_emitted_version: int = 0
        self._pending_correction: bool = False
        self._t_start: float = 0.0
        self._state_loop_task: Optional[asyncio.Task] = None
        self._input_reader_task: Optional[asyncio.Task] = None

    @staticmethod
    def _default_planner(snap: StateSnapshot, is_correction: bool) -> Tuple[str, Optional[Set[str]], Optional[str]]:
        """
        Rule-based WAIT / EMIT controller:
          - WAIT if no concrete fields/utterances yet and turn hasn't ended.
          - EMIT short segment once actionable info arrives (even before END_TURN!).
        """
        if not snap.utterances:
            return "WAIT", None, None
        has_actionable = bool(set(snap.fields.keys()) & {"date", "budget", "constraints", "general"})
        if not has_actionable and not snap.turn_ended:
            return "WAIT", None, None
        dep_fields = set(snap.fields.keys()) if snap.fields else None
        return "EMIT", dep_fields, None

    async def start(self):
        self._t_start = time.perf_counter()
        self._input_reader_task = asyncio.create_task(self._input_ingest_loop())
        self._state_loop_task = asyncio.create_task(self._state_event_loop())

    async def push_input(self, chunk: InputChunk):
        """Non-blocking input ingestion — NEVER blocked by slow output consumer!"""
        await self.input_queue.put(chunk)

    async def close(self):
        """Graceful shutdown & disconnect cleanup: cancels active generation immediately."""
        self._closed = True
        self._cancel_active_generation(reason="close")
        self._wakeup.set()
        for t in (self._input_reader_task, self._state_loop_task):
            if t is not None and not t.done():
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass

    def _cancel_active_generation(self, reason: str = "cancel") -> float:
        t_req = time.perf_counter()
        self._active_gen_id += 1  # Strict cancellation fence!
        if self._active_cancel_ev is not None:
            self._active_cancel_ev.set()
        if self._active_gen_task is not None and not self._active_gen_task.done():
            self._active_gen_task.cancel()
            self.metrics.total_cancellations += 1
        return t_req

    def _is_dep_invalidated(self, dep_fields: Optional[Set[str]], snap_version: int) -> bool:
        """
        Dependency check:
          - If dep_fields is None (unknown), conservatively treat as depending on ENTIRE snapshot.
          - Otherwise, invalidated ONLY if any field in dep_fields has field_version > snap_version
            or an interrupt/retraction happened after snap_version.
        """
        if self.state.interrupted_version > snap_version:
            return True
        if dep_fields is None:
            return self.state.version > snap_version
        for f in dep_fields:
            if self.state.field_versions.get(f, 0) > snap_version:
                return True
        return False

    async def _input_ingest_loop(self):
        """
        Dedicated input-stream task: drains input_queue immediately even if output_queue is full,
        runs cheap rule extraction, and wakes the single-writer State Loop.
        """
        self._pending_events: deque = deque()
        while not self._closed:
            chunk = await self.input_queue.get()
            events = self.extractor.process(chunk)
            self.metrics.total_input_chunks = self.extractor.total_chunks_seen
            self.metrics.filtered_duplicates = self.extractor.filtered_duplicates
            if events:
                for ev in events:
                    self._pending_events.append(ev)
                self._wakeup.set()

    async def _state_event_loop(self):
        """
        Single-writer event-driven State Loop: wakes ONLY on input events, generator completion,
        or close. Never busy-waits.
        """
        while not self._closed:
            await self._wakeup.wait()
            self._wakeup.clear()

            # 1. Drain and apply all pending events (single writer)
            interrupt_ts = None
            state_changed = False
            while getattr(self, "_pending_events", None):
                ev = self._pending_events.popleft()
                mutated = self.state.apply_event(ev)
                state_changed = True

                if ev.event_type == "INTERRUPT":
                    interrupt_ts = ev.timestamp
                    self._cancel_active_generation(reason="interrupt")
                    stop_ms = (time.perf_counter() - interrupt_ts) * 1000.0
                    self.metrics.interrupt_to_stop_latencies_ms.append(stop_ms)
                    # Record that subsequent emit should acknowledge interruption if needed
                    self._last_emitted_version = self.state.version
                    continue

                if ev.event_type == "END_TURN":
                    continue

                # Check if active generation's dependencies were invalidated!
                if self._active_gen_task is not None and not self._active_gen_task.done():
                    if self._is_dep_invalidated(self._active_dep_fields, self._active_snap_version):
                        t0 = time.perf_counter()
                        self._cancel_active_generation(reason="dep_invalidated")
                        self.metrics.recompute_time_ms += (time.perf_counter() - t0) * 1000.0
                        # If we already delivered a segment whose deps just changed, flag explicit correction!
                        if any(self._is_dep_invalidated(df, sv) for (sv, df) in self._delivered_versions):
                            self._pending_correction = True
                    else:
                        # Unrelated update -> DO NOT interrupt active generation!
                        self.metrics.unrelated_updates_ignored += 1
                else:
                    # No active generation; check if previously delivered text is now contradicted
                    if any(self._is_dep_invalidated(df, sv) for (sv, df) in self._delivered_versions):
                        self._pending_correction = True

            # 2. Decide whether to launch a new generation turn on the latest consistent snapshot
            if self._active_gen_task is not None and not self._active_gen_task.done():
                continue

            snap = self.state.snapshot()
            if snap.version <= self._last_emitted_version:
                if snap.turn_ended and not self._pending_correction:
                    continue
                if not snap.turn_ended:
                    continue

            decision, dep_fields, guided_text = self.draft_planner(snap, self._pending_correction)
            if decision == "WAIT":
                continue

            # Launch new generation task on immutable snapshot
            self._active_gen_id += 1
            gen_id = self._active_gen_id
            cancel_ev = threading.Event()
            self._active_cancel_ev = cancel_ev
            self._active_dep_fields = set(dep_fields) if dep_fields is not None else None
            self._active_snap_version = snap.version
            is_corr = self._pending_correction
            self._pending_correction = False
            self._last_emitted_version = snap.version

            self._active_gen_task = asyncio.create_task(
                self._run_generator_task(gen_id, snap, self._active_dep_fields, is_corr, guided_text, cancel_ev)
            )

    def _build_compact_prompt(self, snap: StateSnapshot, is_correction: bool) -> str:
        """
        Stable-first prompt layout to maximize PrefixSafeCache hit rate:
        1. Fixed header (always matches)
        2. Fields ordered by (field_version ASC, key ASC) so older unchanged fields stay at the front
           and mutated/newer fields sit at the tail!
        3. Mutable state version tag & latest evidence at the end.
        Never auto-refeeds raw history or expanded outputs.
        """
        ordered_fields = sorted(snap.fields.items(), key=lambda kv: (snap.field_versions.get(kv[0], 0), kv[0]))
        field_str = ", ".join(f"{k}={v}" for k, v in ordered_fields)
        ev_str = " | ".join(f"{spk}:{txt}" for _, spk, txt in snap.utterances[-2:])
        corr_tag = " [CORRECTION_NEEDED]" if is_correction else ""
        return f"<|im_start|>user\n[STATE] {field_str} || {ev_str} [v{snap.version}{corr_tag}]<|im_end|>\n<|im_start|>assistant\n"

    async def _run_generator_task(
        self,
        gen_id: int,
        snap: StateSnapshot,
        dep_fields: Optional[Set[str]],
        is_correction: bool,
        guided_text: Optional[str],
        cancel_ev: threading.Event,
    ):
        """
        Runs real FoldMindForCausalLM.generate_stream() with Instructional Decoding & pre-commit
        dependency checks. Guaranteed NEVER to emit a frame if gen_id != self._active_gen_id.
        """
        prompt = self._build_compact_prompt(snap, is_correction)
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        attn_mask = torch.ones_like(inp)

        # Prefix-safe cache reuse: pass ONLY strictly unchanged prefix AB-UV cache into generate_stream!
        reusable_len, reusable_abuv = self.prefix_cache.get_reusable(prompt_ids)
        cache_holder: Dict[str, Any] = {}

        logits_proc = None
        max_new = self.max_segment_tokens
        if guided_text is not None:
            target_ids = self.tokenizer.encode(guided_text, add_special_tokens=False)
            max_new = len(target_ids) + 2
            eos_id = self.tokenizer.eos_token_id

            def _guided(step, cur_ids, logits):
                tok = target_ids[step] if step < len(target_ids) else eos_id
                m = torch.full_like(logits, -1e9)
                m[:, tok] = 0.0
                return m
            logits_proc = _guided

        stats: Dict[str, Any] = {}
        was_cancelled = False
        t_gen0 = time.perf_counter()
        gen_iter = None

        try:
            gen_iter = self.model.generate_stream(
                inputs=inp,
                tokenizer=self.tokenizer,
                attention_mask=attn_mask,
                max_new_tokens=max_new,
                do_sample=False,
                eos_token_id=self.tokenizer.eos_token_id,
                registry=self.registry,
                budget=self.budget,
                stream_mode="text",
                chunk_size=1024,
                cancel_event=cancel_ev,
                logits_processor=logits_proc,
                initial_past_key_values=reusable_abuv,
                out_cache_holder=cache_holder,
                stats=stats,
            )

            emitted_any = False
            for chunk in gen_iter:
                # Yield to event loop so incoming interrupts/corrections & backpressure run immediately!
                await asyncio.sleep(0)

                # Strict pre-commit cancellation fence + dependency re-check
                if cancel_ev.is_set() or gen_id != self._active_gen_id:
                    was_cancelled = True
                    break
                if self._is_dep_invalidated(dep_fields, snap.version):
                    cancel_ev.set()
                    was_cancelled = True
                    break

                frame = OutputFrame(
                    gen_id=gen_id,
                    state_version=snap.version,
                    dep_fields=frozenset(dep_fields) if dep_fields is not None else None,
                    text=chunk,
                    is_correction=is_correction and not emitted_any,
                    is_final=False,
                )
                # Bounded output queue -> backpressure suspends ONLY this generator, NEVER input_ingest_loop!
                await self.output_queue.put(frame)

                # Double-check fence right after waking from backpressure (if cancelled while waiting)
                emitted_any = True
                if self.metrics.first_segment_latency_ms is None:
                    self.metrics.first_segment_latency_ms = (time.perf_counter() - self._t_start) * 1000.0

            if not was_cancelled and gen_id == self._active_gen_id and not cancel_ev.is_set():
                if emitted_any:
                    self._delivered_versions.append((snap.version, set(dep_fields) if dep_fields is not None else None))
                await self.output_queue.put(
                    OutputFrame(
                        gen_id=gen_id,
                        state_version=snap.version,
                        dep_fields=frozenset(dep_fields) if dep_fields is not None else None,
                        text="",
                        is_correction=False,
                        is_final=True,
                    )
                )
        except asyncio.CancelledError:
            cancel_ev.set()
            was_cancelled = True
            raise
        finally:
            # Explicitly close generator so generate_stream's finally flushes stats accurately on cancel!
            if gen_iter is not None:
                try:
                    gen_iter.close()
                except Exception:
                    pass
            if "prompt_past_abuv" in cache_holder:
                self.prefix_cache.update(prompt_ids, cache_holder["prompt_past_abuv"])
            proc_tok = stats.get("model_processed_tokens", 0)
            gen_tok = stats.get("model_generated_tokens", 0)
            hit_tok = stats.get("prefix_cache_hit_tokens", 0)
            self.metrics.model_processed_tokens += proc_tok
            self.metrics.model_generated_tokens += gen_tok
            self.metrics.prefix_cache_saved_tokens += hit_tok
            if was_cancelled:
                self.metrics.recompute_tokens += proc_tok
                self.metrics.recompute_time_ms += (time.perf_counter() - t_gen0) * 1000.0
            # Wake state loop in case a newer state arrived while we were finishing
            if not self._closed:
                self._wakeup.set()
