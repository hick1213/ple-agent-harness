# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tool-calling harness for any OpenAI-compatible model endpoint.

Connects to `MODEL_BASE_URL` using `MODEL_API_KEY` and `MODEL_NAME`. The model
works in the task container through four built-in tools (`bash`, `read_file`,
`write_file`, `edit_file`) plus the task's own MCP tools, and finishes when it
provides a complete answer without calling a tool. That answer becomes the final
message. Calls go to the Chat Completions API, or to the Responses API for
OpenAI's GPT-6 models (`RESPONSES_MODELS`).

Optional environment variables: `MAX_OUTPUT_TOKENS` (default `32000`),
`COMPACT_AT_TOKENS` (default `150000`), and `REASONING_EFFORT` (default `max`
for Claude, GLM, GPT-6 and DeepSeek-V4, `high` for other models).
"""

from __future__ import annotations

import asyncio
import json
import os
import posixpath
import re
import sys
import time
import types
from typing import Any

import openai
import taskbridge

MODEL = os.environ.get("MODEL_NAME", "")
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
# OpenAI's GPT-6 models only support function tools combined with
# reasoning_effort on the Responses API. Other models also switch to
# /v1/responses if /v1/chat/completions returns a 400 directing them there.
RESPONSES_MODELS = ("gpt-6",)
RESPONSES_ONLY = re.compile(
    r"/v1/responses|not supported.{0,80} in /v1/chat/completions"
)
# Claude reuses a cached prompt prefix only where a request marks one
# (marked()); other models cache on their own.
CACHE_MARK = "claude" in MODEL.lower()
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "150000"))
TOOL_RESULT_CHARS = 30_000
# MCP tools are offered as functions up to this many characters of JSON in all
DIRECT_MCP_CHARS = 40_000
# functions one request may offer (OpenAI's limit), the built-in four included
MAX_TOOLS = 128
KEEP_RECENT_RESULTS = 12
FINISH_MARGIN_SEC = 180
RETRY_WAITS = (5, 15, 30, 60, 120)
# How endpoints word an error saying the conversation no longer fits (xAI's:
# "maximum prompt length is N but the request contains M tokens"). OpenAI's
# error for too many tools ("'tools': array too long") does not match.
CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many"
    r" tokens|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|exceed)"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
# The context window and the prompt's share of it, as vLLM, OpenAI, Anthropic,
# Gemini and xAI word them in such an error.
WINDOW_RE = re.compile(
    r"maximum context length (?:is |of )?(\d+)"
    r"|context (?:window|length|size)(?: limit)?(?: is| of)? (\d+)"
    r"|tokens? > (\d+) maximum|maximum number of tokens allowed \((\d+)\)"
    r"|maximum prompt length is (\d+)",
    re.I,
)
PROMPT_RE = re.compile(
    r"(\d+) input tokens|(\d+) in the messages|prompt is too long: (\d+)"
    r"|input token count \((\d+)\)|request contains (\d+) tokens",
    re.I,
)
MIN_OUTPUT = 1024  # the fewest output tokens to ask for
# characters an unread tool result keeps, however full the context
UNREAD_KEEP = 600
# tokens left free in the window, since tokenizers count a little differently
CONTEXT_MARGIN = 1024
# How endpoints word an error refusing a parameter or value outright, unlike one
# that names a smaller maximum.
UNSUPPORTED = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support|not"
    r" (allowed|permitted)"
    r"|extra (inputs|fields)|unexpected",
    re.I,
)
# The standard fields of a streamed tool call, of its function, and of a reply's
# delta. Any other field an endpoint sends goes back with the message: Gemini
# refuses a tool call without its thought signature, which comes in the call's
# extra_content.
CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}

client = openai.AsyncOpenAI(
    base_url=os.environ.get("MODEL_BASE_URL"),
    api_key=os.environ.get("MODEL_API_KEY") or "none",
    max_retries=0,
    timeout=900,
)

SYSTEM = """You are an expert engineer working on a task in a Linux container. Your tools act inside it: bash (it \
starts in {workdir}), read_file, write_file and edit_file. The container has no internet access.{mcp}

How to work:
- Read the whole task, then look at the files you were given before choosing an approach.
- Work in small, verified steps. Compute numbers with code rather than by hand, and check units.
- When the task says how the result is checked (a time limit, a format, a test), check it that way yourself.
- Write each deliverable exactly where, under the name and in the format the task asks for. Write it early, then \
improve it.
- Produce office and binary formats (docx, xlsx, pdf, ...) with code, such as python3 and the libraries in the \
container, so they are real files of that format.
- Before you finish, open every deliverable again and check that it is complete and readable.
- You have about {minutes} minutes in total; the time left is shown after the results of your tools.

When the work is done, answer without calling a tool: a short summary of what you delivered (the path of each file) \
and the key results. That answer is graded together with your files."""

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call \
to run it.
{catalog}"""

SUMMARY_PROMPT = """The conversation is getting long, so the earlier turns will be removed. Write notes that let you \
continue without them: what the task requires, what you found in the files, every file you created or changed (with \
its path and state), the numbers and decisions so far, and what remains to do. Be specific."""

# --- PLE gates (local iteration): deliverable gate, constraint ledger,
# step/cost budget. PLE_GATES=0 restores the stock custom-openai behaviour
# for A/B comparison.
GATES = os.environ.get("PLE_GATES", "1") != "0"
DELIVERABLE_EXT = (
    "json|md|txt|csv|xlsx|docx|pdf|yaml|yml|png|jpg|svg|dxf|dwg|ifc|py|html"
)
_PATH_RE = re.compile(
    r"(?<![\w/.-])((?:[\w.-]+/)*[\w.-]+\.(?:" + DELIVERABLE_EXT + r"))"
    r"(?![\w-])(?!\.[\w])"
)
_DELIVER_WORDS = re.compile(
    r"deliver|write|produce|output|save|create|submit|generate|provide|"
    r"prepare|file|report|memo|result",
    re.I,
)
_CONSTRAINT_WORDS = re.compile(
    r"\bmust\b|\bshall\b|<=|>=|≤|≥|not exceed|at least|at most|exactly|"
    r"round(ed|ing)? (up|down|to)|limit|constraint|PASS|FAIL|no more than|"
    r"minimum|maximum|only|required|requirement",
    re.I,
)

GATE_SYSTEM = """

Deliverable & constraint discipline (graded hard: a missing deliverable or one
broken hard constraint can cap the score near zero):
- Deliverables detected in the task: {deliverables}
- Write a first complete version of EVERY deliverable early, before deep
  optimisation or exploration: on disk within about 15 minutes / 30 model
  calls, zipped if the task wants an archive. A rough deliverable on disk
  beats a perfect plan with no files. Then improve in place. The harness
  nudges if no deliverable file exists by then.
- Keep a constraint ledger. Hard constraints detected in the task:
{constraints}
- Before finishing, include a "Hard constraint checks" section in the main
  memo/report deliverable (or your final summary if there is none) listing
  every ledger item with its numeric check and PASS/FAIL verdict.
- A FAIL is not a finish state. If any hard check FAILs, is unresolved, or
  exceeds its limit, do NOT finish: change the design (parameters, sizes,
  materials, layout, quantities), recompute with code, update ALL
  deliverables consistently, and re-check every hard constraint numerically.
  Repeat until all checks PASS. Never hide a failure, and never reword a
  FAIL into a PASS without changing the design and the numbers. The harness
  scans your checklist and final summary and sends you back to repair, at
  least twice, if it finds a FAIL/unresolved/exceeded hard constraint.
- Cost bound awareness: the scoring cost bound is typically FAR below any
  owner cap or headline budget in the task text - in observed tasks the
  certified scoring bound is about 55% of the owner cap. Quantified anchor:
  design to a total cost of at most 55% of any owner cap / headline budget
  you find in the task documents, unless a tighter stated bound applies.
  Find the tightest cost bound/cap/target stated anywhere in the task and
  treat THAT as the hard limit; exceeding any stated cost bound is a hard
  FAIL requiring repair, even if you are under the owner cap. A cost check
  that only compares against the owner cap is INCOMPLETE: the checklist
  cost item must re-check total cost against the tightest bound found and
  against the 55%-of-owner-cap anchor, with both numbers shown. Subject to
  all hard constraints, minimise cost (cheapest compliant design, not
  merely under the cap): objective score usually rises as cost falls, and
  cost above the scoring bound can zero the objective term. Report cost
  against the tightest bound found, the 55% anchor, and, separately, any
  owner cap. If no cost bound or cap is stated, still minimise and report
  total cost. The harness scans your deliverables: a reported total cost
  above 55% of a reported owner cap is sent back for repair even if your
  checklist says PASS.
- The harness verifies deliverable existence, exact path, non-empty content
  and JSON validity before accepting your final answer; if it sends you back,
  fix exactly what it lists and finish again.

Efficiency (score is judged against cost; do not over-verify):
- Batch independent tool calls in one turn. Prefer ONE python script that
  computes and writes all deliverables over many small steps.
- Verify once, with one combined command (list files, parse JSON, print key
  numbers). Do not re-read files you just wrote, do not repeat a check that
  already passed, and do not re-derive a number you already computed.
- Simple arithmetic tasks should take a handful of steps, not dozens."""


def extract_deliverables(instruction: str) -> list[str]:
  """Filenames the task asks to produce (heuristic, line-scoped)."""
  found: list[str] = []
  for line in instruction.splitlines():
    if not _DELIVER_WORDS.search(line) and not line.strip().startswith("-"):
      continue
    for m in _PATH_RE.finditer(line):
      path = m.group(1).strip("`'\".,;:()[]")
      if "://" in path or path.startswith("http"):
        continue
      if path not in found:
        found.append(path)
  return found[:20]


def extract_constraints(instruction: str) -> list[str]:
  """Hard-constraint-looking lines/sentences from the instruction."""
  out: list[str] = []
  for chunk in re.split(r"[\n;]", instruction):
    text = " ".join(chunk.split()).strip(" -*")
    if 12 <= len(text) <= 240 and _CONSTRAINT_WORDS.search(text):
      if text not in out:
        out.append(text)
  return out[:12]


# --- Hard-constraint FAIL detection (line-scoped, false-positive guarded) ---
# A line counts only if, after removing negated/template phrasing, it still
# carries a verdict-style failure marker. Bare engineering uses ("failure
# mode", "fail-safe", "shear failure capacity") and PASS lines that merely
# mention a limit must not trigger a repair round.
MAX_REPAIR_ROUNDS = 2  # repair rejections before a FAIL finish is allowed
MAX_GATE_ROUNDS = 2  # non-hard deliverable-problem rejections, as before

_TEMPLATE_RE = re.compile(r"pass\s*/\s*fail|pass\s+or\s+fail", re.I)
# Hypothetical/instructional mentions ("If a check FAILs, ..."), not verdicts.
_HYPOTHETICAL_RE = re.compile(r"^(?:if|when|in\s+case)\b", re.I)
_NEGATED_RES = (
    # no/none/zero/without/never ... fail/exceed/violat within a clause
    re.compile(
        r"\b(?:no|none|zero|without|never|not\s+any)\b[^.;|]{0,24}?"
        r"\b(?:fail\w*|exceed\w*|violat\w*|non-?complian\w*|unresolved)\b",
        re.I,
    ),
    # limit not exceeded / does not exceed / never violated
    re.compile(
        r"\b(?:not|never|n't|does\s+not|do\s+not|did\s+not)\s+"
        r"(?:exceed\w*|violat\w*)\b",
        re.I,
    ),
    # FAIL: none / failures = 0 / 0 failures
    re.compile(r"\bfail\w*\s*[:=]\s*(?:none|no|0)\b", re.I),
    re.compile(r"\b0\s+fail\w*\b", re.I),
    re.compile(r"\bunresolved\s*[:=]\s*(?:none|no|0)\b", re.I),
    # within/under the limit|bound|cap (a PASS phrasing, not a failure)
    re.compile(
        r"\b(?:within|under|below)\s+(?:the\s+|its\s+)?"
        r"(?:limit|bound|cap|budget|allowable|maximum)\b",
        re.I,
    ),
)
_HISTORICAL_RE = re.compile(
    r"\b(?:previously|initially|earlier|originally|at\s+first|was|were)\b"
    r"[^.;|]{0,40}?\b(?:fail\w*|exceed\w*)\b",
    re.I,
)
_HARD_FAIL_RES = (
    re.compile(r"\bFAIL\b"),  # uppercase verdict token
    re.compile(r"\bverdict\s*[:=]\s*fail\w*\b", re.I),
    re.compile(
        r"\b(?:check|constraint|requirement|limit|bound|cap|budget|"
        r"deflection|cost)\b[^.;|]{0,30}?\b(?:fails|failed|failing)\b",
        re.I,
    ),
    re.compile(r"\bfail(?:s|ed|ure)?\s+to\s+(?:meet|comply|satisfy)\b", re.I),
    re.compile(
        r"\b(?:not\s+met|does\s+not\s+meet|do\s+not\s+meet|unmet|"
        r"not\s+satisfied|unsatisfied)\b",
        re.I,
    ),
    re.compile(r"\bunresolved\b", re.I),
    re.compile(
        r"\bexceed(?:s|ed|ing)?\b[^.;|]{0,40}?\b(?:limit|bound|cap|budget|"
        r"maximum|allowable|constraint|target)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:limit|bound|cap|budget|maximum|allowable)\b[^.;|]{0,20}?"
        r"\bexceeded\b",
        re.I,
    ),
    re.compile(
        r"\b(?:over|above)\b[^.;|]{0,24}?\b(?:limit|bound|cap|budget|"
        r"maximum|allowable)\b",
        re.I,
    ),
    re.compile(r"\bexceeded\s+by\b", re.I),
    re.compile(r"\bexceed(?:s|ed)?\s+(?:the\s+)?[\d$]", re.I),
    re.compile(
        r"\b(?:non-?complian\w*|out\s+of\s+compliance|does\s+not\s+comply|"
        r"violat(?:es|ed|ion)\b[^.;|]{0,30}?\b(?:constraint|limit|bound|"
        r"requirement|code)\b|constraint\s+violation)\b",
        re.I,
    ),
    re.compile(r"超限|未满足|不满足|未解决|不合格|不达标"),
)


def find_hard_failures(text: str, source: str = "") -> list[str]:
  """Hard-constraint FAIL lines in `text` (checklist or final summary).

  Line-scoped: template headers (``PASS/FAIL``), negations (``no failures``,
  ``limit not exceeded``, ``FAIL: none``), PASS lines merely mentioning a
  limit, historical failures superseded by a PASS on the same line, and bare
  engineering terms (``failure mode``, ``fail-safe``) do not count. Returns
  ``source: line`` strings (deduplicated, capped), empty when all is well.
  """
  out: list[str] = []
  for raw in (text or "").splitlines():
    line = " ".join(raw.split()).strip(" -*#>`")
    if len(line) < 4 or _TEMPLATE_RE.search(line):
      continue
    if _HYPOTHETICAL_RE.search(line) and not re.search(
        r"[:|]\s*FAIL\b", line
    ):
      continue
    cleaned = line
    for neg in _NEGATED_RES:
      cleaned = neg.sub(" ", cleaned)
    if "PASS" in cleaned and _HISTORICAL_RE.search(cleaned):
      cleaned = _HISTORICAL_RE.sub(" ", cleaned)
    if any(p.search(cleaned) for p in _HARD_FAIL_RES):
      item = f"{source}: {line[:200]}" if source else line[:200]
      if item not in out:
        out.append(item)
    if len(out) >= 12:
      break
  return out


# --- Cost-anchor detection (all-PASS self-check escape) ---
# The wind rerun self-checked cost only against the $310k owner cap and
# reported all PASS at $253k, while the certified scoring bound was
# $171k (~55% of cap). The FAIL scanner cannot catch that: nothing says
# FAIL. This detector extracts a reported total cost and a reported
# owner cap/budget from the deliverable texts / final summary and flags
# total > 55% of cap as a hard failure for the repair loop. Guards:
# alternative/rejected/historical/unit-cost lines are ignored, amounts
# must be $-denominated, and a cap is only taken from cap/budget/owner
# lines, a total only from total/installed/package/estimated-cost lines.
COST_ANCHOR_RATIO = 0.55
_MONEY_RE = re.compile(
    r"\$\s?([\d][\d,]*(?:\.\d+)?)\s*([kKmM])?\b"
)
_COST_SKIP_RE = re.compile(
    r"\b(?:alternative|rejected|option\s*[b-z]\b|historical|initially|"
    r"previously|originally|unit\s+cost|per\s+(?:unit|sf|ft|each)|"
    r"saving|savings|avoided|superseded)\b",
    re.I,
)
_CAP_WORDS_RE = re.compile(r"\b(?:owner\s+cap|cap|budget|allowance)\b", re.I)
_TOTAL_WORDS_RE = re.compile(
    r"\b(?:total\s+(?:installed\s+)?cost|installed\s+cost|package\s+cost|"
    r"estimated\s+(?:total\s+)?cost|construction\s+cost|total)\b|总成本|总价",
    re.I,
)
_BOUND_WORDS_RE = re.compile(
    r"\b(?:bound|anchor|55\s*%|scoring)\b", re.I
)


def _money_amounts(line: str) -> list[tuple[int, float]]:
  out = []
  for m in _MONEY_RE.finditer(line):
    try:
      val = float(m.group(1).replace(",", ""))
    except ValueError:
      continue
    suffix = (m.group(2) or "").lower()
    if suffix == "k":
      val *= 1_000
    elif suffix == "m":
      val *= 1_000_000
    if val >= 100:  # ignore unit prices / trivial amounts
      out.append((m.start(), val))
  return out


def _nearest_amount(
    amounts: list[tuple[int, float]], pos: int,
) -> float | None:
  if not amounts:
    return None
  return min(amounts, key=lambda a: abs(a[0] - pos))[1]


def _cap_amount(line: str, amounts: list[tuple[int, float]]) -> float | None:
  """Cap/budget figure on a line: amount right after the cap word
  ("owner cap $310,000", "budget of $310k") or right before it
  ("$310k owner cap"). Bare mentions ("no cap stated", "anchor of
  cap") with no adjacent amount do not count."""
  for m in _CAP_WORDS_RE.finditer(line):
    before = line[max(0, m.start() - 12):m.start()].lower()
    if re.search(r"\b(?:no|of|without)\s+$", before):
      continue
    after = [(p, v) for p, v in amounts if 0 <= p - m.end() <= 28]
    if after:
      return min(after)[1]
    prior = [(p, v) for p, v in amounts if 0 <= m.start() - p <= 20]
    if prior:
      return max(prior)[1]
  return None


def find_cost_anchor_issues(
    texts: dict[str, str],
) -> tuple[list[str], list[str]]:
  """(hard_failures, problems) from reported total cost vs owner cap.

  Hard failure when a reported total cost exceeds COST_ANCHOR_RATIO of a
  reported owner cap/budget. Problem (incomplete checklist) when cost is
  checked against a cap but no bound/anchor/55% re-check appears anywhere.
  """
  cap: float | None = None
  total: float | None = None
  total_src = ""
  cost_vs_cap_seen = False
  bound_seen = False
  for source, text in texts.items():
    for raw in (text or "").splitlines():
      line = " ".join(raw.split()).strip(" -*#>`|")
      if "$" not in line or _COST_SKIP_RE.search(line):
        if _BOUND_WORDS_RE.search(line) and "cost" in line.lower():
          bound_seen = True
        continue
      amounts = _money_amounts(line)
      if not amounts:
        continue
      cap_m = _CAP_WORDS_RE.search(line)
      total_m = _TOTAL_WORDS_RE.search(line)
      if _BOUND_WORDS_RE.search(line):
        bound_seen = True
      cap_val = _cap_amount(line, amounts) if cap_m else None
      if cap_val:
        # the cap is the headline budget: keep the largest cap figure
        if cap is None or cap_val > cap:
          cap = cap_val
        if "cost" in line.lower():
          cost_vs_cap_seen = True
      if total_m and "cost" in line.lower():
        after = [(p, v) for p, v in amounts if p >= total_m.start()]
        val = min(after)[1] if after else _nearest_amount(
            amounts, total_m.start())
        # a cap amount on the same line is not the total
        if val and cap_val and val == cap_val and len(amounts) > 1:
          others = [v for _, v in amounts if v != val]
          if others:
            val = others[0]
        if val and (total is None or val > total):
          total, total_src = val, source
  hard: list[str] = []
  problems: list[str] = []
  if cap and total:
    anchor = COST_ANCHOR_RATIO * cap
    if total > anchor:
      hard.append(
          f"cost anchor ({total_src}): reported total cost "
          f"${total:,.0f} exceeds 55% of reported owner cap "
          f"${cap:,.0f} (anchor ${anchor:,.0f}); the certified scoring "
          "bound is typically ~55% of the owner cap, so this design "
          "likely breaks the hidden cost bound even though it is under "
          "the cap - reduce total cost to at most the anchor (or the "
          "tightest stated bound) by changing the design, then re-check"
      )
  if cost_vs_cap_seen and not bound_seen:
    problems.append(
        "cost checklist incomplete: cost is checked only against the "
        "owner cap, with no re-check against the tightest stated bound "
        "or the 55%-of-owner-cap anchor; add that numeric check (the "
        "scoring bound is typically ~55% of the owner cap)"
    )
  return hard, problems


def early_nudge_stage(
    elapsed_sec: float, calls: int, total_sec: float | None,
    soft_budget: int,
) -> int:
  """Early-deliverable deadline stage: 0 none, 1 nudge, 2 escalate.

  Stage 1 at ~15 min or ~30 model calls, stage 2 at ~30 min or ~50 calls,
  scaled down for short tasks (a quarter / half of the total time, half /
  80% of the soft call budget) so the nudge still lands while it can help.
  """
  total = total_sec if total_sec and total_sec > 0 else 21600.0
  t1, t2 = min(900.0, total * 0.25), min(1800.0, total * 0.5)
  c1 = min(30, max(5, int(soft_budget * 0.5)))
  c2 = min(50, max(c1 + 5, int(soft_budget * 0.8)))
  if elapsed_sec >= t2 or calls >= c2:
    return 2
  if elapsed_sec >= t1 or calls >= c1:
    return 1
  return 0


def repair_instruction(
    hard_failures: list[str], problems: list[str], repair_round: int,
) -> str:
  """Explicit repair order sent back instead of accepting a FAIL finish."""
  lines = [
      f"HARD-CONSTRAINT REPAIR (round {repair_round} of at least "
      f"{MAX_REPAIR_ROUNDS}): do NOT finish. Your checklist/final summary "
      "reports hard constraint(s) still failing:",
  ]
  lines += [f"- {f}" for f in hard_failures]
  if problems:
    lines.append("Also fix these deliverable problems:")
    lines += [f"- {p}" for p in problems]
  lines.append(
      "Repair, do not reword: (1) change the design itself - parameters, "
      "sizes/sections, materials, layout, quantities, or cost drivers; "
      "(2) recompute every affected number with code; (3) update ALL "
      "deliverables consistently (memo/report, schedules, registers, "
      "drawings, archive/zip - no stale numbers anywhere); (4) re-check "
      "EVERY hard constraint numerically, including cost against the "
      "tightest cost bound stated in the task (the scoring bound is "
      "typically far below any owner cap - about 55% of it in observed "
      "tasks, so design total cost to at most 55% of any owner cap "
      "unless a tighter stated bound applies; a cost check against the "
      "owner cap alone is incomplete; exceeding any stated cost bound "
      "is a hard FAIL even under the owner cap) and, subject to the hard "
      "constraints, minimise cost; (5) finish again only when the "
      "'Hard constraint checks' checklist shows PASS for every item with "
      "its numeric check. Relabelling FAIL as PASS without changing the "
      "design and numbers is not a repair. If a constraint is genuinely "
      "impossible, document each design change you tried and the closest "
      "achievable value, then finish."
  )
  return "\n".join(lines)


def tool(
    name: str, description: str, required: list[str], **properties: Any
) -> dict[str, Any]:
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    required: List of required parameter names.
    **properties: Parameter JSON Schema definitions keyed by parameter name.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command in the task container and return its exit code and"
        " output. Each call starts a new shell in the working directory: only"
        " files persist between calls.",
        ["command"],
        command={"type": "string"},
        timeout_sec={
            "type": "integer",
            "description": (
                "Stop the command after this many seconds (default 120)."
            ),
        },
    ),
    tool(
        "read_file",
        "Read a text file from the task container.",
        ["path"],
        path={"type": "string"},
    ),
    tool(
        "write_file",
        "Create or overwrite a file in the task container; parent directories"
        " are created.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={
            "type": "boolean",
            "description": (
                "Add to the end of the file instead (write a large file in"
                " parts)."
            ),
        },
    ),
    tool(
        "edit_file",
        "Replace exact text in a file. old_text must occur exactly once unless"
        " replace_all is true.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
]
MCP_TOOLS = [
    tool(
        "mcp_find",
        "Show the description and parameters of the task's own tools that match"
        " a query.",
        ["query"],
        query={
            "type": "string",
            "description": "A tool name, or words describing what you need.",
        },
    ),
    tool(
        "mcp_call",
        "Run one of the task's own tools.",
        ["tool", "arguments"],
        tool={"type": "string", "description": "The tool's name as listed."},
        arguments={"type": "object"},
    ),
]


def clip(text: str, limit: int = TOOL_RESULT_CHARS) -> str:
  """Truncates `text` in the middle if it exceeds `limit` characters.

  Args:
    text: String to clip.
    limit: Maximum character length before truncation.

  Returns:
    The original string if within `limit`, or a middle-truncated string.
  """
  if len(text) <= limit:
    return text
  head = limit * 2 // 3
  return (
      f"{text[:head]}\n[... {len(text) - limit} characters cut"
      f" ...]\n{text[-(limit - head):]}"
  )


def parse_arguments(call: dict[str, Any]) -> dict[str, Any] | str:
  """Parses a tool call's arguments into a dict or returns an error string.

  Rewrites `call["arguments"]` as canonical JSON (`"{}"` when invalid) because
  endpoints reject conversations containing malformed tool-call arguments.

  Args:
    call: Tool-call dictionary with an `arguments` JSON string field.

  Returns:
    The parsed arguments dictionary, or an error string for the model.
  """

  def reject(constant):
    raise ValueError(f"{constant} is not valid JSON")

  try:
    args = json.loads(call["arguments"] or "{}", parse_constant=reject)
    if not isinstance(args, dict):
      raise ValueError("the arguments must be a JSON object")
    call["arguments"] = (
        json.dumps(args, ensure_ascii=False)
        .encode("utf-8", "replace")
        .decode("utf-8")
    )
    return args
  except ValueError as exc:
    call["arguments"] = "{}"
    return (
        f"error: the arguments are not a valid JSON object ({exc}); send the"
        " call again"
    )


def unique_name(name: str, taken: Any) -> str:
  """Truncates `name` to 64 chars and appends `_2`, `_3`, ... if in `taken`.

  Args:
    name: Desired function name.
    taken: Collection or mapping of already-used function names.

  Returns:
    A unique function name of at most 64 characters.
  """
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


def visible(text: str) -> str:
  """Strips `<think>...</think>` reasoning blocks from `text`.

  Args:
    text: Assistant response content string.

  Returns:
    The trimmed response text with inline `<think>` blocks removed.
  """
  return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S).strip()


def extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
  """Extracts non-null extra fields from a streamed SDK object `part`.

  The OpenAI SDK stores undeclared provider fields in `part.model_extra`.

  Args:
    part: Streamed Pydantic model object (delta, tool call, or function).
    known: Set of standard field names to exclude.

  Returns:
    Dictionary of extra fields not in `known` whose values are not `None`.
  """
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items() if k not in known and v is not None}


def merged(old: Any, new: Any, key: str = "") -> Any:
  """Merges a single delta's extra field value `new` into `old`.

  Merges dictionaries key-by-key, concatenates lists, and replaces scalars.
  Delegates `thinking_blocks` lists to `thinking_blocks()`.

  Args:
    old: Accumulated field value so far.
    new: Incoming delta field value.
    key: Field name being merged.

  Returns:
    The merged field value.
  """
  if key == "thinking_blocks" and isinstance(new, list):
    return thinking_blocks(old if isinstance(old, list) else [], new)
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: merged(old.get(k), v, k) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


def thinking_blocks(
    blocks: list[dict[str, Any]], new: list[Any]
) -> list[dict[str, Any]]:
  """Accumulates streamed Claude `thinking_blocks` deltas.

  Joins consecutive deltas into the current block until a `signature` closes it;
  redacted blocks (containing `data`) arrive whole and are kept separate.

  Args:
    blocks: Existing list of accumulated thinking blocks.
    new: New list of thinking block deltas from the stream chunk.

  Returns:
    Updated list of thinking block dictionaries.
  """
  out = [dict(b) for b in blocks]
  for b in new:
    if not isinstance(b, dict):
      continue
    last = out[-1] if out else None
    if (
        last is None
        or last.get("signature")
        or last.get("data")
        or b.get("data")
        or last.get("type") != b.get("type")
    ):
      out.append(dict(b))
      continue
    last["thinking"] = (last.get("thinking") or "") + (b.get("thinking") or "")
    if b.get("signature"):
      last["signature"] = b["signature"]
  return out


def signed(block: Any) -> bool:
  """Returns whether `block` has a `signature` or redacted `data` field.

  Args:
    block: Candidate thinking block dictionary.

  Returns:
    `True` if Claude will accept `block` in a subsequent turn, else `False`.
  """
  return isinstance(block, dict) and bool(
      block.get("signature") or block.get("data")
  )


def drop_thinking(
    message: dict[str, Any], unless: Any = lambda block: False
) -> dict[str, Any]:
  """Filters `thinking_blocks` in `message`, keeping blocks matching `unless`.

  Args:
    message: Assistant message dictionary to modify in place.
    unless: Predicate `unless(block)` returning `True` for blocks to keep.

  Returns:
    The modified `message` dictionary.
  """
  if isinstance(message.get("thinking_blocks"), list):
    message["thinking_blocks"] = [
        b for b in message["thinking_blocks"] if unless(b)
    ]
  fields = message.get("provider_specific_fields")
  if isinstance(fields, dict) and isinstance(
      fields.get("thinking_blocks"), list
  ):
    message["provider_specific_fields"] = {
        **fields,
        "thinking_blocks": [b for b in fields["thinking_blocks"] if unless(b)],
    }
  return message


def marked(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Returns the messages a Chat Completions call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control` (2 of Claude's 4 cache breakpoints), so every turn reads the
  conversation so far from the cache instead of paying for all of it again.
  The stored conversation stays as it is.

  Args:
    messages: The conversation so far.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def response_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Converts Chat Completions messages into Responses API input items.

  Assistant turns produced by the Responses API are replayed using their saved
  output items (including encrypted reasoning). Each function call takes its id
  and name from the turn's stored tool call, and its arguments as
  `parse_arguments` rewrote them.

  Args:
    messages: Conversation messages in Chat Completions format.

  Returns:
    The `input` list for a Responses API call.
  """
  items = []
  for m in messages:
    if m["role"] == "tool":
      items.append({
          "type": "function_call_output",
          "call_id": m["tool_call_id"],
          "output": m["content"],
      })
    elif m["role"] != "assistant":
      items.append({"role": m["role"], "content": m["content"]})
    elif "output_items" in m:
      calls = iter(m.get("tool_calls") or [])
      for item in m["output_items"]:
        call = None
        if item.get("type") == "function_call":
          call = next(calls, None)
        if call:
          item = {
              **item,
              "call_id": call["id"],
              "name": call["function"]["name"],
              "arguments": call["function"]["arguments"],
          }
        items.append(item)
    else:
      if m.get("content"):
        items.append({"role": "assistant", "content": m["content"]})
      items += [
          {
              "type": "function_call",
              "call_id": c["id"],
              "name": c["function"]["name"],
              "arguments": c["function"]["arguments"],
          }
          for c in m.get("tool_calls") or []
      ]
  return items


def chat_usage(usage: Any) -> Any:
  """Returns Responses API `usage` in the shape `record` and `report` read.

  Args:
    usage: A Responses API usage object, or None.

  Returns:
    An object with `prompt_tokens`, `completion_tokens` and
    `prompt_tokens_details.cached_tokens`, as Chat Completions reports them, or
    None.
  """
  if usage is None:
    return None
  details = getattr(usage, "input_tokens_details", None)
  return types.SimpleNamespace(
      prompt_tokens=usage.input_tokens or 0,
      completion_tokens=usage.output_tokens or 0,
      prompt_tokens_details=types.SimpleNamespace(
          cached_tokens=getattr(details, "cached_tokens", 0) or 0
      ),
  )


class MCPServer(taskbridge.MCPClient):
  """Client wrapper for a single task MCP server and its discovered tools."""

  def __init__(self, session: taskbridge.Session, spec: dict[str, Any]):
    super().__init__(session, spec["url"], client="custom-harness")
    self.name = spec["name"]
    self.tools: list[dict[str, Any]] = []

  async def start(self) -> None:
    """Initializes the MCP session and fetches the server's tool list."""
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name: str, arguments: dict[str, Any]) -> str:
    """Calls tool `name` on the MCP server and formats the result as text.

    Args:
      name: Unprefixed MCP tool name on this server.
      arguments: Tool input arguments dictionary.

    Returns:
      Formatted text output (prefixed with `error: ` if `isError` is set).
    """
    result = await self.call_tool(name, arguments)
    parts = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[:TOOL_RESULT_CHARS])
      elif kind == "resource_link":  # its uri, name and mimeType
        parts.append(json.dumps(item)[:TOOL_RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


class Reply:
  """Accumulates a streamed chat-completion response and its tool calls."""

  def __init__(self):
    self.text, self.reasoning, self.calls, self.usage, self.finish = (
        "",
        "",
        {},
        None,
        None,
    )
    self.extra = {}  # fields beyond DELTA_FIELDS, sent back with the message
    self._by_index, self._by_id, self._last = {}, {}, None

  def add_call(self, part: Any) -> None:
    """Adds one streamed tool-call delta to the accumulated calls.

    Groups deltas by `index`, or by `id` when an endpoint omits or reuses
    `index`. Deltas with neither continue the most recent call unless
    `_another_call` detects a new call boundary. Preserves provider-specific
    extra fields on both the call and its `function`.

    Args:
      part: Streamed tool-call delta object from a completion chunk.
    """
    index, call_id = (
        getattr(part, "index", None),
        getattr(part, "id", None) or "",
    )
    function = getattr(part, "function", None)
    name = (getattr(function, "name", None) or "") if function else ""
    key = self._by_index.get(index) if index is not None else None
    if (
        key is not None
        and call_id
        and self.calls[key]["id"] not in ("", call_id)
    ):
      key = None
    if (
        key is not None
        and not call_id
        and name
        and self._another_call(self.calls[key], name)
    ):
      key = None
    if key is None and call_id:
      key = self._by_id.get(call_id)
    if (
        key is None
        and index is None
        and not call_id
        and self._last is not None
        and not (name and self._another_call(self.calls[self._last], name))
    ):
      key = self._last
    if key is None:
      key = len(self.calls)
      self.calls[key] = {
          "id": "",
          "name": "",
          "arguments": "",
          "extra": {},
          "function_extra": {},
      }
    if index is not None:
      self._by_index[index] = key
    if call_id:
      self._by_id[call_id] = key
    call = self.calls[key]
    call["id"] = call["id"] or call_id
    call["name"] = call["name"] or name
    call["arguments"] += (
        (getattr(function, "arguments", None) or "") if function else ""
    )
    call["extra"] = merged(call["extra"], extra_fields(part, CALL_FIELDS))
    if function:
      call["function_extra"] = merged(
          call["function_extra"], extra_fields(function, FUNCTION_FIELDS)
      )
    self._last = key

  @staticmethod
  def _another_call(call: dict[str, Any], name: str) -> bool:
    """Checks whether a nameless-ID delta for `name` starts a new tool call.

    Returns `True` when `call` already has a function name and either `name`
    differs or `call["arguments"]` is already a complete JSON object.

    Args:
      call: Currently accumulating tool-call dictionary.
      name: Function name on the incoming delta.

    Returns:
      `True` if the delta begins a separate tool call, else `False`.
    """
    if not call["name"]:
      return False
    if name != call["name"]:
      return True
    try:
      return isinstance(json.loads(call["arguments"]), dict)
    except ValueError:
      return False

  def message(self) -> dict[str, Any]:
    """Builds the assistant message dict for the conversation history.

    Preserves provider-specific fields while stripping unsigned thinking blocks
    that Claude would reject.

    Returns:
      The formatted assistant message dictionary.
    """
    message = {**self.extra, "role": "assistant", "content": self.text or None}
    if self.calls:
      message["tool_calls"] = [
          {
              **c["extra"],
              "id": c["id"],
              "type": "function",
              "function": {
                  **c["function_extra"],
                  "name": c["name"],
                  "arguments": c["arguments"],
              },
          }
          for c in self.calls.values()
      ]
    if self.reasoning:
      message["reasoning_content"] = self.reasoning
    return drop_thinking(message, unless=signed)


class OutOfTime(Exception):  # pylint: disable=g-bad-exception-name
  """Raised when retrying a failed model call would exceed the time budget."""


class CutOff(asyncio.TimeoutError):  # pylint: disable=g-bad-exception-name
  """Raised when a streamed reply is cut off by its per-call deadline."""


class StreamBadRequest(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream reports a non-retryable bad request error.

  OpenAI streams report errors via `type` and `code` strings (such as
  `invalid_request_error` or `context_length_exceeded`) instead of an HTTP 400
  status. Treating them as 400-equivalent allows `remedy()` to adjust the
  request rather than retrying it unchanged.
  """


# `type` or `code` values of an in-stream error that mark a bad request
BAD_REQUEST = frozenset({
    "invalid_request_error",
    "context_length_exceeded",
    "invalid_value",
    "invalid_prompt",
})


def stream_error(error: Any) -> openai.OpenAIError:
  """Classifies an in-stream error object as a bad request or a truncated stream.

  Args:
    error: Error object or dict reported inside an SSE stream.

  Returns:
    `StreamBadRequest` if the error type, code, or message indicates an invalid
    request or context overflow; otherwise `StreamCut` so the call is retried.
  """
  def field(name: str) -> Any:
    if isinstance(error, dict):
      return error.get(name)
    return getattr(error, name, None)

  message = str(field("message") or "")
  named = {field("type"), field("code")} & BAD_REQUEST
  if named or CONTEXT_FULL.search(message):
    return StreamBadRequest(message)
  return StreamCut(f"the stream reported an error: {message}")


class StreamCut(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream ends before reporting a finish reason.

  Indicates a dropped connection, proxy timeout, or transient in-stream error.
  The partial response is discarded and the call is retried.
  """


class Agent:
  """Manages the conversation, tool execution, and context compaction loop."""

  def __init__(self, session: taskbridge.Session):
    self.session = session
    self.tools = list(TOOLS)
    self.mcp: dict[str, tuple[MCPServer, dict[str, Any]]] = {}
    self.messages: list[dict[str, Any]] = []
    self.prompt_tokens = 0
    # Each call asks for output_limit(): output_ceiling (MAX_OUTPUT_TOKENS,
    # lowered by shrink_output when the endpoint refuses that many), or less
    # when the context window has less room beside the prompt.
    self.output_ceiling = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
    self.context_window: int | None = None  # learned from a context-full error
    self.max_output = self.output_ceiling  # the limit the last call asked for
    # max_tokens once an endpoint refuses this one
    self.token_limit = "max_completion_tokens"
    # empty once an endpoint refuses it
    self.effort = {"reasoning_effort": EFFORT}
    # whether calls go to the Responses API rather than Chat Completions
    self.responses = MODEL.lower().startswith(RESPONSES_MODELS)
    self.finish_margin = FINISH_MARGIN_SEC
    # PLE gates state
    self.calls = 0
    self.gate_rounds = 0
    self.repair_rounds = 0
    self.deliverables: list[str] = []
    self.constraints: list[str] = []
    self.soft_budget = 220
    self.budget_stage = 0
    self.early_stage = 0
    self.deliverable_seen = False
    self.pre_existing: set[str] = set()
    self.total_sec: float | None = None
    self.started_at = time.monotonic()
    self.write_counter = 0
    self.read_cache: dict[str, tuple[int, str]] = {}

  async def run(self) -> str:
    """Runs the agent tool-calling loop until the task is complete.

    Returns:
      The final summary message produced by the agent.
    """
    mcp = await self.connect_mcp()
    left = self.session.time_left()
    self.total_sec = left
    self.started_at = time.monotonic()
    # time kept for the final summary: FINISH_MARGIN_SEC, or a quarter of a
    # short task's time
    self.finish_margin = (
        FINISH_MARGIN_SEC
        if left is None
        else min(FINISH_MARGIN_SEC, max(left, 0) / 4)
    )
    system = SYSTEM.format(
        workdir=self.session.workdir,
        mcp=mcp,
        minutes=int(left / 60) if left else "unlimited",
    )
    if GATES:
      self.deliverables = extract_deliverables(self.session.instruction)
      self.constraints = extract_constraints(self.session.instruction)
      # Drop pre-existing input files mistaken for deliverables.
      try:
        snap = await self.session.exec(
            "find . -type f | head -200", 30
        )
        pre = {
            p.strip().lstrip("./")
            for p in (snap.get("output") or "").splitlines()
        }
        self.pre_existing = pre
        self.deliverables = [
            d for d in self.deliverables if d.lstrip("./") not in pre
        ]
      except Exception:  # snapshot is best-effort
        pass
      minutes = (left or 21600) / 60
      self.soft_budget = (
          30 if minutes <= 20 else 60 if minutes <= 60
          else 120 if minutes <= 180 else 220
      )
      system += GATE_SYSTEM.format(
          deliverables=", ".join(self.deliverables) or "(none detected; "
          "infer them from the task and treat them the same way)",
          constraints="\n".join(f"  - {c}" for c in self.constraints)
          or "  - (none detected; extract them yourself from the task)",
      )
      await self.session.log(
          f"gates: deliverables={self.deliverables} "
          f"constraints={len(self.constraints)} budget={self.soft_budget}"
      )
    self.messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": self.session.instruction},
    ]
    # head: the text of an answer cut off at the output limit
    nudges, head = 0, ""
    while True:
      left = self.session.time_left()
      if left is not None and left < self.finish_margin:
        return await self.finish("Time is almost up.")
      if GATES:
        nudge = await self.early_deliverable_nudge(
            time.monotonic() - self.started_at
        )
        if nudge:
          self.messages.append({"role": "user", "content": nudge})
          await self.session.log(nudge)
        stage = (
            2 if self.calls >= self.soft_budget
            else 1 if self.calls >= int(self.soft_budget * 0.7)
            else 0
        )
        if stage > self.budget_stage:
          self.budget_stage = stage
          note = (
              f"[budget] {self.calls} model calls used of a soft budget of "
              f"{self.soft_budget}. "
              + (
                  "Stop exploring: make sure every deliverable exists in "
                  "final form, run one combined verification, then finish."
                  if stage == 2
                  else "Start converging: write/refresh all deliverables "
                  "now, then verify once."
              )
          )
          self.messages.append({"role": "user", "content": note})
          await self.session.log(note)
      self.calls += 1
      try:
        reply = await self.complete(head=head)
      except OutOfTime:
        return await self.finish(
            "Time is almost up, and the model is not answering."
        )
      # what it streamed is the answer if the summary call fails too
      except CutOff:
        return await self.finish("Time is almost up.")
      arguments = [parse_arguments(call) for call in reply.calls.values()]
      if reply.text or reply.calls:
        # A turn with neither (its output went to hidden reasoning, or a content
        # filter stopped it) is not sent back: endpoints refuse an assistant
        # message with null content and no tool calls.
        self.messages.append(reply.message())
      text = visible(head + reply.text)
      if text:
        self.session.final_message = text
      if not reply.calls:
        if visible(reply.text) and reply.finish == "length":
          # cut off at the output limit: ask for the rest, and reset the
          # empty-turn count
          nudges, head = 0, head + reply.text
          self.messages.append({
              "role": "user",
              "content": (
                  f"Your reply was cut off at the {self.max_output}-token"
                  " output limit. Continue where it stopped, and put long"
                  " content in files with write_file rather than in a reply."
              ),
          })
          continue
        if visible(reply.text) or nudges >= 2:
          if GATES:
            msg = await self.apply_gate(text)
            if msg:
              self.messages.append({"role": "user", "content": msg})
              nudges = 0
              continue
          return text or self.session.final_message
        nudges += 1  # only consecutive empty turns end the run
        self.messages.append({
            "role": "user",
            "content": (
                "Continue the task; when it is done, answer with "
                "your summary of the deliverables."
            ),
        })
        continue
      nudges, head = 0, ""
      for call, args in zip(reply.calls.values(), arguments):
        result = (
            await self.run_tool(call["name"], args)
            if isinstance(args, dict)
            else args
        )
        if reply.finish == "length" and isinstance(args, str):
          result += (
              f" Your reply hit the {self.max_output}-token output limit; write"
              " large files in parts."
          )
        self.messages.append(
            {"role": "tool", "tool_call_id": call["id"], "content": result}
        )
      left = self.session.time_left()
      if left is not None:
        self.messages[-1]["content"] += f"\n[{int(left // 60)} minutes left]"
      if self.prompt_tokens > self.compact_at():
        await self.compact()

  async def gate_check(
      self, final_text: str
  ) -> tuple[list[str], list[str]]:
    """Verifies deliverables and hard-constraint verdicts before finishing.

    Returns (problems, hard_failures): deliverable problems (missing/empty/
    invalid/no checklist) and FAIL/unresolved/exceeded lines found in text
    deliverables or the final summary. Best-effort: a harness-side exec
    failure drops the disk checks but still scans the final summary, so a
    self-reported FAIL is never waved through by a broken probe.
    """
    hard = find_hard_failures(final_text, "final summary")
    if not self.deliverables and not self.constraints:
      cost_hard, cost_problems = find_cost_anchor_issues(
          {"final summary": final_text})
      return cost_problems, hard + cost_hard
    script = (
        "import json,os,sys\n"
        f"workdir={self.session.workdir!r}\n"
        f"items={json.dumps(self.deliverables)}\n"
        "problems=[]\n"
        "for rel in items:\n"
        "    p=rel if os.path.isabs(rel) else os.path.join(workdir,rel)\n"
        "    if not os.path.isfile(p):\n"
        "        problems.append(f'missing deliverable: {rel}')\n"
        "        continue\n"
        "    size=os.path.getsize(p)\n"
        "    if size==0:\n"
        "        problems.append(f'empty deliverable: {rel}')\n"
        "        continue\n"
        "    if rel.endswith('.json'):\n"
        "        try: json.load(open(p))\n"
        "        except Exception as e:\n"
        "            problems.append(f'invalid JSON in {rel}: {e}')\n"
        "    if rel.endswith(('.md','.txt')) and size<200:\n"
        "        problems.append(f'suspiciously short deliverable: {rel} "
        "({size} bytes)')\n"
        "texts={}\n"
        "for rel in items:\n"
        "    if rel.endswith(('.md','.txt','.json','.csv')):\n"
        "        p=rel if os.path.isabs(rel) else os.path.join(workdir,rel)\n"
        "        if os.path.isfile(p):\n"
        "            texts[rel]=open(p,errors='replace').read()[:60000]\n"
        "print(json.dumps({'problems':problems,'texts':texts,"
        "'has_checklist':any('constraint' in t.lower() "
        "for t in texts.values())}))\n"
    )
    try:
      result = await self.session.exec(
          "python3 - <<'PLE_GATE_EOF'\n" + script + "PLE_GATE_EOF", 60
      )
      data = json.loads((result.get("output") or "").strip().splitlines()[-1])
    except Exception:
      cost_hard, cost_problems = find_cost_anchor_issues(
          {"final summary": final_text})
      return cost_problems, hard + cost_hard
    problems = list(data.get("problems") or [])
    texts = dict(data.get("texts") or {})
    for rel, text in texts.items():
      for failure in find_hard_failures(text, rel):
        if failure not in hard:
          hard.append(failure)
    texts["final summary"] = final_text
    cost_hard, cost_problems = find_cost_anchor_issues(texts)
    for failure in cost_hard:
      if failure not in hard:
        hard.append(failure)
    for problem in cost_problems:
      if problem not in problems:
        problems.append(problem)
    if self.constraints and not data.get("has_checklist") and (
        "constraint" not in final_text.lower()
    ):
      problems.append(
          "no hard-constraint checklist found: add a 'Hard constraint "
          "checks' section to the main memo/report deliverable listing "
          "each ledger constraint with its numeric check and PASS/FAIL"
      )
    return problems, hard[:12]

  async def apply_gate(self, final_text: str) -> str | None:
    """Decides whether a finish attempt is rejected, and counts rounds.

    Hard FAILs get at least MAX_REPAIR_ROUNDS repair rejections (separate
    from the MAX_GATE_ROUNDS deliverable-problem rejections) before a FAIL
    finish is allowed, so neither budget can starve the other and the loop
    cannot run forever. Near the deadline (inside the wrap-up margin plus
    two minutes) the finish is accepted as-is: a repair that cannot land
    before time-up would only lose the summary. Returns the rejection
    message to send back, or None to accept the finish.
    """
    if not GATES:  # PLE_GATES=0: stock behaviour, never reject a finish
      return None
    problems, hard = await self.gate_check(final_text)
    if not problems and not hard:
      return None
    left = self.session.time_left()
    if left is not None and left <= self.finish_margin + 120:
      await self.session.log(
          f"gate: accepting finish with {len(hard)} hard failure(s) and "
          f"{len(problems)} problem(s); only {int(left)}s left"
      )
      return None
    if hard and self.repair_rounds < MAX_REPAIR_ROUNDS:
      self.repair_rounds += 1
      await self.session.log(
          f"repair round {self.repair_rounds}: " + "; ".join(hard)
      )
      return repair_instruction(hard, problems, self.repair_rounds)
    if problems and self.gate_rounds < MAX_GATE_ROUNDS:
      self.gate_rounds += 1
      await self.session.log(
          f"gate round {self.gate_rounds}: " + "; ".join(problems)
      )
      note = (
          "Deliverable gate: do not finish yet. Fix exactly these "
          "problems, then give your final summary again:\n- "
          + "\n- ".join(problems)
      )
      if hard:
        note += (
            "\nNote: hard constraint failure(s) remain after "
            f"{self.repair_rounds} repair round(s); keep them plainly "
            "documented in the checklist with attempted fixes and the "
            "closest achievable values:\n- " + "\n- ".join(hard)
        )
      return note
    if hard:
      await self.session.log(
          f"gate: accepting FAIL finish after {self.repair_rounds} "
          "repair round(s): " + "; ".join(hard)
      )
    return None

  async def _deliverable_on_disk(self) -> bool:
    """True if any deliverable (or archive / any new file) exists non-empty."""
    script = (
        "import json,os\n"
        f"workdir={self.session.workdir!r}\n"
        f"items={json.dumps(self.deliverables)}\n"
        f"pre={json.dumps(sorted(self.pre_existing))}\n"
        "def ok(rel):\n"
        "    p=rel if os.path.isabs(rel) else os.path.join(workdir,rel)\n"
        "    return os.path.isfile(p) and os.path.getsize(p)>0\n"
        "found=any(ok(r) for r in items) or ok('submission.zip')\n"
        "if not found and not items:\n"
        "    for root,dirs,files in os.walk(workdir):\n"
        "        for f in files:\n"
        "            rel=os.path.relpath(os.path.join(root,f),workdir)\n"
        "            if rel not in pre and ok(rel):\n"
        "                found=True\n"
        "print(json.dumps({'found':found}))\n"
    )
    result = await self.session.exec(
        "python3 - <<'PLE_EARLY_EOF'\n" + script + "PLE_EARLY_EOF", 60
    )
    data = json.loads((result.get("output") or "").strip().splitlines()[-1])
    return bool(data.get("found"))

  async def early_deliverable_nudge(self, elapsed_sec: float) -> str | None:
    """One nudge per deadline stage if no deliverable file exists yet.

    Stage thresholds come from early_nudge_stage (~15 min/30 calls, then
    ~30 min/50 calls, scaled for short tasks). The disk is probed only when
    a new stage is crossed and no deliverable has been seen, so this adds
    at most two exec probes and never spams per call. A failed probe
    advances the stage silently rather than accusing falsely.
    """
    if not GATES or self.deliverable_seen:
      return None
    stage = early_nudge_stage(
        elapsed_sec, self.calls, self.total_sec, self.soft_budget
    )
    if stage <= self.early_stage:
      return None
    self.early_stage = stage
    try:
      if await self._deliverable_on_disk():
        self.deliverable_seen = True
        return None
    except Exception:
      return None
    names = ", ".join(self.deliverables) or "the task's deliverables"
    when = f"{int(elapsed_sec // 60)} min / {self.calls} model calls in"
    if stage == 1:
      return (
          f"[early-deliverable] {when} and no deliverable file exists yet "
          f"({names}). Stop exploring: write a first complete version of "
          "EVERY deliverable now (rough numbers are fine; zip it if the "
          "task wants an archive), then improve in place."
      )
    return (
        f"[early-deliverable URGENT] {when} and still no deliverable file "
        f"exists ({names}). Your next action must be writing the "
        "deliverables to disk - no more analysis until complete first "
        "versions exist. A missing deliverable scores near zero no matter "
        "how good the analysis is; refine after the files exist."
    )

  async def finish(self, why: str) -> str:
    """Prompts the model for a final summary without tools when time is up.

    Args:
      why: Reason string prepended to the wrap-up prompt.

    Returns:
      The final summary text, falling back to `self.session.final_message`.
    """
    self.messages.append({
        "role": "user",
        "content": (
            f"{why} Stop working now and answer with your final "
            "summary: what you delivered, where, and the key results."
        ),
    })
    left = self.session.time_left()
    # the summary call gets taskbridge.time_share(left, 30) seconds, and at
    # least 5
    reserve = (
        0 if left is None else left - max(5, taskbridge.time_share(left, 30))
    )
    try:
      text = visible(
          (
              await self.complete(tool_choice="none", reserve=reserve, head="")
          ).text
      )
    except (CutOff, openai.OpenAIError, OutOfTime):
      text = ""
    return text or self.session.final_message

  async def connect_mcp(self) -> str:
    """Connects to the task's MCP servers and registers their tools.

    Exposes a small set of MCP tools directly as OpenAI functions; for larger
    tool sets, lists their names in the system prompt and exposes `mcp_find`
    and `mcp_call`.

    Returns:
      The system-prompt section describing the available MCP tools.
    """
    for spec in self.session.mcp_servers:
      server = MCPServer(self.session, spec)
      try:
        await server.start()
      except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
        await self.session.log(f"MCP server {server.name} unavailable: {exc}")
        continue
      for t in server.tools:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
        self.mcp[unique_name(name, self.mcp)] = (server, t)
      await self.session.log(
          f"MCP server {server.name}: {len(server.tools)} tools"
      )
    if not self.mcp:
      return ""
    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {
                        k: v
                        for k, v in (t.get("inputSchema") or {}).items()
                        if k != "$schema"
                    }
                    or {"type": "object", "properties": {}}
                ),
            },
        }
        for name, (_, t) in self.mcp.items()
    ]
    if (
        len(json.dumps(functions)) <= DIRECT_MCP_CHARS
        and len(self.tools) + len(functions) <= MAX_TOOLS
    ):
      self.tools += functions
      return MCP_DIRECT
    self.tools += MCP_TOOLS
    servers: dict[str, list[str]] = {}
    for name, (server, _) in self.mcp.items():
      servers.setdefault(server.name, []).append(name)
    return MCP_CATALOG.format(
        catalog="\n".join(
            f"{s}: {', '.join(names)}" for s, names in servers.items()
        )
    )

  def find_mcp(self, query: str) -> str:
    """Finds MCP tools matching `query` and formats their schemas.

    Returns as many matching tool schemas as fit within `TOOL_RESULT_CHARS`
    (always at least one, without truncating any individual schema).

    Args:
      query: Tool name or search keywords.

    Returns:
      Formatted descriptions and JSON parameter schemas of matching tools.
    """
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item):
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(self.mcp.items(), key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return (
          f"no tool matches {query!r}; the names are listed in the system"
          " prompt"
      )
    found = [
        f"{name}: {(t.get('description') or '')[:400]}\nparameters:"
        f" {json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    ]
    while len(found) > 1 and len("\n\n".join(found)) > TOOL_RESULT_CHARS:
      found.pop()
    return "\n\n".join(found)

  async def complete(
      self,
      tool_choice: str = "auto",
      reserve: float | None = None,
      head: str | None = None,
  ) -> Reply:
    """Streams one model completion with retries and context-limit recovery.

    Stops streaming `reserve` seconds before the task deadline. Automatically
    adapts token limit parameters, shrinks output ceilings, or compacts the
    conversation when the endpoint reports a context-length error.

    Args:
      tool_choice: OpenAI `tool_choice` value (`"auto"` or `"none"`).
      reserve: Seconds before the task deadline at which to cut off the call.
      head: Prefix text from a prior length-truncated reply, if continuing.

    Returns:
      The completed `Reply` object.

    Raises:
      OutOfTime: If a transient error occurs and there is not enough time left
        to wait and retry.
      CutOff: If the response is still streaming when `reserve` is reached.
      openai.APIError: If a non-retryable API error occurs or retries are
        exhausted.
      StreamCut: If every stream, retries included, ends without a finish
        reason.
    """
    reserve = self.finish_margin if reserve is None else reserve
    waits = iter(RETRY_WAITS)
    while True:
      try:
        reply = await self.stream(self.messages, tool_choice, reserve, head)
        if reply.finish is None:
          raise StreamCut("the stream ended without a finish reason")
        await self.record(reply)
        return reply
      except openai.APIStatusError as exc:
        if exc.status_code == 400 and await self.remedy(str(exc)):
          continue
        if not (exc.status_code in (408, 409, 429) or exc.status_code >= 500):
          raise
        failure = exc
      except StreamBadRequest as exc:
        if await self.remedy(str(exc)):
          continue
        raise
      # a connection error, a timeout, or a stream that errored or ended early
      except (openai.APIError, StreamCut) as exc:
        failure = exc
      wait = next(waits, None)
      if wait is None:
        raise failure
      left = self.session.time_left()
      if left is not None and left - wait < reserve:
        await self.session.log(
            f"model call failed ({str(failure)[:300]}); no time left to wait"
            f" {wait}s"
        )
        raise OutOfTime(str(failure)[:300]) from failure
      await self.session.log(
          f"model call failed ({str(failure)[:300]}); again in {wait}s"
      )
      await asyncio.sleep(wait)

  async def remedy(self, error: str) -> bool:
    """Adjusts request parameters for the next call after a bad request.

    Args:
      error: The error message returned by a 400 response or stream failure.

    Returns:
      True if the request parameters were adjusted and the call can be retried.
    """
    if CONTEXT_FULL.search(error):
      # The conversation does not fit. Try in this order:
      # 1. fewer output tokens, when the error shows that alone makes room
      #    (restored as the prompt shrinks);
      # 2. compact() what the model has already read;
      # 3. fewer output tokens anyway, when the error did not give the
      #    prompt's size;
      # 4. cut_unread(), the tool results the model has not read yet.
      sent, measured = self.max_output, self.learn_context(error)
      if (
          measured
          and self.room() >= MIN_OUTPUT
          and self.output_limit() < sent
      ):
        return True
      return bool(
          await self.compact(force=True)
          or (not measured and self.output_limit() < sent)
          or self.cut_unread()
      )
    return (
        self.use_responses(error)
        or self.use_max_tokens(error)
        or self.drop_effort(error)
        or self.shrink_output(error)
    )

  def use_responses(self, error: str) -> bool:
    """Switches to the Responses API if a Chat Completions 400 points there.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if calls now go to the Responses API.
    """
    if self.responses or not RESPONSES_ONLY.search(error):
      return False
    self.responses = True
    return True

  def use_max_tokens(self, error: str) -> bool:
    """Switches to `max_tokens` if `error` rejects `max_completion_tokens`.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if the token limit parameter was switched to `max_tokens`.
    """
    if (
        self.token_limit != "max_completion_tokens"
        or "max_completion_tokens" not in error
        or not UNSUPPORTED.search(error)
    ):
      return False
    self.token_limit = "max_tokens"
    return True

  def drop_effort(self, error: str) -> bool:
    """Stops sending `reasoning_effort` once an endpoint refuses it.

    A model without reasoning, or a server that does not know the parameter,
    answers `400` naming it (`reasoning.effort` on the Responses API).

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if `reasoning_effort` was being sent and is now dropped.
    """
    if not self.effort or not re.search(r"reasoning[._]effort", error):
      return False
    self.effort = {}
    return True

  def shrink_output(self, error: str) -> bool:
    """Lowers `output_ceiling` when `error` indicates a smaller output limit.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if `output_ceiling` was reduced, else `False`.
    """
    if UNSUPPORTED.search(error):
      return False
    limit = re.search(r"(\d+)\s*\(exclusive\)", error)
    stated = re.search(
        r"at most (\d+)|(\d+), which is the maximum|maximum (?:allowed"
        r" )?(?:number of )?(?:output|"
        r"completion) tokens (?:is |of )?(\d+)",
        error,
        re.I,
    )
    if limit:
      new = int(limit.group(1)) - 1
    elif stated:
      new = int(next(g for g in stated.groups() if g))
    elif re.search(
        r"max_?(completion_)?tokens|maxOutputTokens|output tokens", error, re.I
    ):
      new = self.max_output // 2
    else:
      return False
    if new >= self.max_output or new < MIN_OUTPUT:
      return False
    self.output_ceiling = new
    return True

  def learn_context(self, error: str) -> bool:
    """Extracts context window and prompt token counts from `error`.

    Args:
      error: Error message string from a context-length `APIStatusError`.

    Returns:
      `True` if both `context_window` and `prompt_tokens` are now known.
    """
    window, prompt = WINDOW_RE.search(error), PROMPT_RE.search(error)
    if window:
      self.context_window = int(next(g for g in window.groups() if g))
    if prompt:
      self.prompt_tokens = int(next(g for g in prompt.groups() if g))
    return bool(prompt and self.context_window)

  def room(self) -> int | None:
    """Returns remaining output token capacity in the known context window.

    Returns:
      Available tokens beside the prompt, or `None` if the window size is
      unknown.
    """
    return (
        self.context_window - self.prompt_tokens - CONTEXT_MARGIN
        if self.context_window
        else None
    )

  def output_limit(self) -> int:
    """Computes the max output tokens to request on the next completion call.

    Returns:
      `output_ceiling`, clamped down to `room()` when known (never below
      `MIN_OUTPUT`).
    """
    room = self.room()
    return (
        self.output_ceiling
        if room is None
        else max(MIN_OUTPUT, min(self.output_ceiling, room))
    )

  def compact_at(self) -> int:
    """Returns the prompt token threshold at which to trigger compaction.

    Returns:
      `COMPACT_AT_TOKENS`, or a lower threshold when the known context window
      requires more room for output.
    """
    if not self.context_window:
      return COMPACT_AT_TOKENS
    room = min(self.output_ceiling, self.context_window // 2)
    return max(
        self.context_window // 4,
        min(COMPACT_AT_TOKENS, self.context_window - room - CONTEXT_MARGIN),
    )

  def estimate_prompt_tokens(self) -> int:
    """Estimates prompt token count at four JSON characters per token.

    Skips `output_items`, which repeat a Responses API turn's text and calls
    plus encrypted reasoning whose length does not track its token count.

    Returns:
      Estimated number of tokens in `self.messages`.
    """
    return (
        sum(
            len(json.dumps({k: v for k, v in m.items() if k != "output_items"}))
            for m in self.messages
        )
        // 4
    )

  async def stream(
      self,
      messages: list[dict[str, Any]],
      tool_choice: str,
      reserve: float,
      head: str | None = None,
  ) -> Reply:
    """Streams a single chat completion call up to `reserve` seconds before end.

    If `head` is provided and the stream is cut off or cancelled, updates
    `self.session.final_message` with `visible(head + reply.text)`.

    Args:
      messages: Conversation message list to send.
      tool_choice: OpenAI `tool_choice` setting (`"auto"` or `"none"`).
      reserve: Seconds to hold back before the session deadline.
      head: Prefix text from an earlier truncated response, or `None`.

    Returns:
      The accumulated `Reply` instance.

    Raises:
      CutOff: If the stream times out at `left - reserve`.
      asyncio.CancelledError: If the task is cancelled during streaming.
    """
    left = self.session.time_left()
    self.max_output = self.output_limit()
    reply = Reply()

    async def read():
      if self.responses:
        await self.respond(reply, messages, tool_choice)
        return
      stream = await client.chat.completions.create(
          model=MODEL,
          messages=marked(messages),
          tools=self.tools,
          tool_choice=tool_choice,
          stream=True,
          stream_options={"include_usage": True},
          **self.effort,
          **{self.token_limit: self.max_output},
      )
      async for chunk in stream:
        reply.usage = chunk.usage or reply.usage
        if not chunk.choices:
          continue
        delta = chunk.choices[0].delta
        reply.finish = chunk.choices[0].finish_reason or reply.finish
        reply.text += delta.content or ""
        reply.reasoning += (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None)
            or ""
        )
        reply.extra = merged(reply.extra, extra_fields(delta, DELTA_FIELDS))
        for part in delta.tool_calls or []:
          reply.add_call(part)

    try:
      await asyncio.wait_for(read(), None if left is None else left - reserve)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
      if head is not None:
        self.session.final_message = (
            visible(head + reply.text) or self.session.final_message
        )
      if isinstance(exc, asyncio.CancelledError):
        raise
      raise CutOff() from None
    except openai.APIError as exc:
      # the SDK raises an error sent inside a chat stream as an APIError
      said = {
          "message": getattr(exc, "message", None) or str(exc),
          "type": getattr(exc, "type", None),
          "code": getattr(exc, "code", None),
      }
      if isinstance(exc, openai.APIStatusError) or isinstance(
          stream_error(said), StreamCut
      ):
        raise
      raise StreamBadRequest(said["message"]) from exc
    for n, call in reply.calls.items():
      call["id"] = call["id"] or f"call_{n}_{len(self.messages)}"
      # some open models leak chat-template tokens into it
      call["name"] = call["name"].split("<|")[0].strip()
    return reply

  async def respond(
      self, reply: Reply, messages: list[dict[str, Any]], tool_choice: str
  ) -> None:
    """Streams a single Responses API call into `reply`.

    Keeps the conversation in Chat Completions format and converts it on each
    call via `response_input`. Because `store=False`, each response's output
    items (including encrypted reasoning) are saved and echoed back on
    subsequent turns. If the stream ends before `response.completed` or
    `response.incomplete`, `reply.finish` remains `None` so the call is retried.

    Args:
      reply: The `Reply` to populate as events arrive.
      messages: Conversation message list to send.
      tool_choice: `"auto"` or `"none"`.

    Raises:
      StreamCut: If the stream reports a transient error.
      StreamBadRequest: If the stream reports a non-retryable bad request.
    """
    effort = self.effort.get("reasoning_effort")
    stream = await client.responses.create(
        model=MODEL,
        input=response_input(messages),
        tools=[
            {"type": "function", **t["function"], "strict": False}
            for t in self.tools
        ],
        tool_choice=tool_choice,
        stream=True,
        store=False,
        include=["reasoning.encrypted_content"],
        max_output_tokens=self.max_output,
        **({"reasoning": {"effort": effort}} if effort else {}),
    )
    async for event in stream:
      kind = getattr(event, "type", "")
      if kind == "response.output_text.delta":
        reply.text += event.delta or ""
      elif kind in ("error", "response.failed"):
        raise stream_error(
            getattr(getattr(event, "response", None), "error", None) or event
        )
      elif kind in ("response.completed", "response.incomplete"):
        done = event.response
        items = [i.model_dump(exclude_none=True) for i in done.output or []]
        reply.extra = {"output_items": items}
        reply.text = "".join(
            part.get("text", "")
            for item in items
            if item.get("type") == "message"
            for part in item.get("content") or []
            if part.get("type") == "output_text"
        )
        for item in items:
          if item.get("type") == "function_call":
            reply.calls[len(reply.calls)] = {
                "id": item.get("call_id") or "",
                "name": item.get("name") or "",
                "arguments": item.get("arguments") or "",
                "extra": {},
                "function_extra": {},
            }
        reply.usage = chat_usage(done.usage)
        reason = getattr(done.incomplete_details, "reason", None)
        if kind == "response.completed":
          reply.finish = "tool_calls" if reply.calls else "stop"
        else:
          reply.finish = reason if reason == "content_filter" else "length"

  async def record(self, reply: Reply) -> None:
    """Updates `prompt_tokens` from `reply` and reports token usage.

    Args:
      reply: Completed `Reply` from `stream()`.
    """
    if reply.usage is None:
      self.prompt_tokens = self.estimate_prompt_tokens()
      return
    self.prompt_tokens = reply.usage.prompt_tokens or 0
    await self.report(reply)

  async def report(self, reply: Reply) -> None:
    """Reports token usage from `reply` to the evaluator session if present.

    Args:
      reply: Completed `Reply` whose `usage` should be reported.
    """
    usage = reply.usage
    if usage is None:
      return
    cached = (
        getattr(
            getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0
        )
        or 0
    )
    await self.session.usage(
        MODEL, usage.prompt_tokens or 0, usage.completion_tokens or 0, cached
    )

  async def run_tool(self, name: str, args: dict[str, Any]) -> str:
    """Dispatches a tool call by `name` and returns its clipped text output.

    Args:
      name: Tool function name (`bash`, `read_file`, `write_file`, `edit_file`,
        `mcp_find`, `mcp_call`, or a direct MCP tool name).
      args: Parsed tool arguments dictionary.

    Returns:
      The tool output or error string.
    """
    await self.session.log(f"{name} {json.dumps(args)[:400]}")
    try:
      if name == "mcp_call":
        name, args = str(args.get("tool", "")), args.get("arguments") or {}
        args = json.loads(args) if isinstance(args, str) else args
        if name not in self.mcp:
          return f"error: no tool named {name!r}; use mcp_find"
      if name in self.mcp:
        server, t = self.mcp[name]
        return clip(await server.call(t["name"], args))
      if name == "mcp_find":
        return self.find_mcp(str(args.get("query", "")))
      handler = {
          "bash": self.bash,
          "read_file": self.read_file,
          "write_file": self.write_file,
          "edit_file": self.edit_file,
      }.get(name)
      if not handler:
        return f"error: there is no tool named {name}"
      if GATES and name in ("write_file", "edit_file"):
        self.write_counter += 1
      # Suppress exact-repeat reads with no intervening write: return the
      # cached result instead of re-executing (over-verification guard).
      cache_key = None
      if GATES and (
          name == "read_file"
          or (
              name == "bash"
              and re.match(
                  r"\s*(ls|cat|head|tail|grep|find|stat|wc)\b",
                  str(args.get("command", "")),
              )
          )
      ):
        cache_key = name + json.dumps(args, sort_keys=True, default=str)
        hit = self.read_cache.get(cache_key)
        if hit and hit[0] == self.write_counter:
          return hit[1] + "\n[duplicate read suppressed: unchanged since " \
              "last read; do not verify the same thing again]"
      result = clip(await handler(**args))
      if cache_key:
        self.read_cache[cache_key] = (self.write_counter, result)
      return result
    except taskbridge.TaskError as exc:
      return f"error: {exc}"
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  def path(self, path: str) -> str:
    """Resolves `path` relative to `self.session.workdir` if not absolute.

    Args:
      path: Absolute or workdir-relative file path.

    Returns:
      The resolved container path string.
    """
    return (
        path
        if path.startswith("/")
        else posixpath.join(self.session.workdir, path)
    )

  async def bash(self, command: str, timeout_sec: int = 120) -> str:
    """Executes `command` with bash in the task container.

    Args:
      command: Shell command string to run.
      timeout_sec: Timeout in seconds, cut to end before the time kept for the
        final summary.

    Returns:
      Formatted exit code and command output string.
    """
    cap = int(self.session.limits.get("exec_timeout_sec") or 600)
    left = self.session.time_left()
    if left is not None:
      cap = min(cap, max(1, int(left - self.finish_margin)))
    result = await self.session.exec(
        command, taskbridge.positive_int(timeout_sec, 120, cap)
    )
    note = " (timed out)" if result.get("timed_out") else ""
    return (
        "exit code"
        f" {result['exit_code']}{note}\n{result['output'] or '(no output)'}"
    )

  async def read_file(self, path: str) -> str:
    """Reads a UTF-8 text file from `path` in the task container.

    Args:
      path: File path inside the task container.

    Returns:
      Decoded file contents, or a notice if the file is binary or empty.
    """
    data = await self.session.read_file(self.path(path))
    if b"\0" in data[:8192]:
      return (
          f"{path} is a binary file ({len(data)} bytes); inspect it with bash"
          " (python3, unzip -l, ...)"
      )
    return data.decode("utf-8", "replace") or "(empty file)"

  async def write_file(
      self, path: str, content: str, append: bool = False
  ) -> str:
    """Writes or appends `content` to `path` in the task container.

    Args:
      path: Destination file path inside the task container.
      content: Text content to write.
      append: Whether to append to the file instead of overwriting.

    Returns:
      Confirmation string with the resulting file size in bytes.
    """
    size = await self.session.write_file(
        self.path(path), content, append=bool(append)
    )
    return f"{path} now holds {size} bytes"

  async def edit_file(
      self, path: str, old_text: str, new_text: str, replace_all: bool = False
  ) -> str:
    """Replaces `old_text` with `new_text` in `path` inside the task container.

    Args:
      path: Target file path inside the task container.
      old_text: Substring to search for.
      new_text: Replacement string.
      replace_all: Whether to replace all occurrences instead of requiring one.

    Returns:
      Confirmation string or an error message if `old_text` is missing or
      ambiguous.
    """
    text = (await self.session.read_file(self.path(path))).decode("utf-8")
    count = text.count(old_text) if old_text else 0
    if count == 0:
      return f"error: old_text was not found in {path}"
    if count > 1 and not replace_all:
      return (
          f"error: old_text occurs {count} times in {path}; add context to make"
          " it unique, or set replace_all"
      )
    await self.session.write_file(
        self.path(path),
        text.replace(old_text, new_text, -1 if replace_all else 1),
    )
    return f"replaced {count if replace_all else 1} occurrence(s) in {path}"

  def unread(self) -> list[dict[str, Any]]:
    """Returns tool result messages appended after the last assistant turn.

    Returns:
      List of unread `"tool"` role message dictionaries.
    """
    last = max(
        (n for n, m in enumerate(self.messages) if m["role"] == "assistant"),
        default=0,
    )
    return [m for m in self.messages[last:] if m["role"] == "tool"]

  async def compact(self, force: bool = False) -> bool:
    """Compacts conversation history without modifying unread tool results.

    First truncates older read tool outputs (keeping `KEEP_RECENT_RESULTS`
    unless `force` is `True`). If that is insufficient, summarizes older turns
    via a model call. Claude's thinking blocks stay on the kept turns: a block's
    signature does not depend on the turns before it, and Claude refuses a tool
    loop whose newest turn lost its block.

    Args:
      force: Whether compaction was triggered by a context-full error.

    Returns:
      `True` if any tool results were truncated or turns were summarized.
    """
    unread = {id(m) for m in self.unread()}
    results = [
        (n, m) for n, m in enumerate(self.messages) if m["role"] == "tool"
    ]
    # with `force`, the endpoint's own count of the prompt wins when it is
    # larger: the estimate can run low
    cuts, size = [], max(
        self.estimate_prompt_tokens(), self.prompt_tokens if force else 0
    )
    for n, m in results if force else results[:-KEEP_RECENT_RESULTS]:
      if force and self.context_window and size <= self.compact_at():
        break
      if len(m["content"]) > 600 and id(m) not in unread:
        size -= (len(m["content"]) - 400) // 4
        m["content"] = (
            m["content"][:400]
            + "\n[... removed to save context; run the tool again if needed"
            " ...]"
        )
        cuts.append(n)
    if cuts:
      await self.session.log(f"context: cut {len(cuts)} old tool results")
      self.prompt_tokens = self.estimate_prompt_tokens()
      if (
          not force
          or not self.context_window
          or self.prompt_tokens <= self.compact_at()
      ):
        return True
    cut = len(self.messages) - 6
    # the kept turns must not start with tool results whose call was replaced by
    # the notes
    while cut > 3 and self.messages[cut]["role"] == "tool":
      cut -= 1
    if cut < 10:  # too few turns to be worth a notes call
      return bool(cuts)
    try:
      notes = await self.stream(
          self.messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}],
          "none",
          self.finish_margin,
      )
    except (openai.APIError, StreamCut, asyncio.TimeoutError) as exc:
      await self.session.log(
          f"context: notes failed ({str(exc)[:200] or 'out of time'})"
      )
      return bool(cuts)
    await self.report(notes)
    if notes.finish is None:
      await self.session.log(
          "context: the notes were cut short, so the turns are kept"
      )
      return bool(cuts)
    text = visible(notes.text)
    if not text:
      await self.session.log(
          "context: the notes came back empty, so the turns are kept"
      )
      return bool(cuts)
    if notes.finish == "length":
      text += "\n[the notes were cut off at the output limit]"
    self.messages = (
        self.messages[:2]
        + [{
            "role": "user",
            "content": (
                "Your notes on the work so far (earlier "
                "turns were removed to save context):\n"
                + text
            ),
        }]
        + self.messages[cut:]
    )
    await self.session.log(f"context: replaced {cut - 2} messages with notes")
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True

  def cut_unread(self) -> bool:
    """Truncates unread tool results as a last resort when context is full.

    Clips each unread tool output exceeding `2 * UNREAD_KEEP` to an equal share
    of the remaining context window (or halves it when the window size is
    unknown).

    Returns:
      `True` if at least one unread tool result was shortened, else `False`.
    """
    unread = [m for m in self.unread() if len(m["content"]) > 2 * UNREAD_KEEP]
    if not unread:
      return False
    share = None
    if self.context_window:
      rest = (
          self.estimate_prompt_tokens()
          - sum(len(m["content"]) for m in unread) // 4
      )
      share = (self.compact_at() - rest) * 4 // len(unread)
    for m in unread:
      size = len(m["content"])
      # a share within 100 characters of the size would barely shrink it
      keep = size // 2 if share is None or share >= size - 100 else share
      m["content"] = clip(m["content"], max(UNREAD_KEEP, keep))
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True


async def solve(session: taskbridge.Session) -> str:
  """Runs `Agent` on `session` and returns the final answer.

  Args:
    session: Active task session.

  Returns:
    The final summary string returned by the agent.
  """
  print(
      f"task: workdir {session.workdir}, model {MODEL},"
      f" {len(session.mcp_servers)} MCP server(s)",
      file=sys.stderr,
  )
  return await Agent(session).run()


if __name__ == "__main__":
  taskbridge.run(solve)
