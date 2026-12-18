#!/usr/bin/env python3
"""Mock/unit tests for the PLE gates in serve.py. No model calls, no network.

openai/taskbridge are stubbed before import; the fake session's exec really
runs the gate probe scripts against a temp workdir, so disk checks are
exercised end to end. Run: python3 test_gates.py  (exit 0 = all pass)
"""

import asyncio
import os
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def stub_modules():
  openai = types.ModuleType("openai")

  class OpenAIError(Exception):
    pass

  class APIStatusError(OpenAIError):
    status_code = 500

  openai.OpenAIError = OpenAIError
  openai.APIError = OpenAIError
  openai.APIStatusError = APIStatusError
  openai.AsyncOpenAI = lambda **kw: object()
  sys.modules["openai"] = openai

  tb = types.ModuleType("taskbridge")

  class TaskError(Exception):
    pass

  class MCPClient:
    def __init__(self, *a, **kw):
      pass

  tb.TaskError = TaskError
  tb.MCPClient = MCPClient
  tb.Session = object
  tb.time_share = lambda left, cap: min(left, cap)
  sys.modules["taskbridge"] = tb


stub_modules()
import serve  # noqa: E402

PASS = FAIL = 0


def check(name, cond, detail=""):
  global PASS, FAIL
  if cond:
    PASS += 1
    print(f"  ok   {name}")
  else:
    FAIL += 1
    print(f"  FAIL {name} {detail}")


class FakeSession:
  def __init__(self, workdir, left=3600.0):
    self.workdir = workdir
    self.instruction = "Write design_basis.md. Deflection must not exceed 0.55 in."
    self.mcp_servers = []
    self.final_message = ""
    self.left = left
    self.logs = []
    self.exec_calls = 0

  def time_left(self):
    return self.left

  async def log(self, text):
    self.logs.append(text)

  async def exec(self, command, timeout_sec=120):
    self.exec_calls += 1
    proc = subprocess.run(
        ["bash", "-c", command], cwd=self.workdir,
        capture_output=True, text=True, timeout=timeout_sec,
    )
    return {"output": proc.stdout, "exit_code": proc.returncode}


def make_agent(workdir, left=3600.0):
  agent = serve.Agent(FakeSession(workdir, left=left))
  agent.deliverables = ["design_basis.md"]
  agent.constraints = ["Deflection must not exceed 0.55 in"]
  agent.total_sec = 3600.0
  agent.soft_budget = 60
  return agent


def write(workdir, name, text):
  with open(os.path.join(workdir, name), "w") as f:
    f.write(text)


LONG = "Design basis. " * 30 + "\n"

print("== find_hard_failures: positives ==")
POSITIVES = [
    "Deflection 4.746 in > 0.55 in limit - FAIL (unresolved)",
    "| Cost | $218,792 | bound $171,415 | FAIL |",
    "Hard constraint not met: unit shear 879 plf",
    "Installed cost exceeded the bound by 28%",
    "Cost $218,792 exceeds bound $171,415",
    "Maximum deflection exceeds 0.55 in",
    "Deflection remains unresolved at 4.746 in",
    "Check verdict: fail",
    "The cost check fails the tightest bound",
    "Design does not comply with the drift limit",
    "Constraint violation: diaphragm span",
    "Total cost is over the $171,415 bound",
    "挠度超限，未解决",
]
for line in POSITIVES:
  check(repr(line[:60]), len(serve.find_hard_failures(line)) == 1,
        str(serve.find_hard_failures(line)))

print("== find_hard_failures: negatives (false-positive guards) ==")
NEGATIVES = [
    "No failures in any hard constraint check",
    "FAIL: none",
    "Failures: 0 across 26 constraints",
    "0 failures; all checks pass",
    "| Constraint | Limit | Value | PASS/FAIL |",
    "List each constraint with its PASS/FAIL verdict",
    "PASS - deflection 0.40 in < 0.55 in limit",
    "PASS: cost $150,000 within the bound",
    "Limit not exceeded: deflection 0.40 in",
    "Cost does not exceed the $171,415 bound",
    "No unresolved items remain",
    "Unresolved: none",
    "Failure mode is ductile flexure, as intended",
    "Fail-safe load path provided by two diaphragms",
    "Shear failure capacity is 744 plf",
    "Initially failed deflection, revised design PASS at 0.40 in",
    "Previously exceeded the limit; now PASS after stiffening",
    "Hard constraint checks: all PASS",
    "If a check FAILs, state what would fix it",  # instructional, see note
]
for line in NEGATIVES:
  check(repr(line[:60]), serve.find_hard_failures(line) == [],
        str(serve.find_hard_failures(line)))

print("== early_nudge_stage thresholds ==")
S = serve.early_nudge_stage
check("14min/29calls 60min task -> 0", S(840, 29, 3600, 60) == 0)
check("15min -> 1", S(900, 0, 3600, 60) == 1)
check("30 calls -> 1", S(0, 30, 3600, 60) == 1)
check("30min -> 2", S(1800, 0, 3600, 60) == 2)
check("50 calls -> 2", S(0, 50, 3600, 60) == 2)
check("6h task still 15min -> 1", S(900, 0, 21600, 220) == 1)
check("20min task scaled: 5min -> 1", S(300, 0, 1200, 30) == 1)
check("20min task scaled: 10min -> 2", S(600, 0, 1200, 30) == 2)
check("20min task scaled: 15 calls -> 1", S(0, 15, 1200, 30) == 1)


print("== find_cost_anchor_issues ==")
CA = serve.find_cost_anchor_issues
hard, probs = CA({"memo.md":
    "Hard constraint checks\n"
    "- Total installed cost $253,053 vs $310,000 owner cap: PASS\n"})
check("wind rerun case: $253k vs $310k cap all-PASS -> hard anchor fail",
      len(hard) == 1 and "55%" in hard[0] and "$170,500" in hard[0],
      str(hard))
check("cap-only cost check -> incomplete problem",
      len(probs) == 1 and "55%" in probs[0], str(probs))
hard, probs = CA({"memo.md":
    "- Total cost $150,000 vs tightest bound $171,415 and 55% anchor "
    "$170,500 (owner cap $310,000): PASS\n"})
check("cost under anchor with bound re-check -> clean",
      hard == [] and probs == [], f"{hard} {probs}")
hard, probs = CA({"memo.md":
    "- Alternative B rejected: total cost $400,000 vs owner cap "
    "$310,000\n- Total cost $160,000 vs 55% anchor: PASS\n"})
check("rejected alternative ignored", hard == [], str(hard))
hard, probs = CA({"memo.md":
    "- Unit cost $45 per sf; owner budget $310,000\n"
    "- Estimated total cost $165k, within 55% anchor of cap\n"})
check("$165k under $170.5k anchor -> clean", hard == [], str(hard))
hard, probs = CA({"memo.md": "- Total cost $200,000. No cap stated.\n"})
check("no cap reported -> no anchor verdict", hard == [] and probs == [],
      f"{hard} {probs}")
hard, probs = CA({"final summary":
    "Total package cost $253k against the $310k owner cap, all PASS."})
check("k-suffix amounts parsed", len(hard) == 1, str(hard))
hard, probs = CA({"memo.md":
    "- Initially total cost $290,000 vs owner cap $310,000; revised\n"
    "- Total cost $150,000 vs 55% anchor $170,500: PASS\n"})
check("historical cost line ignored", hard == [], str(hard))


async def gate_tests():
  print("== apply_gate: repair loop counting ==")
  with tempfile.TemporaryDirectory() as wd:
    write(wd, "design_basis.md", LONG +
          "Hard constraint checks\n"
          "- Deflection 4.746 in vs 0.55 in limit: FAIL (unresolved)\n"
          "- Cost $218,792 vs bound $171,415: FAIL\n")
    agent = make_agent(wd)
    msg1 = await agent.apply_gate("Done. Deflection FAIL unresolved.")
    check("1st FAIL finish rejected", msg1 is not None and
          "REPAIR (round 1" in msg1, str(msg1)[:120])
    check("repair msg: change design/recompute/update ALL/cost bound",
          all(k in msg1 for k in ("change the design", "recompute",
                                  "ALL", "tightest cost bound")))
    msg2 = await agent.apply_gate("Done again, still FAIL.")
    check("2nd FAIL finish rejected", msg2 is not None and
          "REPAIR (round 2" in msg2)
    msg3 = await agent.apply_gate("Still FAIL after two repairs.")
    check("3rd FAIL finish allowed (no infinite loop)", msg3 is None)
    check("repair_rounds == 2", agent.repair_rounds == 2)
    check("gate_rounds untouched by repairs", agent.gate_rounds == 0)

  print("== apply_gate: repaired design passes ==")
  with tempfile.TemporaryDirectory() as wd:
    write(wd, "design_basis.md", LONG +
          "Hard constraint checks\n"
          "- Deflection 0.40 in vs 0.55 in limit: PASS\n"
          "- Cost $150,000 vs tightest bound $171,415: PASS, "
          "no failures\n")
    agent = make_agent(wd)
    msg = await agent.apply_gate(
        "Done. Hard constraint checks all PASS, no failures.")
    check("all-PASS finish accepted first try", msg is None)
    check("no rounds consumed", agent.repair_rounds == 0
          and agent.gate_rounds == 0)

  print("== apply_gate: all-PASS but cost over 55% anchor -> repair ==")
  with tempfile.TemporaryDirectory() as wd:
    write(wd, "design_basis.md", LONG +
          "Hard constraint checks\n"
          "- Deflection 0.34 in vs 0.55 in limit: PASS\n"
          "- Total installed cost $253,053 vs $310,000 owner cap: PASS\n")
    agent = make_agent(wd)
    msg = await agent.apply_gate(
        "Done. Hard constraint checks all PASS, no failures.")
    check("cost-anchor escape rejected for repair",
          msg is not None and "REPAIR (round 1" in msg
          and "55%" in msg, str(msg)[:200])
    check("repair msg carries quantified anchor",
          "55% of any owner cap" in msg)

  print("== apply_gate: missing deliverable uses gate rounds, not repair ==")
  with tempfile.TemporaryDirectory() as wd:
    agent = make_agent(wd)
    m1 = await agent.apply_gate("Done, constraint checks PASS.")
    check("missing deliverable rejected", m1 is not None and
          "missing deliverable" in m1)
    m2 = await agent.apply_gate("Done, constraint checks PASS.")
    check("missing deliverable rejected again", m2 is not None)
    m3 = await agent.apply_gate("Done, constraint checks PASS.")
    check("3rd missing-deliverable finish allowed", m3 is None)
    check("gate_rounds == 2, repair_rounds == 0",
          agent.gate_rounds == 2 and agent.repair_rounds == 0)

  print("== apply_gate: FAIL in summary only (no deliverables detected) ==")
  with tempfile.TemporaryDirectory() as wd:
    agent = make_agent(wd)
    agent.deliverables, agent.constraints = [], []
    msg = await agent.apply_gate("Finished; deflection unresolved, FAIL.")
    check("summary FAIL rejected even with no detected deliverables",
          msg is not None and "REPAIR" in msg)

  print("== apply_gate: deadline overrides repair ==")
  with tempfile.TemporaryDirectory() as wd:
    write(wd, "design_basis.md", LONG +
          "Hard constraint checks\n- Deflection: FAIL unresolved\n")
    agent = make_agent(wd, left=200.0)  # inside finish_margin(180)+120
    msg = await agent.apply_gate("Done, FAIL.")
    check("near-deadline FAIL finish accepted", msg is None)
    check("no repair round consumed", agent.repair_rounds == 0)

  print("== early_deliverable_nudge: once per stage, no spam ==")
  with tempfile.TemporaryDirectory() as wd:
    agent = make_agent(wd)
    check("before deadline: no nudge, no probe",
          await agent.early_deliverable_nudge(600) is None
          and agent.session.exec_calls == 0)
    n1 = await agent.early_deliverable_nudge(900)
    check("15min no file: stage-1 nudge", n1 is not None
          and "early-deliverable]" in n1 and "URGENT" not in n1)
    probes = agent.session.exec_calls
    check("same stage again: silent, no new probe",
          await agent.early_deliverable_nudge(1200) is None
          and agent.session.exec_calls == probes)
    n2 = await agent.early_deliverable_nudge(1800)
    check("30min still no file: URGENT stage-2 nudge", n2 is not None
          and "URGENT" in n2)
    check("after stage 2: silent",
          await agent.early_deliverable_nudge(2700) is None)

  print("== early_deliverable_nudge: file exists -> never nudges ==")
  with tempfile.TemporaryDirectory() as wd:
    write(wd, "design_basis.md", LONG)
    agent = make_agent(wd)
    check("15min with file: no nudge",
          await agent.early_deliverable_nudge(900) is None)
    check("deliverable_seen latched", agent.deliverable_seen)
    probes = agent.session.exec_calls
    check("30min: no nudge, no probe",
          await agent.early_deliverable_nudge(1800) is None
          and agent.session.exec_calls == probes)

  print("== early_deliverable_nudge: call-count trigger ==")
  with tempfile.TemporaryDirectory() as wd:
    agent = make_agent(wd)
    agent.calls = 30
    n = await agent.early_deliverable_nudge(120)
    check("30 calls, 2min, no file: stage-1 nudge", n is not None)



async def loop_test():
  print("== Agent.run loop: FAIL finish sent back twice, then accepted ==")
  with tempfile.TemporaryDirectory() as wd:
    session = FakeSession(wd)
    agent = serve.Agent(session)
    replies = [
        "Done. Hard constraint checks: deflection FAIL unresolved.",
        "Done. Hard constraint checks: deflection FAIL unresolved.",
        "Done. Hard constraint checks all PASS, no failures.",
    ]

    async def fake_complete(head=None, **kw):
      text = replies.pop(0)
      verdict = "FAIL (unresolved)" if "FAIL" in text else "PASS"
      write(wd, "design_basis.md", LONG +
            f"Hard constraint checks\n- Deflection vs 0.55 in: {verdict}\n")
      reply = serve.Reply()
      reply.text, reply.finish = text, "stop"
      return reply

    agent.complete = fake_complete
    final = await agent.run()
    sent = [m["content"] for m in agent.messages if m["role"] == "user"]
    repairs = [m for m in sent if "HARD-CONSTRAINT REPAIR" in m]
    check("loop sent agent back to repair twice", len(repairs) == 2,
          str(sent)[:300])
    check("loop accepted repaired PASS finish", "all PASS" in final)
    check("GATE_SYSTEM with cost bound in system prompt",
          "tightest cost" in agent.messages[0]["content"])
    check("deliverables detected from instruction",
          agent.deliverables == ["design_basis.md"], str(agent.deliverables))


def gates_off_test():
  print("== PLE_GATES=0 restores stock behaviour (subprocess) ==")
  # Standalone snippet: stub, import serve with PLE_GATES=0.
  snippet = '''
import sys, types, asyncio, tempfile
sys.path.insert(0, %r)
openai = types.ModuleType("openai")
class E(Exception): pass
openai.OpenAIError = openai.APIError = E
openai.APIStatusError = E
openai.AsyncOpenAI = lambda **kw: object()
sys.modules["openai"] = openai
tb = types.ModuleType("taskbridge")
tb.TaskError = E
tb.MCPClient = object
tb.Session = object
tb.time_share = lambda a, b: a
sys.modules["taskbridge"] = tb
import serve
assert serve.GATES is False, "GATES should be off"
class S:
  workdir = tempfile.mkdtemp(); instruction = "x"; mcp_servers = []
  final_message = ""
  def time_left(self): return 3600.0
  async def log(self, t): pass
  async def exec(self, c, t=120): raise AssertionError("no probe when off")
agent = serve.Agent(S())
agent.deliverables = ["design_basis.md"]
assert asyncio.run(agent.apply_gate("FAIL unresolved")) is None
assert asyncio.run(agent.early_deliverable_nudge(3600)) is None
print("GATES_OFF_OK")
''' % HERE
  env = dict(os.environ, PLE_GATES="0")
  proc = subprocess.run([sys.executable, "-c", snippet],
                        capture_output=True, text=True, env=env)
  check("PLE_GATES=0: GATES off, gate+nudge inert, no probes",
        proc.returncode == 0 and "GATES_OFF_OK" in proc.stdout,
        proc.stdout + proc.stderr)


def prompt_test():
  print("== GATE_SYSTEM cost-bound / repair wording ==")
  text = serve.GATE_SYSTEM
  check("scoring bound far below owner cap",
        "FAR below any" in text and "owner cap" in text)
  check("tightest bound is hard limit",
        "tightest cost" in " ".join(text.split())
        and "hard FAIL" in " ".join(text.split()))
  check("minimise cost subject to hard constraints",
        "minimise cost" in text)
  check("report cost vs tightest bound and owner cap",
        "Report cost" in text and "55% anchor" in text)
  check("early deadline stated", "15 minutes / 30 model" in text)
  check("FAIL is not a finish state", "not a finish state" in text)
  check("quantified 55% cost anchor", "55% of any owner cap" in text)
  check("cap-only cost check incomplete",
        "only compares against the owner cap is INCOMPLETE" in text)


if __name__ == "__main__":
  asyncio.run(gate_tests())
  asyncio.run(loop_test())
  gates_off_test()
  prompt_test()
  print(f"\n{PASS} passed, {FAIL} failed")
  sys.exit(1 if FAIL else 0)
