"""Focused tests for P1b async local jobs (`hep-run --detach`, `AWAITING_JOB`, remote URI)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from click.testing import CliRunner

from orchestrator.decision_gate import evaluate_tier1
from orchestrator.harness_adapter import AgentResult, WorkspaceContext
from orchestrator.hep_run import run_main
from orchestrator.schemas import (
    AnalysisInput,
    DagNode,
    DatasetInput,
    GateDecision,
    GuardrailsConfig,
    JobHandle,
    NodeStatus,
    ThresholdsConfig,
    load_job_handle,
    save_job_handle,
)
from orchestrator.state_machine.jobs import LocalJobBackend, _pid_is_alive, _resolve_phase_path
from tests.conftest import make_engine, make_plan, write_review, write_ticket


def _run_detach_cli(
    ws: Path,
    node_id: str,
    cmd: list[str],
    *,
    blinded_digests: list[str] | None = None,
    poll_interval: int = 1,
    max_wait_hours: float = 1.0,
    collect: str = "Collect outputs",
):
    env = {
        "HEP_WORKSPACE": str(ws),
        "HEP_NODE_ID": node_id,
        "HEP_ROLE": "implementer",
    }
    if blinded_digests:
        env["HEP_BLINDED_DIGESTS"] = os.pathsep.join(blinded_digests)
    return CliRunner().invoke(
        run_main,
        [
            "--detach",
            "--poll-interval",
            str(poll_interval),
            "--max-wait-hours",
            str(max_wait_hours),
            "--collect",
            collect,
            *cmd,
        ],
        env=env,
    )


def _wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for condition")


def test_hep_run_detach_wrapper_and_provenance(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    phase_dir = ws / "phases" / "toys"
    phase_dir.mkdir(parents=True)

    script = (
        "import json, os, pathlib, sys; "
        "print('hello detached stdout'); "
        "print('hello detached stderr', file=sys.stderr); "
        "pathlib.Path('result.json').write_text(json.dumps({'pgid': os.getpgrp()}))"
    )
    res = _run_detach_cli(ws, "toys", [sys.executable, "-c", script])
    assert res.exit_code == 0, res.output

    handle = load_job_handle(phase_dir / "JOB_HANDLE.yaml")
    assert handle.backend == "local"
    assert handle.collect == "Collect outputs"

    exit_path = ws / handle.event_log
    log_path = ws / handle.stdout_glob
    _wait_until(exit_path.is_file)
    assert exit_path.read_text(encoding="utf-8").strip() == "0"
    assert json.loads((phase_dir / "result.json").read_text(encoding="utf-8"))["pgid"] == int(
        handle.job_id
    )
    log_text = log_path.read_text(encoding="utf-8")
    assert "hello detached stdout" in log_text and "hello detached stderr" in log_text

    records = [
        json.loads(line)
        for line in (phase_dir / "commands.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 1
    assert records[0]["kind"] == "run_detached"
    assert records[0]["job_id"] == handle.job_id
    assert "exit_code" not in records[0]


def test_engine_awaiting_job_overlap_gate_halt_and_collect(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    make_plan(
        ws,
        [
            DagNode(id="toys", name="Toys", description="Run toys", deliverables=["toys.json"]),
            DagNode(id="prep", name="Prep", description="Prep work", deliverables=["prep.json"]),
            DagNode(
                id="unblind",
                name="Unblind",
                description="Final fit",
                depends_on=["prep"],
                deliverables=["fit.json"],
                human_gate=True,
                requires_unblinded_data=True,
            ),
        ],
    )

    calls: dict[str, int] = {"toys": 0, "prep": 0, "unblind": 0}
    resume_gate = ws / "phases" / "resume_gate"
    prep_done = ws / "phases" / "prep_done"

    def impl(role_prompt, ctx: WorkspaceContext, skills, mcps) -> AgentResult:
        pdir = ws / "phases" / ctx.node_id
        calls[ctx.node_id] += 1
        if ctx.node_id == "toys":
            if calls["toys"] == 1:
                child_code = (
                    "import pathlib, time; "
                    f"gate = pathlib.Path({str(resume_gate)!r}); "
                    "deadline = time.monotonic() + 8.0; "
                    "\nwhile not gate.exists() and time.monotonic() < deadline:\n"
                    "    time.sleep(0.02)\n"
                    "pathlib.Path('toys.json').write_text('{\"toys\": 1000}', encoding='utf-8')"
                )
                r = _run_detach_cli(ws, "toys", [sys.executable, "-c", child_code])
                assert r.exit_code == 0, r.output
                return AgentResult(success=True, summary="Submitted detached toys job")
            # Collect turn: explicitly does NOT run another foreground hep-run!
            assert "Collect turn for completed async job" in ctx.task_prompt
            assert "Collect outputs" in ctx.task_prompt
            return AgentResult(success=True, summary="Collected toys deliverable")

        if ctx.node_id == "prep":
            # Verify `toys` job is still AWAITING_JOB while `prep` executes.
            prep_done.write_text("ok", encoding="utf-8")
            (pdir / "prep.json").write_text('{"ok": true}', encoding="utf-8")
            (pdir / "smoke_test.log").write_text("ok", encoding="utf-8")
            return AgentResult(success=True, summary="Prep complete")

        (pdir / "fit.json").write_text('{"limit": 1.2}', encoding="utf-8")
        (pdir / "smoke_test.log").write_text("ok", encoding="utf-8")
        return AgentResult(success=True, summary="Unblind complete")

    def rev(role_prompt, ctx: WorkspaceContext, skills, mcps) -> AgentResult:
        write_review(ws, ctx.node_id, "APPROVED")
        return AgentResult(
            success=True,
            summary=f"Approved {ctx.node_id}",
            metadata={"verdict": "approved"},
        )

    eng = make_engine(ws, handlers={"implementer": impl, "adversarial_reviewer": rev})
    eng._poll_sleep_fn = lambda _: time.sleep(0.02)

    halted_plan = eng.run(goal="g", resume=True)
    assert halted_plan is not None
    assert prep_done.is_file()
    assert halted_plan.get_node("prep").status == NodeStatus.APPROVED
    assert halted_plan.get_node("unblind").status == NodeStatus.HALTED_HUMAN_GATE
    # Human gate halt must NOT cancel the independent AWAITING_JOB node.
    assert halted_plan.get_node("toys").status == NodeStatus.AWAITING_JOB
    handle = load_job_handle(ws / "phases" / "toys" / "JOB_HANDLE.yaml")
    assert _pid_is_alive(int(handle.job_id))
    # Approving `prep` while `toys` is AWAITING_JOB must NOT commit anything under phases/toys/.
    ls_during = subprocess.run(
        ["git", "-C", str(ws), "ls-files"], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    assert "phases/prep/prep.json" in ls_during
    assert not any(p.startswith("phases/toys/") for p in ls_during)

    # Release the detached job, then resume and approve the gate.
    resume_gate.write_text("go", encoding="utf-8")
    _wait_until((ws / handle.event_log).is_file)

    eng2 = make_engine(ws, handlers={"implementer": impl, "adversarial_reviewer": rev})
    eng2._poll_sleep_fn = lambda _: time.sleep(0.02)
    final_plan = eng2.run(goal="g", resume=True, approved_gates={"unblind"})
    assert final_plan is not None and final_plan.is_complete()
    # Submit + single collect turn; consumed handle did NOT re-trigger AWAITING_JOB.
    assert calls["toys"] == 2
    ls_after = subprocess.run(
        ["git", "-C", str(ws), "ls-files"], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    assert "phases/toys/toys.json" in ls_after
    assert not any(p.startswith("phases/toys/job_") and p.endswith(".log") for p in ls_after)
    cmd_lines = (ws / "phases" / "toys" / "commands.jsonl").read_text(encoding="utf-8").splitlines()
    cmd_kinds = [json.loads(line)["kind"] for line in cmd_lines]
    assert cmd_kinds == ["run_detached", "run_detached_done"]


def test_unverified_job_handle_rejected_and_not_canceled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    make_plan(ws, [DagNode(id="n1", name="N1", description="d", deliverables=["out.json"])])

    def impl(role_prompt, ctx: WorkspaceContext, skills, mcps) -> AgentResult:
        pdir = ws / "phases" / "n1"
        save_job_handle(
            JobHandle(
                backend="local",
                job_id=str(os.getpgrp()),
                event_log="phases/n1/never.exit",
                stdout_glob="phases/n1/never.log",
            ),
            pdir / "JOB_HANDLE.yaml",
        )
        (pdir / "out.json").write_text("{}", encoding="utf-8")
        (pdir / "smoke_test.log").write_text("ok", encoding="utf-8")
        return AgentResult(success=True, summary="wrote unverified handle")

    def rev(role_prompt, ctx: WorkspaceContext, skills, mcps) -> AgentResult:
        write_review(ws, ctx.node_id, "APPROVED")
        return AgentResult(success=True, summary="ok", metadata={"verdict": "approved"})

    eng = make_engine(ws, handlers={"implementer": impl, "adversarial_reviewer": rev})
    called_cancel = False

    def boom_killpg(*_a, **_kw) -> None:
        nonlocal called_cancel
        called_cancel = True

    monkeypatch.setattr(os, "killpg", boom_killpg)
    plan = eng.run(goal="g", resume=True)
    assert plan is not None and plan.get_node("n1").status == NodeStatus.APPROVED
    eng.jobs.cancel_node("n1")
    assert called_cancel is False


@pytest.mark.parametrize("case", ["failure", "timeout", "max_jobs"])
def test_async_job_failure_timeout_and_max_jobs(tmp_path: Path, case: str) -> None:
    ws = tmp_path / "ws"
    thresholds = ThresholdsConfig(
        guardrails=GuardrailsConfig(max_retries_per_node=2, max_jobs_per_node=1)
    )
    make_plan(ws, [DagNode(id="n1", name="N1", description="d", deliverables=["out.json"])])
    attempts = 0

    def impl(role_prompt, ctx: WorkspaceContext, skills, mcps) -> AgentResult:
        nonlocal attempts
        attempts += 1
        pdir = ws / "phases" / "n1"
        if case == "failure" and attempts == 1:
            err_cmd = "import sys; print('ERR_MARKER_7', file=sys.stderr); sys.exit(7)"
            r = _run_detach_cli(ws, "n1", [sys.executable, "-c", err_cmd])
            assert r.exit_code == 0
            return AgentResult(success=True, summary="submitted failing job")
        if case == "timeout" and attempts == 1:
            r = _run_detach_cli(
                ws,
                "n1",
                [sys.executable, "-c", "import time; time.sleep(10)"],
                poll_interval=1,
                max_wait_hours=1e-7,
            )
            assert r.exit_code == 0
            # Backdate submitted_at on the commands.jsonl launch record so timeout triggers first.
            cmd_path = pdir / "commands.jsonl"
            lines = cmd_path.read_text(encoding="utf-8").splitlines()
            rec = json.loads(lines[-1])
            rec["submitted_at"] = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
            lines[-1] = json.dumps(rec)
            cmd_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return AgentResult(success=True, summary="submitted slow job")
        if case == "max_jobs" and attempts in (1, 2):
            code = "print('ok')" if attempts == 1 else "import time; time.sleep(10)"
            r = _run_detach_cli(ws, "n1", [sys.executable, "-c", code])
            assert r.exit_code == 0
            return AgentResult(success=True, summary=f"submitted job #{attempts}")

        (pdir / "out.json").write_text('{"ok": true}', encoding="utf-8")
        (pdir / "smoke_test.log").write_text("ok", encoding="utf-8")
        return AgentResult(success=True, summary="recovered")

    def rev(role_prompt, ctx: WorkspaceContext, skills, mcps) -> AgentResult:
        write_review(ws, ctx.node_id, "APPROVED")
        return AgentResult(success=True, summary="ok", metadata={"verdict": "approved"})

    eng = make_engine(
        ws,
        thresholds=thresholds,
        handlers={"implementer": impl, "adversarial_reviewer": rev},
    )
    eng._poll_sleep_fn = lambda _: time.sleep(0.02)

    if case == "max_jobs":
        with pytest.raises(RuntimeError, match="max_jobs_per_node"):
            eng.run(goal="g", resume=True)
        dlog = (ws / "DECISION_LOG.jsonl").read_text(encoding="utf-8")
        assert "failed_max_jobs" in dlog
        assert eng.ctx.workspace_dir / "phases" / "n1" / "JOB_HANDLE.yaml"
        handle = load_job_handle(ws / "phases" / "n1" / "JOB_HANDLE.yaml")
        _wait_until(lambda: not _pid_is_alive(int(handle.job_id)))
        return

    plan = eng.run(goal="g", resume=True)
    assert plan is not None and plan.is_complete()
    assert attempts == 2
    dlog = (ws / "DECISION_LOG.jsonl").read_text(encoding="utf-8")
    if case == "failure":
        assert "job_failed" in dlog
    else:
        assert "job_timed_out" in dlog


def test_invalidation_cancels_awaiting_job_process_group(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    make_plan(
        ws,
        [
            DagNode(id="a", name="A", description="A", deliverables=["a.json"]),
            DagNode(id="b", name="B", description="B", deliverables=["b.json"]),
        ],
    )
    calls = {"a": 0, "b": 0}
    detached_pids: list[int] = []

    def impl(role_prompt, ctx: WorkspaceContext, skills, mcps) -> AgentResult:
        pdir = ws / "phases" / ctx.node_id
        calls[ctx.node_id] += 1
        if ctx.node_id == "a":
            if calls["a"] == 1:
                r = _run_detach_cli(ws, "a", [sys.executable, "-c", "import time; time.sleep(20)"])
                assert r.exit_code == 0
                h = load_job_handle(pdir / "JOB_HANDLE.yaml")
                detached_pids.append(int(h.job_id))
                return AgentResult(success=True, summary="submitted a")
            (pdir / "a.json").write_text("{}", encoding="utf-8")
            (pdir / "smoke_test.log").write_text("ok", encoding="utf-8")
            return AgentResult(success=True, summary="fixed a synchronously")

        (pdir / "b.json").write_text("{}", encoding="utf-8")
        (pdir / "smoke_test.log").write_text("ok", encoding="utf-8")
        return AgentResult(success=True, summary="ran b")

    def rev(role_prompt, ctx: WorkspaceContext, skills, mcps) -> AgentResult:
        if ctx.node_id == "b" and calls["b"] == 1:
            write_ticket(
                ws,
                ticket_id="T-INV",
                source_node="b",
                target_node="a",
                invalidates_outputs=True,
            )
            write_review(ws, "b", "REGRESSED")
            return AgentResult(success=True, summary="regress a", metadata={"verdict": "regressed"})
        write_review(ws, ctx.node_id, "APPROVED")
        return AgentResult(success=True, summary="ok", metadata={"verdict": "approved"})

    eng = make_engine(ws, handlers={"implementer": impl, "adversarial_reviewer": rev})
    eng._poll_sleep_fn = lambda _: time.sleep(0.02)
    plan = eng.run(goal="g", resume=True)
    assert plan is not None and plan.is_complete()
    assert len(detached_pids) == 1
    assert not _pid_is_alive(detached_pids[0])

    # LocalJobBackend.cancel skips signaling when .exit already exists.
    done_exit = ws / "phases" / "a" / "already.exit"
    done_exit.write_text("0\n", encoding="utf-8")
    assert LocalJobBackend().cancel(
        JobHandle(
            backend="local",
            job_id=str(os.getpid()),
            event_log="phases/a/already.exit",
            stdout_glob="",
        ),
        ws,
        "a",
    )


def test_tampered_job_handle_paths_and_non_wrapper_cancel_refused(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "phases" / "n1").mkdir(parents=True)
    (ws / "phases" / "n2").mkdir(parents=True)
    (ws / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")
    fake_zero = ws / "fake_zero.exit"
    fake_zero.write_text("0\n", encoding="utf-8")

    # _resolve_phase_path enforces workspace/phases/<node>/ containment.
    assert _resolve_phase_path(ws, "n1", "phases/n1/job_1.exit") is not None
    for bad_path in ("", "/etc/passwd", "../secret.txt", "phases/n2/other.exit", "phases/n1"):
        assert _resolve_phase_path(ws, "n1", bad_path) is None

    # Finding 2: tampered JOB_HANDLE.yaml paths are ignored in favor of commands.jsonl record.
    gate_file = ws / "phases" / "n1" / "stop_gate"
    child_code = (
        f"import pathlib, time; g = pathlib.Path({str(gate_file)!r}); "
        "t = time.monotonic() + 5.0\n"
        "while not g.exists() and time.monotonic() < t: time.sleep(0.02)"
    )
    res = _run_detach_cli(ws, "n1", [sys.executable, "-c", child_code])
    assert res.exit_code == 0, res.output
    real_handle = load_job_handle(ws / "phases" / "n1" / "JOB_HANDLE.yaml")
    tampered = real_handle.model_copy(
        update={"event_log": "../../fake_zero.exit", "stdout_glob": "**/*"}
    )
    save_job_handle(tampered, ws / "phases" / "n1" / "JOB_HANDLE.yaml")

    msgs: list[str] = []
    eng = make_engine(ws, progress=msgs.append)
    try:
        trusted, poll_res, timed_out = eng.jobs.poll_node("n1")
        assert timed_out is False and poll_res.state == "running"
        assert trusted is not None and trusted.event_log == real_handle.event_log
        logs = eng.jobs.fetch_logs("n1", trusted)
        assert "TOP_SECRET" not in logs
    finally:
        gate_file.write_text("go", encoding="utf-8")
        _wait_until((ws / real_handle.event_log).is_file)

    # Finding 3: forged commands.jsonl + handle pointing to a non-wrapper process is refused.
    decoy = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(10)"], start_new_session=True
    )
    try:
        decoy_exit = "phases/n2/forged.exit"
        (ws / "phases" / "n2" / "commands.jsonl").write_text(
            json.dumps(
                {
                    "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
                    "kind": "run_detached",
                    "node_id": "n2",
                    "backend": "local",
                    "job_id": str(decoy.pid),
                    "event_log": decoy_exit,
                    "stdout_glob": "",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        save_job_handle(
            JobHandle(
                backend="local",
                job_id=str(decoy.pid),
                event_log=decoy_exit,
                stdout_glob="",
            ),
            ws / "phases" / "n2" / "JOB_HANDLE.yaml",
        )
        eng.jobs.cancel_node("n2")
        assert _pid_is_alive(decoy.pid)
        assert any("refusing cancel()" in m and "wrapper" in m for m in msgs)
    finally:
        decoy.terminate()
        decoy.wait(timeout=3)


def test_blinded_remote_uri_prefix_and_aliases_guard(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    phase_dir = ws / "phases" / "sel"
    phase_dir.mkdir(parents=True)
    mount_dir = tmp_path / "eos_cms" / "store" / "data" / "Run2024C" / "Muon0"
    mount_dir.mkdir(parents=True)
    blinded_local = mount_dir / "nano.root"
    blinded_local.write_bytes(b"root")

    manifest = AnalysisInput(
        goal="g",
        datasets=[
            DatasetInput(
                path="root://cms-xrd-global.cern.ch//store/data/Run2024C/Muon0",
                aliases=[
                    "root://eoscms.cern.ch//eos/cms/store/data/Run2024C/Muon0",
                    str(mount_dir),
                ],
                blinded=True,
            )
        ],
    )
    eng = make_engine(ws)
    eng._register_data_targets(manifest)
    digests = eng.ctx.blinded_digests()

    assert eng.ctx.is_blinded_path("root://cms-xrd-global.cern.ch/store/data/Run2024C/Muon0/00.root")
    assert not eng.ctx.is_blinded_path("root://other-host.cern.ch//store/data/Run2024C/Muon0/00.root")

    for bad_arg in (
        "root://cms-xrd-global.cern.ch//store/data/Run2024C/Muon0/RAW/001.root",
        "root://eoscms.cern.ch/eos/cms/store/data/Run2024C/Muon0/nano.root",
        str(blinded_local),
    ):
        res = _run_detach_cli(
            ws,
            "sel",
            [sys.executable, "-c", "print('should not run')", bad_arg],
            blinded_digests=digests,
        )
        assert res.exit_code == 2

    ev = evaluate_tier1(
        node=DagNode(id="sel", name="Sel", description="d", deliverables=[]),
        agent_result=AgentResult(success=True, summary="ok"),
        phase_dir=phase_dir,
        mode="autonomous",
    )
    assert ev.decision == GateDecision.HALT_HUMAN_GATE
    assert "blinding_violation" in ev.findings

    # Different host sharing path component or visible MC dataset is allowed.
    for ok_arg in (
        "root://other-host.cern.ch//store/data/Run2024C/Muon0/001.root",
        "root://cms-xrd-global.cern.ch//store/mc/Run3/DYJets.root",
    ):
        res = _run_detach_cli(
            ws,
            "sel",
            [sys.executable, "-c", "print('allowed')", ok_arg],
            blinded_digests=digests,
        )
        assert res.exit_code == 0
        h = load_job_handle(phase_dir / "JOB_HANDLE.yaml")
        _wait_until((ws / h.event_log).is_file)
