"""Observation, decision, execution and confirmation for a single policy session."""
from __future__ import annotations

from collections import deque
from time import monotonic

import numpy as np

from reham.execution.engine import ExecutionEngine
from .actions import ProtocolRepairError
from .finish import Finish, review_evidence
from .llm import AstraError


def _handle_stagnation(session, rb, consecutive_turns: int, feedback: dict):
    """Advance settle_hold on >=3 stagnant turns; if hold is refused at a limit, warn and cap at 8 turns."""
    if consecutive_turns < 3:
        return None, consecutive_turns
    rem = session.budget.steps_left
    if rem is not None and rem <= 0:
        return "step_budget", 0
    ticks = min(15, rem) if rem is not None else 15
    before = int(rb.steps)
    if hasattr(session.motion, "settle_hold"):
        session.motion.settle_hold(ticks)
    if int(rb.steps) > before:
        return None, 0
    if consecutive_turns >= 8:
        return "step_budget", consecutive_turns
    feedback["stagnation_warning"] = (
        "Holding in place could not advance physical steps at the current joint or contact limit; "
        "issue an s=exec backoff or recovery move now instead of repeating zero-step queries."
    )
    return None, consecutive_turns


def run_episode(session, initial):
    h, rb = session.h, session.h.rb
    engine = ExecutionEngine(session, Finish())
    history = deque(maxlen=session.policy.history_size)
    tools = deque(maxlen=session.policy.tool_history_size)
    feedback = dict(kind="initial", reason="initial_observation")
    prior_error, frames = None, initial
    consecutive_zero_step_turns = 0
    while True:
        if reason := session.budget.stop(request=True):
            if engine.finish.reviewed:
                return engine.finish._end(h, reason)[0]
            return reason
        turn_start_step = int(rb.steps)
        turn_start_eef = (
            np.asarray(rb.eef_pose()[1], dtype=float).copy()
            if callable(getattr(rb, "eef_pose", None))
            else None
        )
        rb.step_queue, rb.step_segment_id, rb.step_candidate_index = len(h.astra.calls) + 1, None, None
        rb.step_phase = "observation"
        exposure = engine.local.take_exposure()
        if exposure is not None:
            frames, captured = exposure
        else:
            if h.astra.calls:
                frames = session.capture()
            captured = monotonic()
            session.observe(frames)
        if feedback["reason"] == "finish_settle_review":
            extra = review_evidence(session.motion, engine.grasp.last_open)
            if extra:
                feedback.update(extra)
                h.log("settle_evidence", **extra)
        timing = dict(wall_s=h.elapsed(), model_s=h.timing.get("model", 0.), tool_s=h.timing.get("measure", 0.))
        for item in tools:
            item["age_at_model_request_s"] = round(captured - item["captured_at_s"], 3)
        context = dict(feedback=feedback, current_segment=None, queue_remaining=engine.pending,
                       segment_history=list(history), gripper_command=session.motion.gripper_command,
                       obstacle_map=engine.obstacles.snapshot(), tool_results=list(tools), timing=timing)
        try:
            answer, batch, measured = session.decide(frames, context, captured)
        except ProtocolRepairError as exc:
            prior_stop = (
                feedback
                if feedback.get("kind") == "execution_feedback"
                else feedback.get("prior_interruption")
            )
            feedback = dict(kind="protocol_error", reason=str(exc), repair=exc.evidence)
            if prior_stop is not None:
                feedback["prior_interruption"] = prior_stop
            h.repairs = getattr(h, "repairs", 0) + 1
            h.log("v3_protocol_repair", feedback=feedback)
            if getattr(session.policy, "eval_mode", "unlimited") == "self_report" and prior_error == str(exc):
                h.finished = False
                return "blocked"
            consecutive_zero_step_turns += 1
            eff_turns = max(3, consecutive_zero_step_turns) if prior_error == str(exc) else consecutive_zero_step_turns
            stop_reason, consecutive_zero_step_turns = _handle_stagnation(session, rb, eff_turns, feedback)
            if stop_reason:
                return stop_reason
            prior_error = str(exc)
            continue
        except AstraError as exc:
            h.model_error = exc
            h.log("v3_model_error", reason=str(exc), code=exc.code)
            status = {"budget": "call_budget", "call_budget": "call_budget", "step_budget": "step_budget",
                      "timeout": "timeout", "cap_model_calls": "cap_model_calls"}.get(exc.code, "model_error")
            if engine.finish.reviewed:
                return engine.finish._end(h, status)[0]
            return status
        prior_error = None
        queue = len(h.astra.calls)
        h.program = answer
        h.log("v3_contract", queue=queue, answer=answer)
        eval_mode = getattr(session.policy, "eval_mode", "unlimited")
        if batch.status in ("blocked", "finish"):
            if eval_mode == "self_report":
                if batch.status == "blocked":
                    h.finished = False
                    return "blocked"
                status, feedback = engine.finish.decide(session, frames, engine.grasp)
                if status:
                    return status
                h.log("v3_finish_settle_review", queue=queue, feedback=feedback)
                continue
            rem = session.budget.steps_left
            if rem is not None and rem <= 0:
                return "step_budget"
            ticks = min(30, rem) if rem is not None else 30
            if hasattr(session.motion, "settle_hold"):
                session.motion.settle_hold(ticks)
            feedback = dict(
                kind="execution_feedback",
                reason="keep_working_until_budget",
                note="Early exit is disabled; episode is still active, so inspect unmet conditions and execute a new recovery or correction.",
            )
            continue
        measurements = []
        if measured is not None:
            measurements = measured["results"]
            tools.append(measured)
            h.timing["measure"] = h.timing.get("measure", 0.) + measured["elapsed_s"]
            h.log("v3_measure", queue=queue, result=measured, inline=batch.status == "execute")
            if batch.status == "measure":
                consecutive_zero_step_turns += 1
                prior_stop = (
                    feedback
                    if feedback.get("kind") == "execution_feedback"
                    else feedback.get("prior_interruption")
                )
                feedback = dict(kind="measurement_result", reason="requested_measurements_returned",
                                frame_id=frames.step, status=measured["status"],
                                request_ids=[m["id"] for m in measurements])
                if prior_stop is not None:
                    feedback["prior_interruption"] = prior_stop
                stop_reason, consecutive_zero_step_turns = _handle_stagnation(
                    session, rb, consecutive_zero_step_turns, feedback
                )
                if stop_reason:
                    return stop_reason
                continue
        status, feedback = engine.execute(batch, queue, measurements, history)
        if status:
            return status
        steps_advanced = int(rb.steps) - turn_start_step
        eef_moved = (
            float(np.linalg.norm(np.asarray(rb.eef_pose()[1], dtype=float) - turn_start_eef))
            if (turn_start_eef is not None and callable(getattr(rb, "eef_pose", None)))
            else (1.0 if steps_advanced > 0 else 0.0)
        )
        if steps_advanced == 0 or (steps_advanced <= 4 and eef_moved < 0.004):
            consecutive_zero_step_turns += 1
            stop_reason, consecutive_zero_step_turns = _handle_stagnation(
                session, rb, consecutive_zero_step_turns, feedback
            )
            if stop_reason:
                return stop_reason
        else:
            consecutive_zero_step_turns = 0
