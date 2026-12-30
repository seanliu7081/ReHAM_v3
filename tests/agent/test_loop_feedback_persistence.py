"""Unit tests for diagnostic & interruption feedback persistence across s=meas and brake details."""
from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np

from reham.agent.actions import ProtocolRepairError, compile_batch
from reham.agent.budget import EpisodeBudget
from reham.agent.loop import run_episode
from reham.agent.policy import DEFAULT_POLICY
from reham.agent.protocol import AgentProtocol, Calibration
from reham.execution.engine import stop_details
from reham.execution.ownership import StaticScene
from reham.execution.steps import issue_step
from reham.perception.frames import Frame, FrameSet


def _reply(*ops, meas=(), status="exec"):
    return dict(s=status, ops=list(ops), meas=list(meas), boxes=None, why="diagnostic test")


class _HarnessPort:
    views = ("external", "wrist")

    def __init__(self, replies, results=()):
        self.replies = iter(replies)
        self.results = iter(results)
        self.contexts = []
        self.sent = []
        self.stops = 0
        rb = NS(
            steps=0,
            finger_opening=lambda: 0.032,
            eef_pose=lambda: (np.eye(3), np.array([0.3, 0.0, 0.14])),
            joint_vel=lambda: np.zeros(7),
            grip_cmd=1,
            model=NS(site_pose=lambda q: (np.eye(3)[None], np.array([[0.3, 0.0, 0.14]]))),
        )
        self.h = NS(
            rb=rb,
            held=1,
            ex=NS(_stop=self.stop),
            cm=None,
            max_wall_s=None,
            elapsed=lambda: 0.25,
            ledger=[],
            timing={},
            astra=NS(calls=[], effort="high"),
            finished=False,
            instruction="Lift the hammer cleanly.",
            seg=None,
            log=lambda event, **kw: None,
        )
        self.policy = replace(DEFAULT_POLICY, eval_mode="self_report")
        self.protocol = NS(active_anchors={}, measured_pose=lambda: [0.3, 0.0, 0.14, 1.0, 0.0, 0.0, 0.0, 0.6])
        self.motion = NS(
            gripper_command="close",
            set_obstacles=lambda value: None,
            run_segment=self.run_segment,
            clear_view_retract=lambda *a: None,
            settle_hold=lambda n: (n, None),
            _at_stop=lambda gap: gap <= 0.0005,
            holds_object=lambda: True,
        )
        self.budget = EpisodeBudget(self.h, 0.05)
        self.world = StaticScene(
            self.h,
            NS(views=dict(zip(self.views, self.views)), dt_s=0.05),
            self.protocol.active_anchors,
        )

    def capture(self):
        K = np.array([[100.0, 0.0, 64.0], [0.0, 100.0, 64.0], [0.0, 0.0, 1.0]])
        return FrameSet(
            self.views,
            [
                Frame(
                    name,
                    np.zeros((16, 16, 3), np.uint8),
                    np.full((16, 16), 0.25),
                    K,
                    np.eye(4),
                    np.zeros((16, 16), bool),
                    self.h.rb.steps,
                    np.zeros(9),
                    dt_s=0.05,
                )
                for name in self.views
            ],
        )

    def observe(self, frames):
        assert frames.step == self.h.rb.steps

    def decide(self, frames, context, captured):
        self.contexts.append(json.loads(json.dumps(context, allow_nan=False)))
        self.h.astra.calls.append({})
        raw = next(self.replies)
        if isinstance(raw, Exception):
            raise raw
        ans, parsed = compile_batch(
            raw,
            frame_id=frames.step,
            views={"external": (128, 128), "wrist": (128, 128)},
            active_anchors=self.protocol.active_anchors,
        )
        measured = self.measure(frames, parsed.measurements, captured) if parsed.measurements else None
        return ans, parsed, measured

    def measure(self, frames, requests, captured):
        return dict(
            results=[dict(id=r["id"], status="ok", point_world_m=[0.34, 0.02, 0.14]) for r in requests],
            status="ok",
            captured_at_s=captured,
            elapsed_s=0.02,
        )

    def stop(self, cm):
        self.stops += 1
        issue_step(self.h.rb, [0.0], lambda: None, phase="brake")
        self.h.rb.step_ledger.receipts[-1].post_status = "ok"
        return dict(brake_state="stopped", stop_speed_rad_s=0.0041)

    def run_segment(self, segment):
        self.sent.append(segment)
        result = dict(ok=True, reason="reached", actions=1, candidate=0)
        result.update(next(self.results))
        for _ in range(result["actions"]):
            issue_step(self.h.rb, [0.0], lambda: None)
            self.h.rb.step_ledger.receipts[-1].post_status = "ok"
        return result


def test_stop_details_extracts_nested_brake_and_dynamic_diagnostics():
    raw_result = dict(
        ok=False,
        reason="segment_stall",
        actions=6,
        candidate=0,
        target_xyz_m=[0.3, 0.0, 0.2],
        brake=dict(
            brake_state="stopped",
            stop_speed_rad_s=np.float64(0.01178),
            hold_reason="torque_guard",
        ),
        detail=dict(
            estimated_weight_n=np.float64(9.64231),
            torque_change_world_nm=np.array([0.14321, -0.41239, 0.00112]),
            heavy_end_dir_world=(0.92847, 0.37139, 0.0),
            stall_cause="tipping_torque",
            unrelated_nested=dict(ignored=True),
            long_trajectory=[1.0, 2.0, 3.0, 4.0],
        ),
    )
    summary = stop_details(raw_result)
    assert summary == dict(
        brake_state="stopped",
        stop_speed_rad_s=0.0118,
        hold_reason="torque_guard",
        estimated_weight_n=9.6423,
        torque_change_world_nm=[0.1432, -0.4124, 0.0011],
        heavy_end_dir_world=[0.9285, 0.3714, 0.0],
        stall_cause="tipping_torque",
    )
    json.dumps(summary, allow_nan=False)


def test_prior_interruption_persists_across_s_meas_and_protocol_repair(monkeypatch):
    monkeypatch.setattr(
        "reham.execution.engine.execute_segment",
        lambda motion, segment, **kwargs: motion.run_segment(segment),
    )
    stall_result = dict(
        ok=False,
        reason="segment_stall",
        actions=3,
        detail=dict(
            estimated_weight_n=8.75,
            torque_change_world_nm=[0.08, -0.36, 0.0],
            heavy_end_dir_world=[0.95, 0.31, 0.0],
            stall_cause="tipping_torque",
        ),
    )
    port = _HarnessPort(
        replies=[
            _reply("C d 0,0,0.06 obj=hammer @held", "T 0.4,0.0,0.28 yaw_free obj=hammer"),
            _reply(status="meas", meas=["com_pt: external 40,50"]),
            ProtocolRepairError("contract: bad draft"),
            _reply(status="meas", meas=["com_pt2: wrist 32,32"]),
            _reply("wait 1"),
            _reply(status="block"),
        ],
        results=[stall_result, dict(ok=True, reason="wait_elapsed", actions=1)],
    )
    assert run_episode(port, port.capture()) == "blocked"
    assert port.stops == 1

    # Turn 2 context: direct execution_feedback from stalled lift
    exec_fb = port.contexts[1]["feedback"]
    assert exec_fb["kind"] == "execution_feedback"
    assert exec_fb["reason"] == "segment_stall"
    assert exec_fb["evidence"]["brake"]["brake_state"] == "stopped"
    assert port.contexts[1]["segment_history"][0]["stop"] == dict(
        brake_state="stopped",
        stop_speed_rad_s=0.0041,
        estimated_weight_n=8.75,
        torque_change_world_nm=[0.08, -0.36, 0.0],
        heavy_end_dir_world=[0.95, 0.31, 0.0],
        stall_cause="tipping_torque",
    )

    # Turn 3 context (after first s=meas): measurement_result retains prior_interruption!
    meas_fb_1 = port.contexts[2]["feedback"]
    assert meas_fb_1["kind"] == "measurement_result"
    assert meas_fb_1["request_ids"] == ["com_pt"]
    assert meas_fb_1["prior_interruption"] == exec_fb

    # Turn 4 context (after protocol repair) and Turn 5 context (after second s=meas): still preserved!
    repair_fb = port.contexts[3]["feedback"]
    assert repair_fb["kind"] == "protocol_error"
    assert repair_fb["prior_interruption"] == exec_fb

    meas_fb_2 = port.contexts[4]["feedback"]
    assert meas_fb_2["kind"] == "measurement_result"
    assert meas_fb_2["request_ids"] == ["com_pt2"]
    assert meas_fb_2["prior_interruption"] == exec_fb

    # Verify AgentProtocol.request public-boundary filtering accepts prior_interruption cleanly.
    port.h.model_call = Mock(return_value=(dict(s="block", why="done", meas=[], ops=[], boxes=None), {}))
    proto = AgentProtocol(
        port.h,
        Calibration(np.eye(3), {"nominal_open_inner_gap_m": 0.08}, {"external": "external", "wrist": "wrist"}, 0.05),
    )
    proto.request(port.capture(), {"feedback": meas_fb_2, "segment_history": port.contexts[4]["segment_history"]})
    wire_payload = json.loads(port.h.model_call.call_args.args[2][0]["text"])
    assert wire_payload["context"]["feedback"]["prior_interruption"]["reason"] == "segment_stall"
    assert wire_payload["context"]["feedback"]["prior_interruption"]["evidence"]["detail"]["heavy_end_dir_world"] == [
        0.95,
        0.31,
        0.0,
    ]

    # Turn 6 context (after new s=exec wait 1): fresh execution_feedback replaces old interruption.
    after_exec_fb = port.contexts[5]["feedback"]
    assert after_exec_fb["kind"] == "execution_feedback"
    assert after_exec_fb["reason"] == "batch_complete"
    assert "prior_interruption" not in after_exec_fb


def test_initial_s_meas_has_no_prior_interruption(monkeypatch):
    monkeypatch.setattr(
        "reham.execution.engine.execute_segment",
        lambda motion, segment, **kwargs: motion.run_segment(segment),
    )
    port = _HarnessPort(
        replies=[
            _reply(status="meas", meas=["p0: external 12,18"]),
            _reply(status="block"),
        ],
    )
    assert run_episode(port, port.capture()) == "blocked"
    fb = port.contexts[1]["feedback"]
    assert fb["kind"] == "measurement_result"
    assert "prior_interruption" not in fb


def test_tube_exit_surfaces_top_level_brake_without_duplicate_stop(monkeypatch):
    monkeypatch.setattr(
        "reham.execution.engine.execute_segment",
        lambda motion, segment, **kwargs: motion.run_segment(segment),
    )
    tube_stop = dict(
        ok=False,
        reason="tube_exit",
        actions=2,
        detail=dict(
            brake_state="stopped",
            brake_ticks=2,
            stop_speed_rad_s=0.0068,
            hold_reason="tracking_guard",
            tracking_clear=False,
            tube=0.005,
        ),
    )
    port = _HarnessPort(
        replies=[
            _reply("T 0.35,0.05,0.26 yaw_free obj=hammer"),
            _reply(status="block"),
        ],
        results=[tube_stop],
    )
    assert run_episode(port, port.capture()) == "blocked"
    # Trajectory already stopped under its own certified guard, so h.ex._stop must not run again.
    assert port.stops == 0
    fb = port.contexts[1]["feedback"]
    assert fb["reason"] == "tube_exit"
    assert fb["evidence"]["brake"] == dict(
        brake_state="stopped",
        brake_ticks=2,
        stop_speed_rad_s=0.0068,
        hold_reason="tracking_guard",
    )
    assert port.contexts[1]["segment_history"][0]["stop"] == dict(
        brake_state="stopped",
        stop_speed_rad_s=0.0068,
        hold_reason="tracking_guard",
    )
