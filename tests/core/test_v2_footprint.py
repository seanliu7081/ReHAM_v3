"""Fit is an explicit bounded change to one carry and a check before release."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.agent.actions import ProtocolRepairError, compile_batch
from reham.execution.footprint import Destination, fit_footprint
from reham.execution.ownership import StaticScene
from reham.geometry import quat_wxyz_to_mat


CARRY = "T fit=.020,.038 @bin+0,0,.2 q=1,0,0,0 obj=Blue cup"
DOWN = "C d 0,0,-.02 keep obj=Blue cup"
OPEN = "open obj=Blue cup"
ANCHORS = {"bin": dict(xyz_m=[.3, .4, .3], frame_id=2)}
YAW = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
CLOUD = np.array([[-.012, -.004, .020], [.048, -.004, .020],
                  [.048, .012, -.010], [-.012, .012, -.010]])


def batch(*ops):
    raw = dict(s="exec", why="place", meas=[], ops=list(ops), boxes=None)
    return compile_batch(raw, frame_id=3, views={}, active_anchors=ANCHORS)[1]


def test_fit_survives_parsing_binding_and_pending_intent():
    proposal = batch(CARRY, DOWN, DOWN, OPEN + " @rel")
    intent = proposal.actions[0].candidates[0].pending()
    assert intent["fit_half_m"] == [.020, .038]
    assert intent["reference"] == "anchor" and intent["source_frame_id"] == 2
    assert intent["offset_xyz_m"] == [0., 0., .2]
    assert "fit_half_m" not in proposal.segments[1]["candidates"][0]
    absolute = batch("T fit=.10, .11 .3,.4,.5 obj=Blue cup", OPEN)
    assert absolute.segments[0]["candidates"][0]["fit_half_m"] == [.10, .11]


@pytest.mark.parametrize("ops", [
    ("C fit=.1,.1 0,0,0 obj=Blue cup", OPEN),
    ("T fit=.1,.1 d 0,0,0 obj=Blue cup", OPEN),
    ("T fit=.1 0,0,0 obj=Blue cup", OPEN),
    ("T fit=nan,.1 0,0,0 obj=Blue cup", OPEN),
    ("T fit=0,.1 0,0,0 obj=Blue cup", OPEN),
    ("T fit=.1,-.1 0,0,0 obj=Blue cup", OPEN),
    ("T fit=.1,1.01 0,0,0 obj=Blue cup", OPEN),
    ("T fit=.1,.1 0,0,0", "open"),
    ("T 0,0,.2 obj=Blue cup fit=.020,.038", OPEN),
    ("T 0,0,0 | " + CARRY, OPEN),
    (CARRY + " @obs", OPEN),
    (CARRY, DOWN),
    (CARRY, "open obj=other"),
    (CARRY, "wait 1 obj=Blue cup", OPEN),
    (CARRY, "C d .001,0,-.02 obj=Blue cup", OPEN),
    (CARRY, "C d 0,0,.02 obj=Blue cup", OPEN),
    (CARRY, "C d 0,0,-.02 down0 obj=Blue cup", OPEN),
    (CARRY, DOWN + " @obs", OPEN),
    (CARRY, "open | open obj=Blue cup"),
])
def test_invalid_fit_rejects_whole_proposal(ops):
    with pytest.raises(ProtocolRepairError) as exc:
        batch(*ops)
    assert exc.value.evidence["no_candidate_executed"]


def test_rotation_projection_preserves_the_feasible_axis_and_covers_uncertainty():
    half = np.array([.020, .038])
    assert fit_footprint(CLOUD, np.eye(3), half, .005)["status"] == "infeasible"
    report = fit_footprint(CLOUD, YAW, half, .005)
    assert report["status"] == "adjust"
    np.testing.assert_allclose(report["correction_m"], [0., -.018])
    corrected = (CLOUD @ YAW.T)[:, :2] + report["correction_m"]
    assert np.all(abs(corrected) + .005 <= half)
    # Tilt projects the Z span into X. Projecting only the site's XY would miss it.
    pitch = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    assert fit_footprint(CLOUD, pitch, [.019, .1], .005)["status"] == "infeasible"


def test_exact_boundary_roundoff_does_not_hide_a_real_overhang():
    points = [[-.010, 0, 0], [.010, 0, 0], [0, .01, 0]]
    report = fit_footprint(points, np.eye(3), [.015, .015], .005)
    assert report["status"] == "fits" and report["correction_m"] == [0., 0.]
    assert fit_footprint(points, np.eye(3), [.014999, .015], .005)["status"] == "infeasible"


@pytest.mark.parametrize("points,rotation", [
    (CLOUD[:2], YAW), (CLOUD * np.nan, YAW), (CLOUD, np.eye(2)), (CLOUD, np.zeros((3, 3))),
])
def test_missing_or_invalid_geometry_cannot_establish_fit(points, rotation):
    assert fit_footprint(points, rotation, [.1, .1], .005)["status"] == "unobserved"


def rig():
    log = []
    rb = NS(step_queue=2, gap=.025, R=np.eye(3), p=np.zeros(3))
    rb.eef_pose = lambda: (rb.R, rb.p)
    rb.finger_opening = lambda: rb.gap
    h = NS(rb=rb, held=7, objects={7: NS(name="blue_cup")},
           checker=NS(attached=NS(oid=7, pts_site=CLOUD.copy())),
           log=lambda event, **row: log.append(dict(event=event, **row)))
    bridge = NS(site_rotation=lambda q: quat_wxyz_to_mat(q) @ YAW)
    m = NS(h=h, rb=rb, bridge=bridge, gripper_command="close", trace_ladder={"perception": .005},
           _refresh=lambda: None, _at_stop=lambda gap: gap <= .002, holds_object=lambda: True)
    scene = StaticScene(h, NS(views={}, dt_s=.05), ANCHORS)
    return m, scene.bind(batch(CARRY, DOWN, OPEN), []), log


def test_one_adjustment_to_bound_carry_then_recheck_against_original_center():
    m, (carry, down, opening), log = rig()
    dest = Destination()
    plan, refusal = dest.prepare(m, carry)
    assert refusal is None
    action = plan["candidates"][0]
    np.testing.assert_allclose(action["xyz_m"], [.3, .382, .5])
    assert action["quaternion_wxyz"] == [1., 0., 0., 0.]
    assert carry["candidates"][0]["xyz_m"] == [.3, .4, .5]
    assert dest.prepare(m, down) == (down, None)
    m.rb.R, m.rb.p = YAW, np.array([.3, .382, .48])
    assert dest.prepare(m, opening) == (opening, None)
    assert [(x["phase"], x["status"]) for x in log] == [("carry", "adjust"), ("open", "fits")]
    assert all(x["center_xy_m"] == [.3, .4] for x in log)
    json.dumps(log, allow_nan=False)
    # A later ordinary open cannot inherit the earlier transfer's bounds.
    assert dest.prepare(None, opening) == (opening, None)


@pytest.mark.parametrize("change", ["drift", "tilt", "new_extent", "stop", "invalid_gap", "lost", "changed_owner"])
def test_preopen_rejects_changed_fit_without_inserting_corrective_motion(change):
    m, (carry, _, opening), log = rig()
    dest = Destination()
    assert dest.prepare(m, carry)[1] is None
    m.rb.R, m.rb.p = YAW, np.array([.3, .382, .48])

    def fresh_observation():
        if change == "drift":
            m.rb.p[1] += .004
        elif change == "tilt":
            m.rb.R = np.eye(3)
        elif change == "new_extent":
            m.h.checker.attached.pts_site[0, 0] -= .03
        elif change == "stop":
            m.rb.gap = 0.
        elif change == "invalid_gap":
            m.rb.gap = np.nan
        elif change == "lost":
            m.h.checker.attached = None
        else:
            m.h.held = m.h.checker.attached.oid = 8
            m.h.objects[8] = NS(name="blue_cup")

    m._refresh = fresh_observation
    plan, refusal = dest.prepare(m, opening)
    assert plan is opening and refusal["reason"] == "placement_fit_unconfirmed"
    assert refusal["actions"] == 0 and refusal["require_reobserve"]
    assert log[-1]["phase"] == "open" and log[-1]["status"] != "fits"
    json.dumps(log, allow_nan=False)


def test_missing_anchor_uses_normal_rejection_and_unspecified_fit_is_inert():
    dest = Destination()
    missing = StaticScene(NS(rb=None), NS(views={}, dt_s=.05), {}).bind(batch(CARRY, OPEN), [])[0]
    assert dest.prepare(None, missing) == (missing, None)
    ordinary = batch("T .1,.2,.3 obj=Blue cup", OPEN).segments[0]
    assert dest.prepare(None, ordinary) == (ordinary, None)


def test_wrong_named_payload_does_not_start_transfer():
    m, (carry, _, _), log = rig()
    m.h.objects[7].name = "other"
    _, refusal = Destination().prepare(m, carry)
    assert refusal["reason"] == "placement_fit_unconfirmed" and refusal["actions"] == 0
    assert log[-1]["status"] == "unobserved"
