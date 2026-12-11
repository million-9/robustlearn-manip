"""Unsupported and malformed V2 contact-state regressions."""

from dataclasses import replace

import numpy as np
import pytest

from robustlearn.dagger_recovery_state import RecoveryContact
from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE
from robustlearn.v2_execution import V2ExecutionRuntime
from robustlearn.v2_expert import V2ScreenedExpert
from robustlearn.v2_observation import build_observation


def synthetic_contact(
    normal_force_n: float,
    *,
    peg_fixture_contact: bool = True,
) -> RecoveryContact:
    return RecoveryContact(
        geom1_id=1,
        geom2_id=2,
        geom1_name="synthetic_peg",
        geom2_name="synthetic_fixture",
        body1_name="synthetic_body_1",
        body2_name="synthetic_body_2",
        distance_m=-0.00001,
        normal_force_n=normal_force_n,
        tangential_force_n=0.0,
        force_magnitude_n=normal_force_n,
        peg_fixture_contact=peg_fixture_contact,
    )


@pytest.mark.parametrize(
    "case",
    [
        "negative_force",
        "nonfinite_force",
        "inconsistent_magnitude",
        "unintended_loaded_contact",
        "unsupported_peg_load",
    ],
)
def test_rejected_contact_is_action_free(
    case: str,
) -> None:
    env = PandaInsertionEnv(
        config=DEEP_INSERTION_PROFILE.task_config()
    )

    try:
        runtime = V2ExecutionRuntime(env)

        boundary = runtime.reset(seed=139990)

        if case == "negative_force":
            contact = synthetic_contact(-1.0)

        elif case == "nonfinite_force":
            contact = synthetic_contact(float("nan"))

        elif case == "inconsistent_magnitude":
            contact = replace(
                synthetic_contact(1.0),
                force_magnitude_n=2.0,
            )

        elif case == "unintended_loaded_contact":
            contact = synthetic_contact(
                1.0,
                peg_fixture_contact=False,
            )

        elif case == "unsupported_peg_load":
            contact = synthetic_contact(26.0)

        else:
            raise AssertionError("Unknown test condition")

        telemetry = replace(
            boundary.telemetry,
            transition=replace(
                boundary.telemetry.transition,
                contacts=(contact,),
            ),
        )

        modified = replace(
            boundary,
            telemetry=telemetry,
            observation=build_observation(telemetry),
        )

        expert = V2ScreenedExpert.from_actuator_context(
            runtime.actuator_context
        )

        data = env.simulation.data

        before = (
            data.qpos.copy(),
            data.qvel.copy(),
            data.ctrl.copy(),
            data.sensordata.copy(),
        )

        time_before = float(data.time)

        label = expert.query(modified)

        assert not label.has_candidate
        assert label.absolute_target_rad is None
        assert label.represented_action_rad is None
        assert not label.accepted_for_training

        if case == "unsupported_peg_load":
            assert label.screening_eligible is False
            assert label.screening_reasons

        else:
            assert label.reason.startswith(
                "invalid_expert_boundary:"
            )

        for expected, actual in zip(
            before,
            (
                data.qpos,
                data.qvel,
                data.ctrl,
                data.sensordata,
            ),
            strict=True,
        ):
            np.testing.assert_array_equal(
                expected,
                actual,
            )

        assert float(data.time) == time_before

    finally:
        env.close()
