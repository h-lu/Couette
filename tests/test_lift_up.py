import numpy as np
import pytest

from couette.models.lift_up import LiftUpModel, LiftUpParameters


def test_lift_up_matches_closed_form_peak() -> None:
    model = LiftUpModel(LiftUpParameters(0.02, 2.5, 0.004))
    assert model.peak_time() == pytest.approx(20.0)
    assert model.peak_streak() == pytest.approx(0.004 / (np.e * 0.02 * 2.5))
    assert model.streak(np.array([model.peak_time()]))[0] == pytest.approx(
        model.peak_streak()
    )


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"nu": 0.0, "laplacian_eigenvalue": 1.0, "epsilon": 0.1}, "nu"),
        (
            {"nu": 0.1, "laplacian_eigenvalue": 0.0, "epsilon": 0.1},
            "laplacian_eigenvalue",
        ),
        ({"nu": 0.1, "laplacian_eigenvalue": 1.0, "epsilon": -0.1}, "epsilon"),
    ],
)
def test_lift_up_rejects_invalid_parameters(
    kwargs: dict[str, float], field: str
) -> None:
    with pytest.raises(ValueError, match=field):
        LiftUpParameters(**kwargs)


def test_lift_up_rejects_negative_times() -> None:
    model = LiftUpModel(LiftUpParameters(0.1, 1.0, 0.01))
    with pytest.raises(ValueError, match="times"):
        model.roll(np.array([-1.0, 0.0]))
