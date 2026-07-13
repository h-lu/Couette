"""Exact-H2 optimization of oblique-wave Reynolds-stress roll forcing."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

from couette.io import build_metadata, prepare_run_directory, write_csv, write_json
from couette.models.rnl import RNLParameters, RNLState, SingleStreamwiseModeRNL
from couette.numerics.hermite import (
    ComplexArray,
    HermiteFourierDiscretization,
)


def _integer(
    value: Any, name: str, *, minimum: int = 0
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or int(value) < minimum
    ):
        raise ValueError(f"{name} must be an integer at least {minimum}")
    return int(value)


def _nonzero_integer(value: Any, name: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or int(value) == 0
    ):
        raise ValueError(f"{name} must be a nonzero integer")
    return int(value)


def _discretization(raw: Any) -> HermiteFourierDiscretization:
    if not isinstance(raw, dict):
        raise ValueError("each discretization must be a mapping")
    quadrature_order = raw.get("quadrature_order")
    z_points = raw.get("z_points")
    return HermiteFourierDiscretization(
        hermite_modes=_integer(
            raw.get("hermite_modes"), "hermite_modes", minimum=2
        ),
        fourier_modes=_integer(
            raw.get("fourier_modes"), "fourier_modes"
        ),
        scale=float(raw.get("scale", 1.0)),
        quadrature_order=(
            None
            if quadrature_order is None
            else _integer(
                quadrature_order, "quadrature_order", minimum=1
            )
        ),
        z_points=(
            None
            if z_points is None
            else _integer(z_points, "z_points", minimum=1)
        ),
    )


def _hermite_tail_fraction(coefficients: ComplexArray, count: int) -> float:
    total = float(np.vdot(coefficients, coefficients).real)
    if total == 0.0:
        return 0.0
    tail = coefficients[..., -min(count, coefficients.shape[-1]) :]
    return float(np.vdot(tail, tail).real / total)


@dataclass(frozen=True)
class ObliquePairDiagnostics:
    """Diagnostics for one unit-H2 reflection-pair wave."""

    kappa: float
    h2: float
    l2: float
    relative_divergence: float
    coefficient_tail_fraction: float
    h2_output_tail_fraction: float
    forcing_tail_fraction: float
    doubled_mode_fraction: float
    mean_reality_defect: float


class ObliquePairRollForcingProblem:
    r"""Unit-H2 beta-pair problem with q_-beta = diag(1,1,-1) q_beta."""

    def __init__(
        self,
        model: SingleStreamwiseModeRNL,
        spanwise_mode: int,
        *,
        tail_modes: int = 8,
    ) -> None:
        if (
            isinstance(spanwise_mode, bool)
            or not isinstance(spanwise_mode, (int, np.integer))
            or int(spanwise_mode) == 0
        ):
            raise ValueError("spanwise_mode must be a nonzero integer")
        self.model = model
        self.spanwise_mode = int(spanwise_mode)
        self.tail_modes = _integer(tail_modes, "tail_modes", minimum=1)
        modes = model.discretization.z_mode_numbers
        positive = np.flatnonzero(modes == self.spanwise_mode)
        negative = np.flatnonzero(modes == -self.spanwise_mode)
        doubled = np.flatnonzero(modes == 2 * self.spanwise_mode)
        doubled_negative = np.flatnonzero(modes == -2 * self.spanwise_mode)
        if (
            positive.size != 1
            or negative.size != 1
            or doubled.size != 1
            or doubled_negative.size != 1
        ):
            raise ValueError(
                "the spanwise pair and its doubled Reynolds-stress modes "
                "must be retained"
            )
        self.positive_index = int(positive[0])
        self.negative_index = int(negative[0])
        self.doubled_indices = (int(doubled_negative[0]), int(doubled[0]))
        self._basis = model.wave_space.block_basis(self.positive_index)
        factor = model.discretization.scalar_h2_factors(model.alpha)[
            self.positive_index
        ]
        count = model.discretization.hermite_modes
        factored_basis = np.vstack(
            [
                factor @ self._basis[
                    component * count : (component + 1) * count
                ]
                for component in range(3)
            ]
        )
        gram = 2.0 * factored_basis.conj().T @ factored_basis
        eigenvalues, eigenvectors = eigh(gram)
        if (
            eigenvalues.size == 0
            or eigenvalues[0]
            <= np.finfo(float).eps * max(float(eigenvalues[-1]), 1.0)
        ):
            raise RuntimeError("the reduced H2 Gramian is not positive definite")
        self._inverse_sqrt_gram = (
            eigenvectors * eigenvalues[None, :] ** -0.5
        ) @ eigenvectors.conj().T
        self._sqrt_gram = (
            eigenvectors * eigenvalues[None, :] ** 0.5
        ) @ eigenvectors.conj().T
        self._h2_factor = np.asarray(factor, dtype=complex)

    @property
    def complex_dimension(self) -> int:
        """Return the complex dimension of the positive-beta nullspace."""
        return int(self._basis.shape[1])

    @property
    def real_dimension(self) -> int:
        """Return the real optimization dimension."""
        return 2 * self.complex_dimension

    def normalize_real_vector(self, vector: np.ndarray) -> np.ndarray:
        """Normalize a real encoding of one complex H2-whitened direction."""
        vector = np.asarray(vector, dtype=float)
        if vector.shape != (self.real_dimension,):
            raise ValueError(
                f"vector must have shape {(self.real_dimension,)}"
            )
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm == 0.0:
            raise ValueError("vector must be finite and nonzero")
        return np.asarray(vector / norm, dtype=float)

    def wave_from_vector(self, vector: np.ndarray) -> ComplexArray:
        """Map a real sphere direction to an exact unit-H2 reflection pair."""
        vector = self.normalize_real_vector(vector)
        dimension = self.complex_dimension
        direction = vector[:dimension] + 1j * vector[dimension:]
        reduced = self._inverse_sqrt_gram @ direction
        count = self.model.discretization.hermite_modes
        positive = (self._basis @ reduced).reshape(3, count)
        wave = np.zeros(self.model.tensor_shape, dtype=complex)
        wave[self.positive_index] = positive
        wave[self.negative_index] = positive
        wave[self.negative_index, 2] *= -1.0
        return np.asarray(wave, dtype=complex)

    def vector_from_positive(self, positive: ComplexArray) -> np.ndarray:
        """Embed a lower-order positive-beta block into this H2 sphere."""
        positive = np.asarray(positive, dtype=complex)
        if positive.ndim != 2 or positive.shape[0] != 3:
            raise ValueError("positive block must have shape (3, hermite modes)")
        count = self.model.discretization.hermite_modes
        if positive.shape[1] > count:
            raise ValueError("cannot transfer from a larger Hermite truncation")
        padded = np.zeros((3, count), dtype=complex)
        padded[:, : positive.shape[1]] = positive
        reduced = self._basis.conj().T @ padded.ravel()
        direction = self._sqrt_gram @ reduced
        vector = np.concatenate([direction.real, direction.imag])
        return self.normalize_real_vector(vector)

    def gaussian_vector(
        self, *, width: float = 1.0, crossflow_ratio: float = 1.0
    ) -> np.ndarray:
        """Return the normalized analytic Gaussian reflection-pair direction."""
        if not np.isfinite(width) or width <= 0.0:
            raise ValueError("width must be finite and positive")
        if not np.isfinite(crossflow_ratio):
            raise ValueError("crossflow_ratio must be finite")
        discretization = self.model.discretization
        y_nodes, weights, basis, _ = discretization.collocation()
        gaussian = (
            np.pi ** (-0.25)
            * np.exp(-0.5 * (y_nodes / width) ** 2)
            / np.sqrt(width)
        )
        wall_normal = basis.T @ (weights * gaussian)
        spanwise = crossflow_ratio * wall_normal
        beta = float(
            discretization.z_wavenumbers[self.positive_index]
        )
        streamwise = -(
            self.model.derivative @ wall_normal + 1j * beta * spanwise
        ) / (1j * self.model.alpha)
        positive = np.stack([streamwise, wall_normal, spanwise]).astype(complex)
        return self.vector_from_positive(positive)

    def roll_forcing(self, vector: np.ndarray) -> ComplexArray:
        """Return the projected mean forcing generated by one unit-H2 wave."""
        wave = self.wave_from_vector(vector)
        return np.asarray(
            self.model.mean_space.project(
                -self.model.reynolds_stress_divergence(wave)
            ),
            dtype=complex,
        )

    def kappa(self, vector: np.ndarray) -> float:
        """Return the L2 norm of the instantaneous cross-plane mean forcing."""
        forcing = self.roll_forcing(vector)
        return float(np.linalg.norm(forcing[:, 1:3, :]))

    def objective(self, vector: np.ndarray) -> float:
        """Return the negative quartic objective used by minimizers."""
        try:
            kappa = self.kappa(vector)
        except ValueError:
            return 0.0
        return -(kappa**2)

    def diagnostics(self, vector: np.ndarray) -> ObliquePairDiagnostics:
        """Evaluate normalization, resolution, symmetry, and forcing support."""
        wave = self.wave_from_vector(vector)
        zero = np.zeros(self.model.tensor_shape, dtype=complex)
        state = RNLState(mean=zero, wave=wave)
        forcing = self.roll_forcing(vector)
        roll = forcing[:, 1:3, :]
        roll_squared = float(np.vdot(roll, roll).real)
        doubled = roll[list(self.doubled_indices)]
        doubled_squared = float(np.vdot(doubled, doubled).real)
        positive = wave[self.positive_index]
        h2_outputs = np.stack(
            [self._h2_factor @ positive[component] for component in range(3)]
        )
        divergence = float(np.linalg.norm(self.model.wave_space.divergence(wave)))
        wave_scale = max(float(np.linalg.norm(wave)), 1e-300)
        return ObliquePairDiagnostics(
            kappa=float(np.sqrt(roll_squared)),
            h2=self.model.h2_breakdown(state).wave,
            l2=self.model.l2_breakdown(state).wave,
            relative_divergence=divergence / wave_scale,
            coefficient_tail_fraction=_hermite_tail_fraction(
                positive, self.tail_modes
            ),
            h2_output_tail_fraction=_hermite_tail_fraction(
                h2_outputs, self.tail_modes
            ),
            forcing_tail_fraction=_hermite_tail_fraction(
                roll, self.tail_modes
            ),
            doubled_mode_fraction=(
                doubled_squared / roll_squared if roll_squared > 0.0 else 0.0
            ),
            mean_reality_defect=self.model.real_symmetry_defect(forcing),
        )


def _problem(
    discretization: HermiteFourierDiscretization,
    streamwise_mode: int,
    spanwise_mode: int,
    tail_modes: int,
) -> ObliquePairRollForcingProblem:
    model = SingleStreamwiseModeRNL(
        RNLParameters(
            nu=1.0,
            streamwise_mode=streamwise_mode,
            final_time=1.0,
        ),
        discretization,
    )
    return ObliquePairRollForcingProblem(
        model, spanwise_mode, tail_modes=tail_modes
    )


def _diagnostic_row(
    diagnostics: ObliquePairDiagnostics,
) -> dict[str, float]:
    return {
        field: float(getattr(diagnostics, field))
        for field in diagnostics.__dataclass_fields__
    }


def run_rnl_seed_optimization(
    config: dict[str, Any], repository_root: Path
) -> Path:
    """Run a deterministic multilevel oblique-pair roll-forcing search."""
    streamwise_mode = _nonzero_integer(
        config.get("streamwise_mode"), "streamwise_mode"
    )
    spanwise_mode = _nonzero_integer(
        config.get("spanwise_mode"), "spanwise_mode"
    )
    random_seed = _integer(config.get("random_seed", 0), "random_seed")
    tail_modes = _integer(config.get("tail_modes", 8), "tail_modes", minimum=1)
    gaussian_width = float(config.get("gaussian_width", 1.0))
    gaussian_crossflow_ratio = float(
        config.get("gaussian_crossflow_ratio", 1.0)
    )
    levels_raw = config.get("levels")
    transfers_raw = config.get("transfer_discretizations", [])
    if not isinstance(levels_raw, list) or not levels_raw:
        raise ValueError("levels must be a nonempty list")
    if not isinstance(transfers_raw, list):
        raise ValueError("transfer_discretizations must be a list")
    levels: list[tuple[HermiteFourierDiscretization, int, int, int]] = []
    previous_modes = 0
    scale: float | None = None
    for raw in levels_raw:
        if not isinstance(raw, dict):
            raise ValueError("each optimization level must be a mapping")
        discretization = _discretization(raw)
        if discretization.hermite_modes <= previous_modes:
            raise ValueError("optimization Hermite levels must strictly increase")
        if scale is None:
            scale = discretization.scale
        elif discretization.scale != scale:
            raise ValueError("all optimization levels must use the same scale")
        previous_modes = discretization.hermite_modes
        screening_samples = _integer(
            raw.get("screening_samples", 0), "screening_samples"
        )
        random_restarts = _integer(
            raw.get("random_restarts", 0), "random_restarts"
        )
        if random_restarts > screening_samples:
            raise ValueError(
                "random_restarts cannot exceed screening_samples"
            )
        levels.append(
            (
                discretization,
                screening_samples,
                random_restarts,
                _integer(
                    raw.get("max_iterations", 400),
                    "max_iterations",
                    minimum=1,
                ),
            )
        )
    transfer_discretizations = [_discretization(raw) for raw in transfers_raw]
    transfer_previous_modes = previous_modes
    for discretization in transfer_discretizations:
        if discretization.hermite_modes <= transfer_previous_modes:
            raise ValueError(
                "transfer Hermite truncations must strictly increase beyond "
                "the final optimization level"
            )
        if discretization.scale != scale:
            raise ValueError(
                "transfer discretizations must preserve the optimization scale"
            )
        transfer_previous_modes = discretization.hermite_modes

    run_config = {key: value for key, value in config.items() if key != "output_root"}
    metadata = build_metadata(repository_root, run_config)
    output_root = Path(config.get("output_root", "results"))
    if not output_root.is_absolute():
        output_root = repository_root / output_root
    directory = prepare_run_directory(
        output_root,
        "rnl_seed_optimization",
        run_config,
        source_tree_sha256=str(metadata["source_tree_sha256"]),
    )

    rng = np.random.default_rng(random_seed)
    optimization_rows: list[dict[str, Any]] = []
    level_rows: list[dict[str, Any]] = []
    positive: ComplexArray | None = None
    best_vector: np.ndarray | None = None
    final_problem: ObliquePairRollForcingProblem | None = None
    for level_index, (
        discretization,
        screening_samples,
        random_restarts,
        max_iterations,
    ) in enumerate(levels):
        problem = _problem(
            discretization, streamwise_mode, spanwise_mode, tail_modes
        )
        starts: list[tuple[str, np.ndarray]] = [
            (
                "gaussian",
                problem.gaussian_vector(
                    width=gaussian_width,
                    crossflow_ratio=gaussian_crossflow_ratio,
                ),
            )
        ]
        transferred_kappa: float | None = None
        if positive is not None:
            transferred = problem.vector_from_positive(positive)
            transferred_kappa = problem.kappa(transferred)
            starts.append(("transferred", transferred))
        random_vectors: list[np.ndarray] = []
        random_kappas = np.empty(screening_samples, dtype=float)
        for sample in range(screening_samples):
            vector = rng.normal(size=problem.real_dimension)
            vector = problem.normalize_real_vector(vector)
            random_vectors.append(vector)
            random_kappas[sample] = problem.kappa(vector)
        if screening_samples:
            order = np.argsort(random_kappas)[::-1]
            for rank, index in enumerate(order[:random_restarts]):
                starts.append((f"random_{rank}", random_vectors[int(index)]))

        initial_scale = max(problem.kappa(vector) for _, vector in starts)
        chosen_kappa = -np.inf
        chosen_vector: np.ndarray | None = None
        for start_kind, initial in starts:
            initial_kappa = problem.kappa(initial)
            result = minimize(
                problem.objective,
                initial,
                method="L-BFGS-B",
                options={
                    "maxiter": max_iterations,
                    "ftol": 1e-15,
                    "gtol": 1e-10,
                    "maxls": 40,
                },
            )
            candidate = problem.normalize_real_vector(result.x)
            candidate_kappa = problem.kappa(candidate)
            if candidate_kappa < initial_kappa:
                candidate = initial
                candidate_kappa = initial_kappa
            optimization_rows.append(
                {
                    "level": level_index,
                    "hermite_modes": discretization.hermite_modes,
                    "start_kind": start_kind,
                    "initial_kappa": initial_kappa,
                    "final_kappa": candidate_kappa,
                    "relative_to_initial_screening_best": (
                        candidate_kappa / initial_scale
                    ),
                    "optimizer_success": bool(result.success),
                    "optimizer_iterations": int(result.nit),
                    "optimizer_function_evaluations": int(result.nfev),
                    "optimizer_message": str(result.message),
                }
            )
            if candidate_kappa > chosen_kappa:
                chosen_kappa = candidate_kappa
                chosen_vector = candidate
        if chosen_vector is None:
            raise RuntimeError("no optimization start was available")
        diagnostics = problem.diagnostics(chosen_vector)
        gaussian_kappa = problem.kappa(starts[0][1])
        random_summary = {
            "screening_median_kappa": (
                float(np.median(random_kappas)) if screening_samples else None
            ),
            "screening_p99_kappa": (
                float(np.quantile(random_kappas, 0.99))
                if screening_samples
                else None
            ),
            "screening_best_kappa": (
                float(np.max(random_kappas)) if screening_samples else None
            ),
        }
        level_rows.append(
            {
                "level": level_index,
                "hermite_modes": discretization.hermite_modes,
                "fourier_modes": discretization.fourier_modes,
                "scale": discretization.scale,
                "quadrature_order": discretization.resolved_quadrature_order,
                "z_points": discretization.resolved_z_points,
                "complex_dimension": problem.complex_dimension,
                "screening_samples": screening_samples,
                "random_restarts": random_restarts,
                "max_iterations": max_iterations,
                "gaussian_kappa": gaussian_kappa,
                "transferred_kappa": transferred_kappa,
                "improvement_over_gaussian": diagnostics.kappa / gaussian_kappa,
                **random_summary,
                **_diagnostic_row(diagnostics),
            }
        )
        best_vector = chosen_vector
        final_problem = problem
        positive = problem.wave_from_vector(chosen_vector)[problem.positive_index]

    if positive is None or best_vector is None or final_problem is None:
        raise RuntimeError("optimization levels produced no seed")
    final_wave = final_problem.wave_from_vector(best_vector)
    transfer_rows: list[dict[str, Any]] = []
    finest_problem = final_problem
    finest_vector = best_vector
    for transfer_index, discretization in enumerate(transfer_discretizations):
        problem = _problem(
            discretization, streamwise_mode, spanwise_mode, tail_modes
        )
        vector = problem.vector_from_positive(positive)
        diagnostics = problem.diagnostics(vector)
        gaussian_kappa = problem.kappa(
            problem.gaussian_vector(
                width=gaussian_width,
                crossflow_ratio=gaussian_crossflow_ratio,
            )
        )
        transfer_rows.append(
            {
                "transfer": transfer_index,
                "hermite_modes": discretization.hermite_modes,
                "fourier_modes": discretization.fourier_modes,
                "scale": discretization.scale,
                "quadrature_order": discretization.resolved_quadrature_order,
                "z_points": discretization.resolved_z_points,
                "gaussian_kappa": gaussian_kappa,
                "improvement_over_gaussian": diagnostics.kappa / gaussian_kappa,
                **_diagnostic_row(diagnostics),
            }
        )
        finest_problem = problem
        finest_vector = vector

    np.savez_compressed(
        directory / "seed.npz",
        positive_oblique=positive,
        unit_wave=final_wave,
        z_mode_numbers=final_problem.model.discretization.z_mode_numbers,
        streamwise_wavenumber=np.array([final_problem.model.alpha]),
        streamwise_mode=np.array([streamwise_mode]),
        spanwise_mode=np.array([spanwise_mode]),
        hermite_modes=np.array(
            [final_problem.model.discretization.hermite_modes]
        ),
        fourier_modes=np.array(
            [final_problem.model.discretization.fourier_modes]
        ),
        scale=np.array([final_problem.model.discretization.scale]),
    )
    finest_wave = finest_problem.wave_from_vector(finest_vector)
    np.savez_compressed(
        directory / "finest_seed.npz",
        positive_oblique=finest_wave[finest_problem.positive_index],
        unit_wave=finest_wave,
        z_mode_numbers=finest_problem.model.discretization.z_mode_numbers,
        streamwise_wavenumber=np.array([finest_problem.model.alpha]),
        streamwise_mode=np.array([streamwise_mode]),
        spanwise_mode=np.array([spanwise_mode]),
        hermite_modes=np.array(
            [finest_problem.model.discretization.hermite_modes]
        ),
        fourier_modes=np.array(
            [finest_problem.model.discretization.fourier_modes]
        ),
        scale=np.array([finest_problem.model.discretization.scale]),
        source_optimized_hermite_modes=np.array(
            [final_problem.model.discretization.hermite_modes]
        ),
    )
    write_csv(
        directory / "optimizations.csv",
        optimization_rows,
        tuple(optimization_rows[0]),
    )
    write_csv(
        directory / "levels.csv",
        level_rows,
        tuple(level_rows[0]),
    )
    if transfer_rows:
        write_csv(
            directory / "transfers.csv",
            transfer_rows,
            tuple(transfer_rows[0]),
        )
    finest = transfer_rows[-1] if transfer_rows else level_rows[-1]
    final = level_rows[-1]
    write_json(
        directory / "summary.json",
        {
            "evidence_level": (
                "finite-dimensional attained lower bound for the symmetric "
                "unit-H2 roll-forcing maximum"
            ),
            "conjecture_status": (
                "not tested: this instantaneous objective does not establish "
                "finite-time streak growth or late wave regrowth"
            ),
            "objective": (
                "L2 norm of projected cross-plane mean Reynolds-stress "
                "forcing from a unit exact-H2 beta reflection pair"
            ),
            "symmetry": "q_-beta = diag(1,1,-1) q_+beta without conjugation",
            "global_optimality": (
                "not claimed; deterministic Gaussian, transfer, and seeded "
                "random multistarts only"
            ),
            "optimized_seed_file": "seed.npz",
            "finest_transferred_seed_file": "finest_seed.npz",
            "streamwise_mode": streamwise_mode,
            "spanwise_mode": spanwise_mode,
            "final_optimized_kappa": final["kappa"],
            "finest_transferred_kappa": finest["kappa"],
            "gaussian_kappa": finest["gaussian_kappa"],
            "finest_improvement_over_gaussian": finest[
                "improvement_over_gaussian"
            ],
            "final_to_finest_relative_drift": abs(
                float(finest["kappa"]) / float(final["kappa"]) - 1.0
            ),
            "all_levels": level_rows,
            "transfers": transfer_rows,
        },
    )
    write_json(directory / "metadata.json", metadata)
    return directory.resolve()
