"""Spectroscopic characterization of the flux line step response.

Long-time distortions (from ~10 ns up to ~100 us) of the flux line are characterized
following Sec. III and App. G of Hellings et al., https://arxiv.org/abs/2503.04610.

A flux step is applied and, at a time ``t`` after its edge, a short pi pulse with swept
frequency probes the qubit. The center of the resulting spectroscopic line is the qubit
frequency at time ``t``, which is converted to a flux amplitude with the flux-frequency
relation from ``flux_amplitude_frequency``. The step response obtained this way is fitted
with a sum of exponentials

    s(t) = alpha_0 + sum_i alpha_i exp(-t / tau_i)

and inverted exactly as a cascade of ``ExponentialFilter`` (one per exponential), which
are stored in the flux channel configuration.

The method is not limited by the coherence time of the qubit, but its time resolution is
limited by the duration of the drive pulse.

.. note::

    No bias tee is assumed (``alpha_0 > 0``), otherwise the inverse filter cannot be
    expressed with the exponential filters of qibolab.:


"""

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
import scipy.optimize
import scipy.signal
from plotly.subplots import make_subplots
from qibolab import (
    AcquisitionType,
    AveragingMode,
    Delay,
    ExponentialFilter,
    Parameter,
    Platform,
    Pulse,
    PulseSequence,
    Rectangular,
    Sweeper,
)

from qibocal.auto.operation import Data, Parameters, Protocol, QubitId, Results
from qibocal.config import log
from qibocal.protocols.plotting import (
    PROB_STATE_1,
    REFERENCE_LINE,
    data_trace,
    fit_trace,
)
from qibocal.protocols.utils import table_dict, table_html

from .cryoscope import _invert_arc

__all__ = ["flux_step_spectroscopy"]

INITIAL_DELAY = 4
"""Delay [ns] before the first pulse on the drive and flux lines.

It does not affect the result. It keeps the swept delays away from zero, since some
instruments cannot play delays shorter than a minimum duration.
"""

MIN_CONTRAST = 0.2
"""Minimum contrast of the spectroscopic line for the center to be trusted."""

MIN_STEP_ERROR = 1e-3
"""Floor of the error on the step response, relative to its final value.

Avoids that points with an underestimated statistical error dominate the fit.
"""

RELAXATION_TIME_FACTOR = 5
"""The line should settle for ``RELAXATION_TIME_FACTOR * time_max`` between shots."""

CORRECTED_POINTS = 300
"""Number of points where the corrected step response is stored."""


@dataclass
class FluxStepSpectroscopyParameters(Parameters):
    """FluxStepSpectroscopy runcard inputs."""

    flux_pulse_amplitude: float
    """Flux step height.

    It should bring the qubit to a flux-sensitive point, where the flux-frequency
    relation can be inverted, with an amplitude similar to the ones used in the
    experiments (e.g. two-qubit gates)."""
    freq_width: float
    """Width [Hz] of the drive frequency sweep.

    It is centered on the frequency expected from the flux-frequency relation for the
    final value of the step, so it must be large enough to contain the qubit frequency
    during the transient."""
    freq_step: float
    """Drive frequency step [Hz]."""
    time_min: float = 10
    """Shortest time [ns] after the step edge at which the qubit is probed."""
    time_max: float = 100_000
    """Longest time [ns] after the step edge at which the qubit is probed."""
    n_times: int = 70
    """Number of logarithmically spaced times."""
    flux_tail: float | None = None
    """Time [ns] the flux pulse is kept on after the center of the drive pulse.

    Defaults to the duration of the drive pulse, and it must be at least half of it."""
    readout_delay: float = 100
    """Time [ns] between the end of the flux pulse and the readout."""
    n_exponentials: int = 3
    """Maximum number of exponentials in the model."""
    fit_time_min: float | None = None
    """Points at shorter times [ns] are not used in the fit.

    The time resolution is limited by the duration of the drive pulse, which is the
    default."""
    tau_guesses: list[float] | None = None
    """Initial time constants [ns] for each exponential, one per ``n_exponentials``.

    The default is a geometric sequence, decreasing from ``time_max / 3`` to twice the
    shortest fitted time."""
    use_existing_filter: bool = False
    """Whether the filters stored in the platform are applied to the flux pulse.

    If False (default) they are removed during the acquisition and the new filters
    replace them in the platform.

    If True they are applied, so the measured step response is the residual
    distortion, and the new filters are appended to the existing ones (second iteration
    of the calibration in the paper)."""
    drive_amplitude: float | None = None
    """Amplitude of the drive pulse. Defaults to the one of the native RX pulse."""


@dataclass
class FluxStepSpectroscopyData(Data):
    """FluxStepSpectroscopy acquisition outputs."""

    flux_pulse_amplitude: float
    """Flux step height."""
    sampling_rate: float
    """Sampling rate of the instrument [GSps]."""
    times: list[float]
    """Times [ns] of the probe, with respect to the step edge. Same for all qubits."""
    n_exponentials: int
    """Maximum number of exponentials in the model."""
    fit_time_min: float | None
    """Points at shorter times [ns] are not used in the fit."""
    tau_guesses: list[float] | None
    """Initial time constants [ns]."""
    use_existing_filter: bool
    """Whether the platform filters were applied during the acquisition."""
    frequencies: dict[QubitId, list[float]] = field(default_factory=dict)
    """Drive frequencies [Hz] swept for each qubit."""
    qubit_frequency: dict[QubitId, float] = field(default_factory=dict)
    """Frequency [Hz] of the qubit without flux."""
    drive_duration: dict[QubitId, float] = field(default_factory=dict)
    """Duration [ns] of the drive pulse."""
    flux_coefficients: dict[QubitId, list[float]] = field(default_factory=dict)
    """Detuning [GHz] vs flux amplitude coefficients, from flux_amplitude_frequency."""
    data: dict[QubitId, npt.NDArray[np.float64]] = field(default_factory=dict)
    """Excited state probability, with shape (times, frequencies)."""


@dataclass
class FluxStepSpectroscopyResults(Results):
    """FluxStepSpectroscopy outputs."""

    center_frequency: dict[QubitId, list[float]] = field(default_factory=dict)
    """Center [Hz] of the spectroscopic line at each time (NaN if not found)."""
    step_response: dict[QubitId, list[float]] = field(default_factory=dict)
    """Flux relative to the step amplitude at each time (NaN if not found)."""
    step_error: dict[QubitId, list[float]] = field(default_factory=dict)
    """Statistical error of the step response."""
    fitted_parameters: dict[QubitId, list[float]] = field(default_factory=dict)
    """Fitted [alpha_0, alpha_1..N, tau_1..N], with tau in ns."""
    filters: dict[QubitId, list[dict]] = field(default_factory=dict)
    """Exponential filters (amplitude, tau in samples) correcting the distortion."""
    corrected_times: dict[QubitId, list[float]] = field(default_factory=dict)
    """Times [ns] where the corrected step response is evaluated."""
    corrected_response: dict[QubitId, list[float]] = field(default_factory=dict)
    """Fitted step response after the new filters."""
    append: bool = False
    """Whether the new filters are appended to the ones in the platform."""

    def __contains__(self, key):
        return key in self.fitted_parameters


def _grid(value: float, sampling_rate: float) -> float:
    """Round a duration [ns] to the sampling grid."""
    return round(value * sampling_rate) / sampling_rate


def default_tau_guesses(time_max: float, fit_time_min: float, n: int) -> list[float]:
    """Default initial time constants [ns], decreasing."""
    return np.geomspace(time_max / 3, max(2 * fit_time_min, 1), n).tolist()


def _acquisition(
    params: FluxStepSpectroscopyParameters,
    platform: Platform,
    targets: list[QubitId],
) -> FluxStepSpectroscopyData:
    """Acquisition for the flux step spectroscopy.

    The following sequence is played for each qubit, for each time t, sweeping the
    frequency of the drive pulse.

    flux:    [ Delay ][ flux step (t + flux_tail) ]
    drive:   [ Delay ][ RX, centered t after the step edge ]
    readout: [ Delay ]---------------------------------[ readout_delay ][ MZ ]

    The excited state probability is a spectroscopic line, whose center is the qubit
    frequency t after the step edge.
    """
    sampling_rate = platform.sampling_rate
    assert sampling_rate is not None

    if params.n_exponentials < 1:
        raise ValueError("n_exponentials must be at least 1.")
    if params.tau_guesses is not None and (
        len(params.tau_guesses) != params.n_exponentials
    ):
        raise ValueError(
            f"{len(params.tau_guesses)} tau_guesses were given, but there are "
            f"{params.n_exponentials} exponentials."
        )
    if params.relaxation_time < RELAXATION_TIME_FACTOR * params.time_max:
        log.warning(
            f"relaxation_time ({params.relaxation_time} ns) is shorter than "
            f"{RELAXATION_TIME_FACTOR} times time_max: the flux line may not settle "
            "between shots, which biases the measured step response."
        )

    times = np.unique(
        [
            _grid(t, sampling_rate)
            for t in np.geomspace(params.time_min, params.time_max, params.n_times)
        ]
    )

    data = FluxStepSpectroscopyData(
        flux_pulse_amplitude=params.flux_pulse_amplitude,
        sampling_rate=sampling_rate,
        times=times.tolist(),
        n_exponentials=params.n_exponentials,
        fit_time_min=params.fit_time_min,
        tau_guesses=params.tau_guesses,
        use_existing_filter=params.use_existing_filter,
    )

    centers: dict[QubitId, float] = {}
    for qubit in targets:
        coefficients = platform.calibration.single_qubits[qubit].qubit.flux_coefficients
        if coefficients is None:
            raise ValueError(
                "Cannot run the flux step spectroscopy without flux coefficients, run "
                f"flux_amplitude_frequency on qubit {qubit} before."
            )
        poly = np.poly1d(coefficients)
        detuning = poly(params.flux_pulse_amplitude) - poly(0.0)  # GHz
        f01 = platform.calibration.single_qubits[qubit].qubit.frequency_01
        data.flux_coefficients[qubit] = list(coefficients)
        data.qubit_frequency[qubit] = f01
        # NOTE (electronics-specific): the sweep is centered hundreds of MHz away from
        # the qubit frequency without flux, so the IF bandwidth (and the LO, if the
        # sweep does not fit in it) of the drive channel must allow it.
        centers[qubit] = f01 + detuning * 1e9
        data.frequencies[qubit] = np.arange(
            centers[qubit] - params.freq_width / 2,
            centers[qubit] + params.freq_width / 2,
            params.freq_step,
        ).tolist()

    values: dict[QubitId, list] = {qubit: [] for qubit in targets}
    for time in times:
        sequence = PulseSequence()
        sweepers = []
        updates = []
        ro_ids = {}
        for qubit in targets:
            native = platform.natives.single_qubit[qubit]
            drive_channel, rx = native.RX()[0]
            if params.drive_amplitude is not None:
                rx = rx.model_copy(update={"amplitude": params.drive_amplitude})
            ro_channel, ro_pulse = native.MZ()[0]
            flux_channel = platform.qubits[qubit].flux
            assert flux_channel is not None
            data.drive_duration[qubit] = rx.duration

            tail = params.flux_tail if params.flux_tail is not None else rx.duration
            if tail < rx.duration / 2:
                raise ValueError(
                    f"flux_tail ({tail} ns) must be at least half of the duration of "
                    f"the drive pulse ({rx.duration} ns)."
                )

            # the drive pulse is centered `time` after the flux edge
            flux_delay = _grid(INITIAL_DELAY + rx.duration / 2, sampling_rate)
            drive_delay = flux_delay + time - rx.duration / 2
            sequence.extend(
                [
                    (flux_channel, Delay(duration=flux_delay)),
                    (
                        flux_channel,
                        # NOTE (electronics-specific): up to time_max long, which is
                        # fine for rectangular pulses played as offsets, but may exceed
                        # the waveform memory of other instruments.
                        Pulse(
                            duration=time + tail,
                            amplitude=params.flux_pulse_amplitude,
                            envelope=Rectangular(),
                        ),
                    ),
                    (drive_channel, Delay(duration=drive_delay)),
                    (drive_channel, rx),
                ]
            )
            sequence.align([drive_channel, flux_channel, ro_channel])
            sequence.extend(
                [
                    (ro_channel, Delay(duration=params.readout_delay)),
                    (ro_channel, ro_pulse),
                ]
            )
            ro_ids[qubit] = ro_pulse.id

            frequencies = np.array(data.frequencies[qubit])
            sweepers.append(
                Sweeper(
                    parameter=Parameter.frequency,
                    values=frequencies,
                    channels=[drive_channel],
                )
            )
            updates.append({drive_channel: {"frequency": centers[qubit]}})
            if not params.use_existing_filter:
                # bypass the platform filters, to measure the raw flux line
                updates.append({flux_channel: {"filters": []}})

        results = platform.execute(
            [sequence],
            [sweepers],
            updates=updates,
            nshots=params.nshots,
            relaxation_time=params.relaxation_time,
            acquisition_type=AcquisitionType.DISCRIMINATION,
            averaging_mode=AveragingMode.CYCLIC,
        )
        for qubit in targets:
            values[qubit].append(np.asarray(results[ro_ids[qubit]], dtype=float))

    for qubit in targets:
        data.data[qubit] = np.array(values[qubit])
    return data


def _gaussian(frequency, amplitude, center, sigma, offset):
    return offset + amplitude * np.exp(-((frequency - center) ** 2) / (2 * sigma**2))


def _line_center(
    frequencies: npt.NDArray, probability: npt.NDArray, drive_duration: float
) -> tuple[float, float]:
    """Center of the spectroscopic line and its error [Hz].

    Returns NaNs if the line is not found. The linewidth is set by the spectral width
    of the drive pulse, so a Gaussian is used (Fig. 3b of the paper).
    """
    step = frequencies[1] - frequencies[0]
    width = frequencies[-1] - frequencies[0]
    ref = frequencies[len(frequencies) // 2]
    x = (frequencies - ref) / 1e6  # MHz, for conditioning
    if np.ptp(probability) < MIN_CONTRAST:
        return np.nan, np.nan
    # a Gaussian pulse of duration T has sigma_t ~ T / 4
    sigma0 = np.clip(1 / (2 * np.pi * drive_duration * 1e-9 / 4), step, width / 4) / 1e6
    p0 = [
        np.ptp(probability),
        x[np.argmax(probability)],
        sigma0,
        np.min(probability),
    ]
    bounds = (
        [0, x[0], step / 2e6, -0.2],
        [1.5, x[-1], width / 1e6, 1.0],
    )
    try:
        popt, pcov = scipy.optimize.curve_fit(
            _gaussian, x, probability, p0=p0, bounds=bounds
        )
    except (RuntimeError, ValueError):
        return np.nan, np.nan
    error = np.sqrt(pcov[1, 1])
    # a line at the edge of the window is not trusted
    edge = 2 * step / 1e6
    if not np.isfinite(error) or not (x[0] + edge < popt[1] < x[-1] - edge):
        return np.nan, np.nan
    return float(popt[1] * 1e6 + ref), float(error * 1e6)


def _model(time, parameters):
    """Sum of exponentials, with parameters [alpha_0, alpha_i, ln tau_i]."""
    n = (len(parameters) - 1) // 2
    alpha_0, alphas, log_taus = (
        parameters[0],
        parameters[1 : n + 1],
        parameters[n + 1 :],
    )
    time = np.asarray(time, dtype=float)
    return alpha_0 + np.sum(
        alphas[:, None] * np.exp(-time[None, :] / np.exp(log_taus)[:, None]), axis=0
    )


def _fit_exponentials(
    time: npt.NDArray,
    response: npt.NDArray,
    error: npt.NDArray,
    n_max: int,
    tau_guesses: list[float],
    tau_bounds: tuple[float, float],
) -> npt.NDArray | None:
    """Fit the sum of exponentials, increasing the order one at a time.

    Each stage starts from the parameters of the previous one, with a new exponential
    (App. G of the paper). The stage with the best Bayesian information criterion is
    returned, or None if no fit converged.
    """
    best, best_bic = None, np.inf
    parameters = np.array([response[-1]])
    for n in range(1, n_max + 1):
        tau = tau_guesses[n - 1]
        # the new exponential starts from what the previous ones leave at the first point
        residual = response[0] - _model(time[:1], parameters)[0]
        previous_alphas = parameters[1:n]
        previous_log_taus = parameters[n:]
        p0 = np.concatenate(
            [
                parameters[:1],
                previous_alphas,
                [residual if n == 1 else 0.1 * residual],
                previous_log_taus,
                [np.log(tau)],
            ]
        )
        lower = np.concatenate(
            [[-np.inf], np.full(n, -np.inf), np.full(n, np.log(tau_bounds[0]))]
        )
        upper = np.concatenate(
            [[np.inf], np.full(n, np.inf), np.full(n, np.log(tau_bounds[1]))]
        )
        p0[n + 1 :] = np.clip(p0[n + 1 :], lower[n + 1 :], upper[n + 1 :])
        try:
            popt, _ = scipy.optimize.curve_fit(
                lambda t, *p: _model(t, np.array(p)),
                time,
                response,
                p0=p0,
                sigma=error,
                absolute_sigma=True,
                bounds=(lower, upper),
                maxfev=20_000,
            )
        except (RuntimeError, ValueError):
            break
        chi2 = np.sum(((response - _model(time, popt)) / error) ** 2)
        bic = chi2 + len(popt) * np.log(len(time))
        parameters = popt
        if bic < best_bic:
            best, best_bic = popt, bic
    return best


def exponential_filters(
    parameters: npt.ArrayLike, sampling_rate: float
) -> list[ExponentialFilter]:
    """Exponential filters inverting the step response with the given parameters."""
    parameters = np.asarray(parameters, dtype=float)
    n = (len(parameters) - 1) // 2
    alpha_0, alphas, taus = parameters[0], parameters[1 : n + 1], parameters[n + 1 :]
    if alpha_0 <= 0:
        raise ValueError(f"alpha_0 = {alpha_0} is not positive.")

    # time in us, to keep the polynomials well conditioned
    taus_us = taus * 1e-3
    poly = np.polynomial.polynomial
    denominator = np.array([1.0])  # prod (tau p + 1), polynomial in p
    for tau in taus_us:
        denominator = poly.polymul(denominator, [1.0, tau])
    total = alpha_0 * denominator
    for j in range(n):
        term = np.array([0.0, alphas[j] * taus_us[j]])
        for i in range(n):
            if i != j:
                term = poly.polymul(term, [1.0, taus_us[i]])
        total = poly.polyadd(total, term)

    roots = poly.polyroots(total)
    if np.any(np.abs(roots.imag) > 1e-6 * np.abs(roots.real)) or np.any(
        roots.real >= 0
    ):
        raise ValueError(f"The roots of the transfer function are not real: {roots}.")
    new_taus = np.sort(-1 / roots.real) * 1e3  # ns
    taus = np.sort(taus)

    filters = []
    for tau, new_tau in zip(taus, new_taus):
        if tau * sampling_rate < 1:
            log.warning(
                f"Skipping the exponential with tau = {tau} ns, below one sample."
            )
            continue
        filters.append(
            ExponentialFilter(amplitude=new_tau / tau - 1, tau=tau * sampling_rate)
        )
    return filters


def _apply_filters(filters: list[ExponentialFilter], signal: npt.NDArray):
    for exp_filter in filters:
        signal = scipy.signal.lfilter(
            exp_filter.feedforward, exp_filter.feedback, signal
        )
    return signal


def _fit(data: FluxStepSpectroscopyData) -> FluxStepSpectroscopyResults:
    """Postprocessing for the flux step spectroscopy.

    The center of the line at each time is converted to a flux, with the inverse of the
    flux-frequency relation, giving the step response. A sum of exponentials is fitted
    to it and inverted with exponential filters.
    """
    times = np.array(data.times)
    sampling_rate = data.sampling_rate
    amplitude = data.flux_pulse_amplitude

    results = FluxStepSpectroscopyResults(append=data.use_existing_filter)
    for qubit in data.qubits:
        frequencies = np.array(data.frequencies[qubit])
        poly = np.poly1d(data.flux_coefficients[qubit])
        centers, center_errors = np.array(
            [
                _line_center(frequencies, row, data.drive_duration[qubit])
                for row in data.data[qubit]
            ]
        ).T

        def flux(center, poly=poly, f01=data.qubit_frequency[qubit]):
            return _invert_arc(poly, (center - f01) * 1e-9, amplitude)

        response = np.full(len(times), np.nan)
        error = np.full(len(times), np.nan)
        for i, (center, center_error) in enumerate(zip(centers, center_errors)):
            if np.isnan(center):
                continue
            response[i] = flux(center) / amplitude
            delta = max(center_error, 1e3)
            error[i] = abs(flux(center + delta) - flux(center - delta)) / (
                2 * amplitude
            )
        results.center_frequency[qubit] = centers.tolist()
        results.step_response[qubit] = response.tolist()
        results.step_error[qubit] = error.tolist()

        fit_time_min = (
            data.fit_time_min
            if data.fit_time_min is not None
            else data.drive_duration[qubit]
        )
        mask = np.isfinite(response) & (times >= fit_time_min)
        n_points = int(mask.sum())
        n_parameters = 2 * data.n_exponentials + 1
        if n_points <= n_parameters:
            log.warning(
                f"Flux step spectroscopy fit skipped for qubit {qubit}: only "
                f"{n_points} valid points for up to {n_parameters} parameters."
            )
            continue

        final = np.mean(response[mask][-3:])
        floor = MIN_STEP_ERROR * abs(final)
        sigma = np.maximum(np.where(np.isfinite(error), error, floor), floor)[mask]
        tau_guesses = data.tau_guesses or default_tau_guesses(
            times[-1], fit_time_min, data.n_exponentials
        )
        parameters = _fit_exponentials(
            times[mask],
            response[mask],
            sigma,
            data.n_exponentials,
            tau_guesses,
            (1 / sampling_rate, 10 * times[-1]),
        )
        if parameters is None:
            log.warning(f"Flux step spectroscopy fit failed for qubit {qubit}.")
            continue
        n = (len(parameters) - 1) // 2
        fitted = np.concatenate([parameters[: n + 1], np.exp(parameters[n + 1 :])])
        try:
            filters = exponential_filters(fitted, sampling_rate)
        except ValueError as e:
            log.warning(f"No filter determined for qubit {qubit}: {e}")
            continue

        # expected response after the filters: they commute with the line
        n_samples = int(times[-1] * sampling_rate)
        dense_times = (np.arange(n_samples) + 1) / sampling_rate
        corrected = _apply_filters(filters, _model(dense_times, parameters))
        index = np.unique(
            np.round(np.geomspace(1, n_samples, CORRECTED_POINTS)).astype(int) - 1
        )

        results.fitted_parameters[qubit] = fitted.tolist()
        results.filters[qubit] = [f.model_dump() for f in filters]
        results.corrected_times[qubit] = dense_times[index].tolist()
        results.corrected_response[qubit] = corrected[index].tolist()
    return results


def _plot(
    data: FluxStepSpectroscopyData, fit: FluxStepSpectroscopyResults, target: QubitId
):
    """Plots for the flux step spectroscopy."""
    times = np.array(data.times)
    frequencies = np.array(data.frequencies[target]) * 1e-9

    heatmap = go.Figure(
        go.Heatmap(
            x=times,
            y=frequencies,
            z=data.data[target].T,
            colorbar={"title": PROB_STATE_1},
            colorscale="Blues",
        )
    )
    heatmap.update_layout(
        xaxis_title="Time after the step edge [ns]",
        xaxis_type="log",
        yaxis_title="Drive frequency [GHz]",
    )

    figures = [heatmap]
    fitting_report = ""
    if fit is None or target not in fit.center_frequency:
        return figures, fitting_report

    heatmap.add_trace(
        go.Scatter(
            x=times,
            y=np.array(fit.center_frequency[target]) * 1e-9,
            mode="markers",
            name="Line center",
            marker={"color": "black", "size": 4},
        )
    )

    response = np.array(fit.step_response[target])
    error = np.array(fit.step_error[target])
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3])
    norm = 1.0
    if target in fit:
        norm = fit.fitted_parameters[target][0]
        fit_time_min = (
            data.fit_time_min
            if data.fit_time_min is not None
            else data.drive_duration[target]
        )
        n = (len(fit.fitted_parameters[target]) - 1) // 2
        model = _model(
            times,
            np.concatenate(
                [
                    fit.fitted_parameters[target][: n + 1],
                    np.log(fit.fitted_parameters[target][n + 1 :]),
                ]
            ),
        )
        dense = np.geomspace(times[0], times[-1], 400)
        dense_model = _model(
            dense,
            np.concatenate(
                [
                    fit.fitted_parameters[target][: n + 1],
                    np.log(fit.fitted_parameters[target][n + 1 :]),
                ]
            ),
        )
        fig.add_trace(
            fit_trace(dense, dense_model / norm, index=0, name="Exponentials fit"),
            row=1,
            col=1,
        )
        fig.add_trace(
            fit_trace(
                fit.corrected_times[target],
                np.array(fit.corrected_response[target]) / norm,
                index=1,
                name="Expected with new filters",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            data_trace(
                times, (response - model) / norm * 100, index=0, name="Residuals"
            ),
            row=2,
            col=1,
        )
        fig.add_vline(x=fit_time_min, line=REFERENCE_LINE)

        parameters = fit.fitted_parameters[target]
        names = ["alpha_0"]
        values = [f"{parameters[0]:.4f}"]
        for i in range(n):
            names += [f"alpha_{i + 1}", f"tau_{i + 1} [us]"]
            values += [
                f"{parameters[1 + i]:.4f}",
                f"{parameters[n + 1 + i] * 1e-3:.4f}",
            ]
        for i, exp_filter in enumerate(fit.filters[target]):
            names += [f"filter {i + 1}: amplitude", f"filter {i + 1}: tau [samples]"]
            values += [f"{exp_filter['amplitude']:.4f}", f"{exp_filter['tau']:.2f}"]
        fitting_report = table_html(table_dict(target, names, values))

    fig.add_trace(
        data_trace(times, response / norm, error / abs(norm), index=0, name="Data"),
        row=1,
        col=1,
    )
    fig.update_xaxes(type="log", row=1, col=1)
    fig.update_xaxes(type="log", title="Time after the step edge [ns]", row=2, col=1)
    fig.update_yaxes(title="Step response (relative to final)", row=1, col=1)
    fig.update_yaxes(title="Residuals [%]", row=2, col=1)
    fig.update_layout(showlegend=True)
    figures.append(fig)
    return figures, fitting_report


def _update(results: FluxStepSpectroscopyResults, platform: Platform, target: QubitId):
    """Store the exponential filters in the flux channel.

    If the platform filters were applied during the acquisition, the new filters are
    appended to them. Otherwise they replace all the filters, FIR included: the FIR
    should be determined again with ``cryoscope``, on top of the new exponentials (see
    the warning in the module docstring: this needs a change in ``cryoscope``).
    """
    if not results.filters.get(target):
        log.info(f"No filters determined for qubit {target}, skipping the update.")
        return

    flux_channel = platform.qubits[target].flux
    filters = []
    if results.append:
        # NOTE (electronics-specific): e.g. Qblox allows at most 4 exponential filters.
        filters = [f.model_dump() for f in platform.config(flux_channel).filters]
    elif platform.config(flux_channel).filters:
        log.warning(
            f"The existing filters of qubit {target} are replaced, run the cryoscope "
            "again to determine the FIR."
        )
    platform.update(
        {f"configs.{flux_channel}.filters": filters + results.filters[target]}
    )


flux_step_spectroscopy = Protocol(_acquisition, _fit, _plot, _update)
"""Flux step response from spectroscopy, for long-time distortions."""
