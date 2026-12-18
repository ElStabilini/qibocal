import numpy as np
import pytest

from qibocal.protocols.flux_dependence.flux_step_spectroscopy import (
    FluxStepSpectroscopyData,
    FluxStepSpectroscopyParameters,
    _acquisition,
    _apply_filters,
    _fit,
    _gaussian,
    _model,
    exponential_filters,
)

SAMPLING_RATE = 1.0  # GSps
COEFFICIENTS = [-6.0, 0.0, 0.0]  # detuning [GHz] = -6 A^2
AMPLITUDE = 0.2
F01 = 5e9


def test_single_exponential_filter():
    """For s = alpha_0 (1 + A exp(-t / tau)) the filter is the one of qibolab."""
    alpha_0, a, tau = 0.9, 0.15, 500.0
    [exp_filter] = exponential_filters([alpha_0, alpha_0 * a, tau], SAMPLING_RATE)
    assert exp_filter.amplitude == pytest.approx(a)
    assert exp_filter.tau == pytest.approx(tau * SAMPLING_RATE)


def test_filters_flatten_response():
    parameters = np.array([0.95, 0.08, -0.05, 0.03, 30.0, 800.0, 9000.0])
    filters = exponential_filters(parameters, SAMPLING_RATE)
    assert len(filters) == 3
    time = (np.arange(60_000) + 1) / SAMPLING_RATE
    n = 3
    model = _model(
        time, np.concatenate([parameters[: n + 1], np.log(parameters[n + 1 :])])
    )
    corrected = _apply_filters(filters, model) / parameters[0]
    # the discretization of the filters limits the accuracy at the first samples
    np.testing.assert_allclose(corrected[100:], 1.0, atol=2e-2)
    np.testing.assert_allclose(corrected[2000:], 1.0, atol=2e-3)


def test_filters_not_invertible():
    with pytest.raises(ValueError):
        exponential_filters([-0.1, 0.5, 100.0], SAMPLING_RATE)


def _synthetic_data(parameters, noise=0.002, seed=0):
    """Spectroscopic lines of a qubit following the given step response."""
    rng = np.random.default_rng(seed)
    n = (len(parameters) - 1) // 2
    times = np.geomspace(10, 50_000, 60)
    response = _model(
        times, np.concatenate([parameters[: n + 1], np.log(parameters[n + 1 :])])
    )
    detuning = np.polyval(COEFFICIENTS, AMPLITUDE * response)  # GHz
    center = F01 + detuning * 1e9
    frequencies = np.arange(
        F01 + np.polyval(COEFFICIENTS, AMPLITUDE) * 1e9 - 300e6,
        F01 + np.polyval(COEFFICIENTS, AMPLITUDE) * 1e9 + 300e6,
        5e6,
    )
    probability = np.array(
        [_gaussian(frequencies, 0.95, c, 16e6, 0.02) for c in center]
    )
    probability += rng.normal(0, noise, probability.shape)
    return FluxStepSpectroscopyData(
        flux_pulse_amplitude=AMPLITUDE,
        sampling_rate=SAMPLING_RATE,
        times=times.tolist(),
        n_exponentials=2,
        fit_time_min=20,
        tau_guesses=None,
        use_existing_filter=False,
        frequencies={0: frequencies.tolist()},
        qubit_frequency={0: F01},
        drive_duration={0: 40},
        flux_coefficients={0: COEFFICIENTS},
        data={0: probability},
    )


def test_fit_recovers_parameters():
    parameters = np.array([0.97, 0.05, -0.03, 100.0, 4000.0])
    results = _fit(_synthetic_data(parameters))
    assert 0 in results
    fitted = np.array(results.fitted_parameters[0])
    assert fitted[0] == pytest.approx(0.97, abs=5e-3)
    np.testing.assert_allclose(np.sort(fitted[3:]), [100, 4000], rtol=0.3)
    assert len(results.filters[0]) == 2
    # response after the filters is flat
    corrected = np.array(results.corrected_response[0]) / fitted[0]
    np.testing.assert_allclose(corrected[20:], 1.0, atol=1e-2)


def test_fit_without_line():
    data = _synthetic_data(np.array([1.0, 0.05, 100.0]))
    data.data[0] = np.full_like(data.data[0], 0.01)
    results = _fit(data)
    assert 0 not in results


def _params(**kwargs):
    params = FluxStepSpectroscopyParameters(
        flux_pulse_amplitude=0.1,
        freq_width=100e6,
        freq_step=10e6,
        time_min=10,
        time_max=100,
        n_times=3,
        **kwargs,
    )
    params.nshots = 10
    params.relaxation_time = 1000
    return params


def test_acquisition_timeline(platform, monkeypatch):
    calls = []
    execute = platform.execute

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return execute(*args, **kwargs)

    monkeypatch.setattr(platform, "execute", spy)
    data = _acquisition(_params(), platform, [0])
    assert len(calls) == 3
    assert data.data[0].shape == (3, len(data.frequencies[0]))

    qubit = platform.qubits[0]
    for time, (args, kwargs) in zip(data.times, calls):
        sequence = args[0][0].align_to_delays()
        [(_, flux_pulse)] = [
            (c, p) for c, p in sequence if c == qubit.flux and p.kind == "pulse"
        ]
        # the flux pulse is longer than the time at which the qubit is probed
        assert flux_pulse.duration > time
        # filters are bypassed by default
        assert {qubit.flux: {"filters": []}} in kwargs["updates"]


def test_acquisition_existing_filters(platform, monkeypatch):
    calls = []
    execute = platform.execute
    monkeypatch.setattr(
        platform,
        "execute",
        lambda *a, **k: (calls.append(k), execute(*a, **k))[1],
    )
    _acquisition(_params(use_existing_filter=True), platform, [0])
    assert all(
        {platform.qubits[0].flux: {"filters": []}} not in k["updates"] for k in calls
    )


def test_acquisition_wrong_tau_guesses(platform):
    with pytest.raises(ValueError):
        _acquisition(_params(tau_guesses=[10.0]), platform, [0])


def _update_platform(platform, append):
    from qibocal.protocols.flux_dependence.flux_step_spectroscopy import _update

    channel = platform.qubits[0].flux
    platform.update(
        {f"configs.{channel}.filters": [{"kind": "exp", "amplitude": 0.5, "tau": 7.0}]}
    )
    data = _synthetic_data(np.array([0.97, 0.05, -0.03, 100.0, 4000.0]))
    data.use_existing_filter = append
    results = _fit(data)
    _update(results, platform, 0)
    return platform.config(channel).filters, results


def test_update_replaces_filters(platform):
    filters, results = _update_platform(platform, append=False)
    assert [f.model_dump() for f in filters] == results.filters[0]


def test_update_appends_filters(platform):
    filters, results = _update_platform(platform, append=True)
    assert len(filters) == 1 + len(results.filters[0])
    assert filters[0].amplitude == 0.5
