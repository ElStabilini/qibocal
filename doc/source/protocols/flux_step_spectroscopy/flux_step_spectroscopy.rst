Flux step spectroscopy
======================

Distortions of the flux line on time scales from about 10 ns to 100 :math:`\mu\text{s}`
are characterized by measuring the qubit frequency at a time :math:`t` after the edge of
a flux step. The routine follows Sec. III and App. G of :cite:p:`Hellings2025` (`arXiv:2503.04610
<https://arxiv.org/abs/2503.04610>`_). Unlike the cryoscope, it is not limited by the
coherence time of the qubit, but its time resolution is limited by the duration of the
drive pulse. The two are complementary: this protocol covers the long times and the
cryoscope the short ones.

For each of ``n_times`` logarithmically spaced times, a flux step is applied and a
:math:`\pi` pulse, centered :math:`t` after the step edge, is played with a swept
frequency:

.. code-block:: text

    flux:    [ Delay ][ flux step (t + flux_tail) ]
    drive:   [ Delay ][ RX, centered t after the step edge ]
    readout: [ Delay ]---------------------------[ readout_delay ][ MZ ]

The excited state probability is a Gaussian line, whose width is set by the spectral
width of the drive pulse. Its center is the qubit frequency at time :math:`t`, which is
converted to a flux with the flux-frequency relation of ``flux_amplitude_frequency``.
Normalized to the step amplitude, this is the step response :math:`s(t)` of the line,
which is fitted with a sum of exponentials

.. math::

    s(t) = \alpha_0 + \sum_{i=1}^{N} \alpha_i e^{-t/\tau_i},

increasing :math:`N` one exponential at a time up to ``n_exponentials`` and keeping the
model with the best Bayesian information criterion. Points before ``fit_time_min`` (by
default the duration of the drive pulse) are not used.

The inverse of the fitted response is a cascade of ``ExponentialFilter`` of qibolab, one
for each exponential, with :math:`A_i = \tau'_i/\tau_i - 1`, where :math:`-1/\tau'_i` are
the roots of the numerator of the transfer function of the line. They are stored in the
configuration of the flux channel.

Running the protocol a second time with ``use_existing_filter: true`` measures the
residual distortion with the filters applied and appends new filters to the existing ones.

.. note::

    No bias tee is assumed (:math:`\alpha_0 > 0`). The relaxation time should be at least
    a few times ``time_max``, so that the line settles between shots.

.. warning::

    ``cryoscope`` currently removes all the filters of the flux channel when it
    measures and when it updates the platform, so running it after this protocol wipes out
    the exponential filters. Keeping them and appending the FIR to them requires a
    change in ``cryoscope``.

Parameters
^^^^^^^^^^

.. autoclass:: qibocal.protocols.flux_dependence.flux_step_spectroscopy.FluxStepSpectroscopyParameters
    :noindex:

Example runcard
^^^^^^^^^^^^^^^

.. code-block:: yaml

    - id: flux step spectroscopy
      operation: flux_step_spectroscopy
      parameters:
        flux_pulse_amplitude: 0.1
        freq_width: 400_000_000
        freq_step: 5_000_000
        time_min: 10
        time_max: 100_000
        n_times: 70
        n_exponentials: 3
        relaxation_time: 500_000
