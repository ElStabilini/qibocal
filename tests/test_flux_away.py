"""Runcards with the optional ``flux_away`` parameter."""

import json
import shutil
from pathlib import Path

import pytest
import yaml
from qibolab import Platform
from qibolab._core.platform.load import PLATFORMS_PATH

from qibocal import create_calibration_platform, protocols
from qibocal.auto.mode import ExecutionMode
from qibocal.auto.runcard import Runcard
from qibocal.auto.task import Task
from qibocal.calibration.platform import CalibrationPlatform

FLUX_AWAY = Path(__file__).parent / "runcards" / "flux_away.yml"
requires_flux_away = pytest.mark.skipif(
    not hasattr(Platform, "flux_away"),
    reason="installed qibolab does not support flux_away",
)


def _runcard(flux_away: bool | None, inactive_points: dict | None = None) -> Runcard:
    card = yaml.safe_load(FLUX_AWAY.read_text())
    card["actions"][0]["parameters"]["inactive_points"] = inactive_points
    if flux_away is None:
        del card["actions"][0]["parameters"]["flux_away"]
    else:
        card["actions"][0]["parameters"]["flux_away"] = flux_away
    return Runcard(**card)


@pytest.mark.parametrize("flux_away", [True, False, None])
def test_runcard_flux_away_parameter(flux_away):
    """The entry is optional, and it defaults to ``False``."""
    action = _runcard(flux_away).actions[0]
    task = Task(action=action, operation=getattr(protocols, action.operation))
    assert task.parameters.flux_away is bool(flux_away)


@pytest.fixture
def mock_platform(tmp_path, monkeypatch) -> CalibrationPlatform:
    """Copy of the mock platform where qubit 1 has an inactive point."""
    source = Path(__file__).parent / "platforms"
    shutil.copytree(source, tmp_path / "platforms")
    path = tmp_path / "platforms" / "mock" / "parameters.json"
    parameters = json.loads(path.read_text())
    parameters["configs"]["1/flux"]["inactive_point"] = 0.4
    path.write_text(json.dumps(parameters))
    monkeypatch.setenv(PLATFORMS_PATH, str(tmp_path / "platforms"))
    return create_calibration_platform("mock")


def _run(runcard: Runcard, platform: CalibrationPlatform, tmp_path: Path):
    output = tmp_path / "out"
    output.mkdir(parents=True)
    return runcard.run(output, platform, ExecutionMode.ACQUIRE | ExecutionMode.FIT)


@requires_flux_away
def test_runcard_flux_away_moves_non_targets(mock_platform, tmp_path, mocker):
    flux = mock_platform.qubits[1].flux
    offset = mock_platform.config(flux).offset
    seen = []
    execute = mock_platform.execute

    def spy(*args, **kwargs):
        seen.append(mock_platform.config(flux).offset)
        return execute(*args, **kwargs)

    mocker.patch.object(mock_platform, "execute", side_effect=spy)
    _run(_runcard(True), mock_platform, tmp_path)

    assert seen and all(value == 0.4 for value in seen)
    assert mock_platform.config(flux).offset == offset


@requires_flux_away
def test_runcard_without_flux_away_does_not_move(mock_platform, tmp_path, mocker):
    spy = mocker.spy(CalibrationPlatform, "flux_away")
    _run(_runcard(None), mock_platform, tmp_path)
    spy.assert_not_called()


@requires_flux_away
def test_runcard_flux_away_missing_inactive_point(mock_platform, tmp_path):
    mock_platform.update(
        {f"configs.{mock_platform.qubits[1].flux}.inactive_point": None}
    )
    with pytest.raises(ValueError, match="inactive point for: 1/flux"):
        _run(_runcard(True), mock_platform, tmp_path)


@requires_flux_away
def test_runcard_sets_inactive_points(mock_platform, tmp_path, mocker):
    """Values from the runcard are used and saved with the platform."""
    flux = mock_platform.qubits[1].flux
    mock_platform.update({f"configs.{flux}.inactive_point": None})
    offset = mock_platform.config(flux).offset
    seen = []
    execute = mock_platform.execute

    def spy(*args, **kwargs):
        seen.append(mock_platform.config(flux).offset)
        return execute(*args, **kwargs)

    mocker.patch.object(mock_platform, "execute", side_effect=spy)
    _run(_runcard(True, {1: -0.25}), mock_platform, tmp_path)

    assert seen and all(value == -0.25 for value in seen)
    assert mock_platform.config(flux).offset == offset
    assert mock_platform.config(flux).inactive_point == -0.25
    # a later runcard with only `flux_away` reuses the stored value
    seen.clear()
    _run(_runcard(True), mock_platform, tmp_path / "second")
    assert seen and all(value == -0.25 for value in seen)


@requires_flux_away
def test_runcard_inactive_points_unknown_qubit(mock_platform, tmp_path):
    with pytest.raises(ValueError, match="unknown qubits"):
        _run(_runcard(True, {7: 0.1}), mock_platform, tmp_path)
