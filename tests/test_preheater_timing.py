"""Replay vehicle reports through the Audi parser and sensor implementation."""

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from homeassistant.util import dt as dt_util

from custom_components.audiconnect.audi_api import json_loads
from custom_components.audiconnect.audi_connect_account import AudiConnectVehicle
from custom_components.audiconnect.audi_models import Vehicle, VehicleDataResponse
from custom_components.audiconnect.sensor import (
    SENSOR_DESCRIPTIONS,
    AudiCountdownSensor,
    AudiSensor,
)


@pytest.fixture
def vehicle():
    return AudiConnectVehicle(AsyncMock(uses_auth0=True), Vehicle())


async def poll(vehicle, block):
    payload = {"climatisation": {"auxiliaryHeatingStatus": {"value": block}}}
    vehicle._audi_service.get_stored_vehicle_data.return_value = VehicleDataResponse(
        json_loads(json.dumps(payload))
    )
    await vehicle.update_vehicle_statusreport()


def sensor(vehicle, key):
    description = next(item for item in SENSOR_DESCRIPTIONS if item.key == key)
    coordinator = SimpleNamespace(last_update_success=True, config_entry=None)
    return AudiSensor(coordinator, description, vehicle)


@pytest.mark.asyncio
async def test_auth0_timer_uses_the_timestamp_from_the_same_report(
    vehicle, monkeypatch
):
    monkeypatch.setattr(dt_util, "utcnow", lambda: datetime(2025, 1, 1, 10, tzinfo=UTC))
    block = {
        "climatisationState": "heatingAuxiliary",
        "carCapturedTimestamp": "2025-01-01T10:00:00Z",
        "remainingClimatisationTime_min": 1,
    }
    remaining = sensor(vehicle, "preheater_remaining")
    finish = sensor(vehicle, "preheater_end_time")
    for _ in range(2):
        await poll(vehicle, block)
        assert remaining.available and remaining.native_value == 1
        assert finish.available
        assert finish.native_value == datetime(2025, 1, 1, 10, 1, tzinfo=UTC)
        assert vehicle.remaining_climatisation_time == 1
        assert vehicle.preheater_duration is None

    await poll(vehicle, {"climatisationState": "off"})
    assert not remaining.available
    assert not finish.available
    assert vehicle.remaining_climatisation_time is None


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["heatingAuxiliary", "off"])
async def test_zero_is_only_a_reading_while_the_heater_is_active(
    vehicle, state
):
    await poll(
        vehicle,
        {
            "climatisationState": state,
            "carCapturedTimestamp": "2025-01-01T10:01:00Z",
            "remainingClimatisationTime_min": 0,
        },
    )
    remaining = sensor(vehicle, "preheater_remaining")
    if state == "off":
        assert not remaining.available
        assert remaining.native_value is None
        assert vehicle.remaining_climatisation_time is None
    else:
        assert remaining.available and remaining.native_value == 0
    assert vehicle.preheater_end_time_supported
    assert not sensor(vehicle, "preheater_end_time").available


@pytest.mark.asyncio
async def test_minutes_without_a_timestamp_cannot_give_an_end_time(vehicle):
    await poll(
        vehicle,
        {"climatisationState": "heatingAuxiliary", "remainingClimatisationTime_min": 8},
    )
    assert vehicle.preheater_remaining == 8
    assert vehicle.preheater_end_time is None


@pytest.mark.asyncio
async def test_legacy_report_keeps_its_duration_and_remaining_time(vehicle):
    vehicle._vehicle.state["preheaterState"] = {
        "climatisationStateReport": {
            "remainingClimateTime": "7",
            "climatisationDuration": "30",
        }
    }
    await poll(vehicle, {})
    assert vehicle.preheater_remaining_supported and vehicle.preheater_remaining == 7
    assert vehicle.preheater_duration_supported and vehicle.preheater_duration == 30
    assert not vehicle.preheater_end_time_supported


@pytest.mark.asyncio
async def test_auxiliary_minutes_replace_a_previous_regular_climate_report(vehicle):
    vehicle._vehicle.state["remainingClimatisationTime"] = 20
    await poll(
        vehicle,
        {"climatisationState": "heatingAuxiliary", "remainingClimatisationTime_min": 3},
    )
    assert vehicle.remaining_climatisation_time == 3


@pytest.mark.asyncio
async def test_idle_without_minutes_registers_the_heater_sensors(vehicle):
    await poll(vehicle, {"climatisationState": "off"})
    assert vehicle.preheater_remaining_supported
    assert vehicle.preheater_end_time_supported
    assert not sensor(vehicle, "preheater_remaining").available


@pytest.mark.asyncio
async def test_countdown_keeps_one_deadline_for_a_heating_cycle(vehicle, monkeypatch):
    start = datetime(2025, 1, 1, 10, tzinfo=UTC)
    now = start + timedelta(seconds=19)
    monkeypatch.setattr(dt_util, "utcnow", lambda: now)
    report = {
        "climatisationState": "heatingAuxiliary",
        "carCapturedTimestamp": start.isoformat(),
        "remainingClimatisationTime_min": 10,
    }
    await poll(vehicle, report)
    finish = start + timedelta(minutes=10)
    assert vehicle.preheater_end_time == finish
    assert vehicle.preheater_remaining == 10

    now = start + timedelta(seconds=65)
    assert vehicle.preheater_remaining == vehicle.remaining_climatisation_time == 9
    await poll(vehicle, dict(report, remainingClimatisationTime_min=9))
    assert vehicle.preheater_remaining == 9
    assert vehicle.preheater_end_time == finish
    now = finish + timedelta(seconds=1)
    await poll(vehicle, report)
    assert vehicle.preheater_remaining == 0
    assert vehicle.preheater_end_time == finish

    await poll(
        vehicle, {"climatisationState": "off", "remainingClimatisationTime_min": 0}
    )
    assert vehicle.preheater_end_time is None
    now += timedelta(minutes=2)
    await poll(vehicle, dict(report, carCapturedTimestamp=now.isoformat()))
    assert vehicle.preheater_end_time == now + timedelta(minutes=10)


@pytest.mark.asyncio
async def test_first_poll_after_start_uses_current_remaining_minutes(
    vehicle, monkeypatch
):
    start = datetime(2025, 1, 1, 10, tzinfo=UTC)
    monkeypatch.setattr(
        dt_util, "utcnow", lambda: start + timedelta(minutes=3, seconds=17)
    )
    await poll(
        vehicle,
        {
            "climatisationState": "heatingAuxiliary",
            "carCapturedTimestamp": start.isoformat(),
            "remainingClimatisationTime_min": 7,
        },
    )
    assert vehicle.preheater_remaining == 7
    assert vehicle.preheater_end_time == start + timedelta(minutes=10)


@pytest.mark.asyncio
async def test_local_tick_publishes_next_minute_and_stop_cancels_the_timer(
    vehicle, monkeypatch
):
    start = datetime(2025, 1, 1, 10, tzinfo=UTC)
    now = start + timedelta(seconds=19)
    monkeypatch.setattr(dt_util, "utcnow", lambda: now)
    family = next(
        item for item in SENSOR_DESCRIPTIONS if item.key == "preheater_remaining"
    )
    coordinator = Mock(last_update_success=True, config_entry=None)
    entity = AudiCountdownSensor(coordinator, family, vehicle)
    entity.hass = Mock()
    writes = []
    monkeypatch.setattr(
        entity, "async_write_ha_state", lambda: writes.append(entity.native_value)
    )
    schedule = Mock(side_effect=lambda *args: Mock())
    monkeypatch.setattr(
        "custom_components.audiconnect.audi_entity.async_track_point_in_utc_time",
        schedule,
    )

    await poll(
        vehicle,
        {
            "climatisationState": "heatingAuxiliary",
            "carCapturedTimestamp": start.isoformat(),
            "remainingClimatisationTime_min": 10,
        },
    )
    await entity.async_added_to_hass()
    _, tick, when = schedule.call_args.args
    assert when == start + timedelta(minutes=1)
    now = when
    tick(now)
    assert writes == [9]
    assert schedule.call_args.args[2] == start + timedelta(minutes=2)
    cancel = entity._cancel_tick
    await poll(
        vehicle, {"climatisationState": "off", "remainingClimatisationTime_min": 0}
    )
    entity._handle_coordinator_update()
    cancel.assert_called_once_with()
    assert writes == [9, None]
    assert schedule.call_count == 2
