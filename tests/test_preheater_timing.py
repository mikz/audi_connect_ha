"""Replay vehicle reports through the Audi parser and sensor implementation."""

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from homeassistant.util import dt as dt_util

from custom_components.audiconnect.audi_api import json_loads
from custom_components.audiconnect.audi_connect_account import (
    AudiConnectAccount,
    AudiConnectVehicle,
)
from custom_components.audiconnect.audi_models import Vehicle, VehicleDataResponse
from custom_components.audiconnect.audi_services import AudiService
from custom_components.audiconnect.sensor import (
    SENSOR_DESCRIPTIONS,
    AudiCountdownSensor,
    AudiSensor,
)


@pytest.fixture
def vehicle():
    return AudiConnectVehicle(AsyncMock(uses_auth0=True), Vehicle())


async def poll(vehicle, block, requests=None):
    payload = {"climatisation": {"auxiliaryHeatingStatus": {"value": block}}}
    if requests is not None:
        payload["climatisation"]["auxiliaryHeatingStatus"]["requests"] = requests
    vehicle._audi_service.get_stored_vehicle_data.return_value = VehicleDataResponse(
        json_loads(json.dumps(payload))
    )
    await vehicle.update_vehicle_statusreport()


@pytest.mark.asyncio
async def test_runtime_tracks_confirmed_starts_when_request_history_expires(vehicle):
    runtime = sensor(vehicle, "preheater_duration")
    report = {"climatisationState": "heatingAuxiliary", "remainingClimatisationTime_min": 7}
    start = {"requestId": "first", "operation": "start", "body": {"duration_min": 10}}
    await poll(vehicle, report, [dict(start, status="in_progress")])
    assert vehicle.preheater_duration_supported and not runtime.available
    success = dict(start, status="successful")
    await poll(vehicle, report, [success])
    assert runtime.native_value == 10
    await poll(vehicle, dict(report, remainingClimatisationTime_min=6), [])
    assert runtime.available and runtime.native_value == 10
    stop = {"requestId": "stop", "operation": "stop", "status": "successful"}
    await poll(vehicle, {"climatisationState": "off"}, [success, stop])
    assert runtime.native_value == 10 and vehicle.preheater_remaining is None
    await poll(vehicle, report, [success, dict(start, status="failed", body={"duration_min": 20})])
    assert runtime.native_value == 10
    new = dict(success, requestId="second", body={"duration_min": 25})
    await poll(vehicle, report, [success, new])
    assert runtime.native_value == 25


@pytest.mark.asyncio
async def test_confirmed_ha_command_supplies_runtime_without_a_cloud_echo(vehicle):
    account = AudiConnectAccount(None, "DE", None, 1)
    account._loggedin = True
    account._vehicles = [vehicle]
    account._audi_service = AsyncMock()
    account._audi_service.set_pre_heater.return_value = 15
    previous = {"requestId": "old", "operation": "start", "status": "successful",
                "body": {"duration_min": 10}}
    await poll(vehicle, {"climatisationState": "off"}, [previous])
    assert await account.set_vehicle_pre_heater(vehicle.vin, True, duration=15)
    await poll(vehicle, {"climatisationState": "heatingAuxiliary"}, [previous])
    assert vehicle.preheater_duration == 15
    account._audi_service.set_pre_heater.side_effect = RuntimeError("rejected")
    assert not await account.set_vehicle_pre_heater(vehicle.vin, True, duration=30)
    assert vehicle.preheater_duration == 15


@pytest.mark.asyncio
@pytest.mark.parametrize(("duration", "expected"), [(None, 30), (15, 15)])
async def test_runtime_matches_the_heater_command_audi_confirmed(duration, expected):
    api = AsyncMock()
    api.request.return_value = {"data": {"requestID": "command"}}
    service = AudiService(api, "DE", None, 1)
    service._bearer_token_json = {"access_token": "test"}
    service.check_bff_request_succeeded = AsyncMock()
    assert await service.set_pre_heater("vehicle", True, duration) == expected
    assert json.loads(api.request.call_args.kwargs["data"])["duration_min"] == expected
    service.check_bff_request_succeeded.assert_awaited_once_with("vehicle", "command")
    assert await service.set_pre_heater("vehicle", False) is None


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
