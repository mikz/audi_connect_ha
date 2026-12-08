"""Replay vehicle reports through the Audi parser and sensor implementation."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_components.audiconnect.audi_api import json_loads
from custom_components.audiconnect.audi_connect_account import AudiConnectVehicle
from custom_components.audiconnect.audi_models import Vehicle, VehicleDataResponse
from custom_components.audiconnect.sensor import SENSOR_DESCRIPTIONS, AudiSensor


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
async def test_auth0_timer_uses_the_timestamp_from_the_same_report(vehicle):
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
async def test_zero_is_an_available_reading_and_creates_the_end_time_entity(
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
