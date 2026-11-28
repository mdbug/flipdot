import importlib
import sys
import types


class _SyncThread:
    """Drop-in for threading.Thread that runs the target inline on start()."""

    def __init__(self, target=None, **_kwargs):
        self._target = target

    def start(self):
        if self._target is not None:
            self._target()


def _load_clock_module(monkeypatch):
    weather_stub = types.SimpleNamespace(
        get_weather_forecast=lambda: {
            "current_temperature": 20,
            "max_temperature_today": 25,
            "hourly_rain_forecast": [],
        }
    )
    monkeypatch.setitem(sys.modules, "app.services.weather", weather_stub)
    sys.modules.pop("app.modes.clock", None)
    return importlib.import_module("app.modes.clock")


class FakeDateTime:
    @classmethod
    def now(cls):
        class Now:
            hour = 5

            @staticmethod
            def strftime(fmt):
                if fmt == "%d.%m.%y":
                    return "13.06.26"
                if fmt == "%H:%M":
                    return "05:42"
                raise AssertionError("unexpected format")

        return Now()


def test_get_weather_uses_hourly_cache(monkeypatch):
    clock_module = _load_clock_module(monkeypatch)
    now = {"value": 0.0}

    def fake_time():
        return now["value"]

    calls = {"count": 0}

    def fake_weather():
        calls["count"] += 1
        return {
            "current_temperature": 20,
            "max_temperature_today": 25,
            "hourly_rain_forecast": [],
        }

    monkeypatch.setattr(clock_module.time, "time", fake_time)
    monkeypatch.setattr(clock_module, "get_weather_forecast", fake_weather)
    # The refresh runs on a background thread in production; run it inline here
    # so the cache-hit assertions stay deterministic.
    monkeypatch.setattr(clock_module.threading, "Thread", _SyncThread)

    clock = clock_module.Clock(width=28, height=28)
    now["value"] = 0.1
    clock.get_weather()
    assert calls["count"] == 1

    now["value"] = 120.0
    clock.get_weather()
    assert calls["count"] == 1

    now["value"] = 3601.0
    clock.get_weather()
    assert calls["count"] == 2


def test_get_frame_respects_clock_interval(monkeypatch):
    clock_module = _load_clock_module(monkeypatch)
    now = {"value": 0.0}

    def fake_time():
        return now["value"]

    monkeypatch.setattr(clock_module.time, "time", fake_time)
    clock = clock_module.Clock(width=28, height=28)

    calls = {"count": 0}

    def fake_update():
        calls["count"] += 1
        clock.last_frame_update = now["value"]

    monkeypatch.setattr(clock, "update_frame", fake_update)

    now["value"] = 0.1
    clock.get_frame()
    assert calls["count"] == 1

    now["value"] = 0.5
    clock.get_frame()
    assert calls["count"] == 1

    now["value"] = 1.2
    clock.get_frame()
    assert calls["count"] == 2


def test_update_frame_draws_hour_progress_bar(monkeypatch):
    clock_module = _load_clock_module(monkeypatch)
    monkeypatch.setattr(clock_module, "datetime", FakeDateTime)
    monkeypatch.setattr(clock_module.Clock, "get_weather", lambda self: None)

    clock = clock_module.Clock(width=28, height=28)
    clock.update_frame()

    assert (clock.frame[25, 1:27] == 1).all()
    assert (clock.frame[27, 1:27] == 1).all()
    assert (clock.frame[26, 2 : 2 + 5] == 1).all()


def test_update_settings_validates_style(monkeypatch):
    clock_module = _load_clock_module(monkeypatch)
    clock = clock_module.Clock(width=28, height=28)

    assert clock.get_settings() == {"style": "digital", "seconds": False}

    assert clock.update_settings(style="analog") == {"style": "analog", "seconds": False}
    assert clock.style == "analog"

    # Unknown styles are ignored, leaving the previous value intact.
    assert clock.update_settings(style="bogus") == {"style": "analog", "seconds": False}
    assert clock.style == "analog"


def test_update_settings_toggles_second_hand(monkeypatch):
    clock_module = _load_clock_module(monkeypatch)
    clock = clock_module.Clock(width=28, height=28)

    assert clock.seconds is False
    assert clock.update_settings(style="analog", seconds=True) == {
        "style": "analog",
        "seconds": True,
    }
    assert clock.seconds is True

    # Omitting ``seconds`` leaves the toggle untouched.
    assert clock.update_settings(style="digital")["seconds"] is True
    assert clock.update_settings(style="digital", seconds=False)["seconds"] is False


def test_second_hand_only_rendered_when_enabled(monkeypatch):
    clock_module = _load_clock_module(monkeypatch)
    monkeypatch.setattr(clock_module, "datetime", FakeNoonDateTime)
    monkeypatch.setattr(clock_module.Clock, "get_weather", lambda self: None)

    clock = clock_module.Clock(width=28, height=28)
    clock.update_settings(style="analog")
    clock.update_frame()
    without_seconds = clock.frame.copy()

    clock.update_settings(style="analog", seconds=True)
    clock.update_frame()
    with_seconds = clock.frame.copy()

    # At 12:00:30 the second hand sweeps straight down, carving dark pixels the
    # second-less face leaves white in the lower half of the dial.
    assert int(without_seconds.sum()) > int(with_seconds.sum())


def test_analog_render_lights_pixels(monkeypatch):
    clock_module = _load_clock_module(monkeypatch)
    monkeypatch.setattr(clock_module.Clock, "get_weather", lambda self: None)

    clock = clock_module.Clock(width=28, height=28)
    clock.update_settings(style="analog")
    clock.update_frame()

    frame = clock.frame
    assert frame.shape == (28, 28)
    assert frame.dtype.name == "uint8"
    # The white face should light a large block of pixels.
    assert int(frame.sum()) > 200
    # Black ticks/hands carve dark pixels out of the white face interior.
    assert (frame[8:20, 8:20] == 0).any()
    # The dial touches the left/top edges and leaves a 1px margin right/bottom.
    assert int(frame[:, 0].sum()) > 0
    assert int(frame[0, :].sum()) > 0
    assert int(frame[:, 27].sum()) == 0
    assert int(frame[27, :].sum()) == 0


class FakeNoonDateTime:
    @classmethod
    def now(cls):
        class Now:
            hour = 12
            minute = 0
            second = 30

            @staticmethod
            def strftime(fmt):
                raise AssertionError("strftime not used by the analog face")

        return Now()


def test_analog_face_is_mirror_symmetric_at_noon(monkeypatch):
    clock_module = _load_clock_module(monkeypatch)
    monkeypatch.setattr(clock_module, "datetime", FakeNoonDateTime)
    monkeypatch.setattr(clock_module.Clock, "get_weather", lambda self: None)

    clock = clock_module.Clock(width=28, height=28)
    clock.update_settings(style="analog")
    clock.update_frame()

    # At noon both hands point straight up, so the whole dial is symmetric about
    # the integer center column (13). Compare mirrored column pairs.
    frame = clock.frame
    for k in range(1, 13):
        assert (frame[:, 13 - k] == frame[:, 13 + k]).all()


def test_rain_strip_is_independent_of_forecast_order(monkeypatch):
    clock_module = _load_clock_module(monkeypatch)
    monkeypatch.setattr(clock_module, "datetime", FakeDateTime)

    entries = [
        {"time": "09:00", "rain_probability": 0.5},
        {"time": "12:00", "rain_probability": 1.0},
        {"time": "15:00", "rain_probability": 0.25},
    ]

    def render(forecast):
        clock = clock_module.Clock(width=28, height=28)
        monkeypatch.setattr(
            clock_module.Clock,
            "get_weather",
            lambda self: {
                "current_temperature": 20,
                "max_temperature_today": 25,
                "hourly_rain_forecast": forecast,
            },
        )
        clock.update_frame()
        return clock.frame.copy()

    sorted_frame = render(entries)
    shuffled_frame = render([entries[2], entries[0], entries[1]])

    assert (sorted_frame == shuffled_frame).all()
    # Each entry owns its own band: the 12:00 forecast (probability 1.0)
    # fills all four strip rows from column 13 up to the 15:00 band.
    assert (sorted_frame[20:24, 13:16] == 1).all()
    # The 15:00 forecast (0.25 -> one row) paints only the bottom strip row.
    assert (sorted_frame[23, 16:26] == 1).all()
    assert (sorted_frame[20:23, 16:26] == 0).all()


def _weather_clock(monkeypatch, results):
    """Build a Clock whose fetches return ``results`` in order, refreshing inline."""
    clock_module = _load_clock_module(monkeypatch)
    now = {"value": 0.0}
    calls = {"count": 0}

    def fake_weather():
        calls["count"] += 1
        return results[min(calls["count"] - 1, len(results) - 1)]

    monkeypatch.setattr(clock_module.time, "time", lambda: now["value"])
    monkeypatch.setattr(clock_module, "get_weather_forecast", fake_weather)
    monkeypatch.setattr(clock_module.threading, "Thread", _SyncThread)
    return clock_module, clock_module.Clock(width=28, height=28), now, calls


_GOOD_FORECAST = {
    "current_temperature": 20,
    "max_temperature_today": 25,
    "hourly_rain_forecast": [],
}


def test_failed_fetch_retries_within_a_minute(monkeypatch):
    """A failed fetch must not strand the clock for the full hourly interval."""
    _module, clock, now, calls = _weather_clock(monkeypatch, [{"error": "Invalid API key"}])

    now["value"] = 0.1
    clock.get_weather()
    assert calls["count"] == 1

    # Still inside the retry window: no new attempt yet.
    now["value"] = 30.0
    clock.get_weather()
    assert calls["count"] == 1

    # Past the retry window, and far short of the hourly interval.
    now["value"] = 61.0
    clock.get_weather()
    assert calls["count"] == 2


def test_successful_fetch_restores_the_hourly_interval(monkeypatch):
    """Recovery returns to the hourly cadence instead of polling every minute."""
    _module, clock, now, calls = _weather_clock(
        monkeypatch, [{"error": "API request failed"}, _GOOD_FORECAST]
    )

    now["value"] = 0.1
    clock.get_weather()
    now["value"] = 61.0
    # The retry refresh runs inline here, so its result is already visible.
    assert clock.get_weather() == _GOOD_FORECAST
    assert calls["count"] == 2

    # Back on the hourly cadence: a minute later is no longer due.
    now["value"] = 122.0
    clock.get_weather()
    assert calls["count"] == 2

    now["value"] = 3662.0
    clock.get_weather()
    assert calls["count"] == 3


def test_failed_fetch_is_logged(monkeypatch, caplog):
    """A discarded error payload must leave a trace of why weather is blank."""
    _module, clock, now, _calls = _weather_clock(monkeypatch, [{"error": "Invalid API key"}])

    with caplog.at_level("WARNING"):
        now["value"] = 0.1
        clock.get_weather()

    assert "Invalid API key" in caplog.text


def test_failed_fetch_keeps_the_last_good_forecast(monkeypatch):
    _module, clock, now, _calls = _weather_clock(
        monkeypatch, [_GOOD_FORECAST, {"error": "API request failed"}]
    )

    now["value"] = 0.1
    clock.get_weather()
    now["value"] = 3601.0
    clock.get_weather()

    assert clock.weather == _GOOD_FORECAST


def _render_with_weather(monkeypatch, weather):
    """Render one digital frame with ``weather`` as the cached forecast."""
    clock_module = _load_clock_module(monkeypatch)
    monkeypatch.setattr(clock_module, "datetime", FakeDateTime)
    monkeypatch.setattr(clock_module.Clock, "get_weather", lambda self: self.weather)
    clock = clock_module.Clock(width=28, height=28)
    clock.weather = weather
    clock.update_frame()
    return clock_module, clock


def test_sub_zero_temperatures_render_with_a_minus_sign(monkeypatch):
    """A frosty forecast used to raise on the missing '-' glyph and kill the app."""
    _, clock = _render_with_weather(
        monkeypatch,
        {"current_temperature": -3, "max_temperature_today": -1, "hourly_rain_forecast": []},
    )

    text_rows = clock.frame[14:19]
    # The readout starts with the two-pixel minus on the glyph's middle row.
    assert text_rows[2, 1:3].tolist() == [1, 1]
    assert text_rows[[0, 1, 3, 4], 1:3].sum() == 0


def test_empty_rain_forecast_renders_without_a_strip(monkeypatch):
    """Late in the day the API has no slots left for today; that must not raise."""
    _, clock = _render_with_weather(
        monkeypatch,
        {"current_temperature": 20, "max_temperature_today": 25, "hourly_rain_forecast": []},
    )

    assert clock.frame[14:19].any()
    assert clock.frame[20:24].sum() == 0


def test_temperature_readout_sheds_degree_signs_to_fit(monkeypatch):
    clock_module = _load_clock_module(monkeypatch)
    clock = clock_module.Clock(width=28, height=28)

    def readout(current, high):
        return clock._temperature_text(
            {"current_temperature": current, "max_temperature_today": high}
        )

    assert readout(10, 12) == "10°/12°"
    assert readout(-5, -1) == "-5°/-1°"
    assert readout(-10, -5) == "-10°/-5"
    assert readout(-12, -10) == "-12/-10"


def test_undrawable_forecast_is_dropped_and_the_time_stays(monkeypatch, caplog):
    """A malformed payload costs the weather readout, not the whole clock face."""
    with caplog.at_level("ERROR", logger="app.modes.clock"):
        _, clock = _render_with_weather(
            monkeypatch,
            {
                "current_temperature": 20,
                "max_temperature_today": 25,
                "hourly_rain_forecast": [{"time": "soon", "rain_probability": 0.5}],
            },
        )

    assert clock.weather is None
    assert clock.frame[14:24].sum() == 0
    # Date, time and the hour bar are still drawn.
    assert clock.frame[0:5].any()
    assert (clock.frame[25, 1:27] == 1).all()
    assert any("could not be drawn" in record.message for record in caplog.records)
