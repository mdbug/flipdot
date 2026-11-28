import numpy as np

from app.modes.contracts import ModeRegistry, RenderContext


def _context(width=28, height=28):
    return RenderContext(
        frame=np.zeros((height, width), dtype=np.uint8),
        pose_results=None,
        face_mesh_results=None,
        estimated_distance=None,
        mode_time=0.0,
        panel_width=width,
        panel_height=height,
    )


def test_render_unknown_mode_returns_empty_frame():
    registry = ModeRegistry()
    context = _context(10, 6)

    out = registry.render("missing", context)

    assert out.shape == (6, 10)
    assert out.dtype == np.uint8
    assert out.sum() == 0


def test_register_and_render_invokes_renderer():
    registry = ModeRegistry()
    context = _context(8, 8)

    def renderer(ctx):
        frame = np.zeros((ctx.panel_height, ctx.panel_width), dtype=np.uint8)
        frame[0, 0] = 1
        return frame

    registry.register("clock", renderer)
    out = registry.render("clock", context)

    assert out.shape == (8, 8)
    assert out[0, 0] == 1


def test_failing_renderer_yields_blank_frame_instead_of_raising(caplog):
    """A renderer bug must not escape and take the whole process down."""
    registry = ModeRegistry()

    def renderer(ctx):
        raise KeyError("Unsupported character '-'")

    registry.register("clock", renderer)
    with caplog.at_level("ERROR", logger="app.modes.contracts"):
        out = registry.render("clock", _context(10, 6))

    assert out.shape == (6, 10)
    assert out.dtype == np.uint8
    assert out.sum() == 0
    assert len(caplog.records) == 1
    assert "clock" in caplog.records[0].getMessage()
    assert caplog.records[0].exc_info is not None


def test_render_errors_are_logged_once_per_interval_per_mode(monkeypatch, caplog):
    """A renderer failing every frame must not write a traceback every frame."""
    import app.modes.contracts as contracts

    now = {"value": 100.0}
    monkeypatch.setattr(contracts.time, "monotonic", lambda: now["value"])
    registry = ModeRegistry()

    def renderer(ctx):
        raise ValueError("boom")

    registry.register("clock", renderer)
    registry.register("tetris", renderer)
    context = _context()

    with caplog.at_level("ERROR", logger="app.modes.contracts"):
        for _ in range(5):
            registry.render("clock", context)
        assert len(caplog.records) == 1

        # A different mode has its own throttle.
        registry.render("tetris", context)
        assert len(caplog.records) == 2

        now["value"] += ModeRegistry.RENDER_ERROR_LOG_INTERVAL_SEC + 1
        registry.render("clock", context)
        assert len(caplog.records) == 3


def test_recovered_renderer_is_used_again():
    registry = ModeRegistry()
    state = {"fail": True}

    def renderer(ctx):
        if state["fail"]:
            raise RuntimeError("transient")
        return np.ones((ctx.panel_height, ctx.panel_width), dtype=np.uint8)

    registry.register("clock", renderer)
    context = _context(4, 4)

    assert registry.render("clock", context).sum() == 0
    state["fail"] = False
    assert registry.render("clock", context).sum() == 16
