import pytest

pytest.importorskip("matplotlib")

from insurance_pricing.data import add_target
from insurance_pricing.model import build_pipeline, fit
from insurance_pricing.plots import plot_relativities
from insurance_pricing.relativities import glm_relativities


def test_relativity_chart_is_written(tmp_path, raw_df):
    data = add_target(raw_df)
    table, base = glm_relativities(fit(build_pipeline("glm"), data, kind="glm"), data)
    path = plot_relativities(table, base, tmp_path / "charts" / "relativities.png")
    assert path.exists()
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
