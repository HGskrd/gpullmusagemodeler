"""Sliders show the ends of their scale and a value that can be typed."""

import re

from app_factory import create_test_app


def test_typed_value_sits_beside_every_memory_slider():
    html = create_test_app().test_client().get("/").text
    sliders = re.findall(r'<input id="((?:settings|eff)-[^"]+)" type="range"', html)
    assert sliders
    for slider in sliders:
        assert f'id="{slider}-value"' in html
        assert f'data-slider-value="#{slider}"' in html


def test_saved_percentages_are_not_shown_one_short():
    client = create_test_app().test_client()
    client.get("/")
    # 0.57 * 100 is 56.99… in floating point.
    response = client.post(
        "/settings/eff", data={"panel": "A", "key": "expert_reuse", "value": "57"}
    )
    assert response.status_code == 200
    field = re.search(r'<input id="eff-expert_reuse-A-value"[^>]*', response.text or "")
    html = field.group(0) if field else client.get("/").text
    assert re.search(r'id="eff-expert_reuse-A-value"[^>]*value="57"', html)
