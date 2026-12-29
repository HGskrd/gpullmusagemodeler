"""The component page shows real partials and stays apart from the calculator."""

import re

from app_factory import create_test_app


def test_every_component_is_listed_once_and_ids_are_unique():
    html = create_test_app().test_client().get("/components").text
    ids = re.findall(r'\sid="([^"]+)"', html)
    assert len(ids) == len(set(ids))
    sections = re.findall(r'<section class="cx-item[^"]*" id="([^"]+)"', html)
    assert sections
    nav = html.split('<nav class="cx-nav"')[1].split("</nav>")[0]
    assert re.findall(r'href="#([^"]+)"', nav) == sections


def test_page_shows_markup_as_text_and_blocks_writes_before_other_scripts():
    html = create_test_app().test_client().get("/components").text
    assert "&lt;a href=&#34;#&#34; class=&#34;button-like&#34;&gt;Link" in html
    scripts = re.findall(r'<script src="/static/([^"?]+)', html)
    assert scripts[0] == "components.js"


def test_page_is_not_in_the_calculator_navigation():
    client = create_test_app().test_client()
    assert "/components" not in client.get("/").text
    assert 'name="robots" content="noindex"' in client.get("/components").text
