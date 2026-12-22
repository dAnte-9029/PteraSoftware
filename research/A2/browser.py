from pathlib import Path
import sys
from playwright.sync_api import sync_playwright

out = Path(sys.argv[1]).resolve()
with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page(offline=True, viewport={"width": 1480, "height": 970})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto((out / "wing.html").as_uri())

    def shot(name):
        assert not errors, errors
        page.screenshot(path=out / (name + ".png"), full_page=True)

    shot("overview")
    before = page.input_value("#slide")
    page.click("#play")
    page.wait_for_timeout(420)
    page.click("#play")
    assert before != page.input_value("#slide")
    page.select_option("#wing", index=1)
    page.select_option("#freq", index=0)
    page.click("#l3")
    page.click("#l5")
    page.select_option("#color", index=1)
    page.select_option("#channel", index=8)
    page.select_option("#station", index=1)
    page.click("#plot")
    page.click("#front")
    page.locator("#slide").fill("42")
    page.locator("#slide").dispatch_event("input")
    page.click("#iso")
    shot("stress")
    page.select_option("#color", index=2)
    page.select_option("#gain", index=1)
    page.click("#l4")
    page.click("#top")
    shot("mesh")
    page.click("#reset")
    assert not errors, errors
    print("offline", b.version, "OK")
