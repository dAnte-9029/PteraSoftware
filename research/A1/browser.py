from playwright.sync_api import sync_playwright
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()
with sync_playwright() as pw:
    b = pw.chromium.launch(args=["--no-sandbox"])
    p = b.new_page(viewport={"width": 1440, "height": 950}, offline=True)
    errors = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.goto((root / "wing.html").as_uri())
    assert not errors, errors

    def shot(name):
        p.screenshot(path=root / (name + ".png"), full_page=True)

    shot("model")
    p.click("#play")
    p.wait_for_timeout(400)
    p.click("#play")
    assert float(p.input_value("#scrub")) > 0
    p.click("#topview")
    p.click("#l1")
    shot("mesh")
    p.click("#l0")
    p.click("#front")
    p.click("#side")
    p.click("#reset")
    p.click("#l0")
    p.click("#l1")
    p.click("#l7")
    p.select_option("#kind", index=1)
    p.select_option("#gain", "10")
    p.click("#front")
    shot("static")
    p.click("#iso")
    p.select_option("#kind", index=2)
    shot("mode")
    p.mouse.move(600, 400)
    p.mouse.down()
    p.mouse.move(690, 430)
    p.mouse.up()
    p.mouse.wheel(0, -200)
    p.click("#l6")
    p.select_option("#kind", index=6)
    assert not errors, errors
    print("offline controls OK", b.version)
    b.close()
