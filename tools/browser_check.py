"""Synthetic desktop/mobile acceptance. Screenshots stay in ignored artifacts."""

import os
from pathlib import Path
import socket
import tempfile
import threading
import time

import pymupdf as fitz
from playwright.sync_api import sync_playwright
import uvicorn


from folderocr import __version__
from folderocr.config import Paths

from folderocr.files import fingerprint
from folderocr.web import create_app
from folderocr.worker import process_job


def main():
    artifacts = Path("artifacts").absolute()
    artifacts.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="browser-", dir=artifacts))
    paths = Paths(root)
    paths.models = Path(".models").absolute()
    paths.initialize()
    source = paths.input / "synthetic.pdf"
    doc = fitz.open()
    print("Screens:", root, flush=True)
    for number in range(4):
        page = doc.new_page(width=420, height=594)
        page.insert_text((30, 50), f"RAILWAY INSPECTION PAGE {number + 1}", fontsize=18)
        page.insert_text((30, 100), "Brake valve and piping", fontsize=14)
        page.insert_text((350, 400), "VERTICAL LABEL", fontsize=12, rotate=90)
        page.draw_rect((50, 160, 300, 350), color=(0, 0, 0))
    doc.save(source)
    doc.close()
    app = create_app(paths, background=False)
    db = app.state.service.db
    job = db.enqueue(source, source.name, fingerprint(source))
    process_job(job["id"], paths)
    job = db.get(job["id"])
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=2)
    )
    thread = threading.Thread(
        target=server.run, kwargs={"sockets": [sock]}, daemon=True
    )
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("Dashboard did not start")
        time.sleep(0.1)
    try:
        with sync_playwright() as p:
            launch = {"headless": True}
            if os.getenv("OCR_BROWSER"):
                launch["executable_path"] = os.environ["OCR_BROWSER"]
            browser = p.chromium.launch(**launch)
            errors = []
            for width, height, mode in [(1440, 1000, "desktop"), (390, 844, "mobile")]:
                page = browser.new_page(viewport={"width": width, "height": height})
                page.on("pageerror", lambda e: errors.append(str(e)))
                base = f"http://127.0.0.1:{port}"
                page.goto(base)
                page.set_default_timeout(5500)
                page.locator(".job").first.wait_for()
                assert page.locator(".version").inner_text() == "v" + __version__
                page.on(
                    "response",
                    lambda r: errors.append(str(r.status) + " " + r.url)
                    if r.status >= 400
                    and not (
                        r.status == 409
                        and (
                            r.request.resource_type == "image"
                            or (r.request.method == "GET" and "/lines?rev=" in r.url)
                        )
                    )
                    else None,
                )
                page.screenshot(path=str(root / (mode + "-home.png")))
                assert page.evaluate(
                    "document.documentElement.scrollHeight<=innerHeight"
                )
                page.click("#config")
                page.get_by_text("Test folders", exact=True).click()
                page.wait_for_selector("text=All three folders are writable")
                page.keyboard.press("Escape")
                if mode == "mobile":
                    page.get_by_text("+ Scan", exact=True).click()
                assert page.locator("#color").input_value() == "preserve"
                assert page.locator("#bookmarks").input_value() == "yes"
                page.select_option("#compression", "lossless")
                assert page.locator("#color").is_disabled()
                assert page.locator("#color").input_value() == "preserve"
                page.select_option("#compression", "custom")
                data = Path(job["outputs"]["pdf"]).read_bytes()
                page.set_input_files(
                    "#files",
                    [
                        dict(name=name, mimeType="application/pdf", buffer=data)
                        for name in ("B.pdf", "A.pdf")
                    ],
                )
                page.wait_for_selector(".order img[src]")
                assert page.locator(".order").first.inner_text().startswith("A.pdf")
                first = page.locator(".order-grip").first
                target = page.locator(".order").nth(1)
                first.drag_to(target)
                assert page.locator(".order").first.inner_text().startswith("B.pdf")
                page.keyboard.press("Escape")
                if mode == "mobile":
                    page.get_by_text("Close", exact=True).click()
                page.locator(".job strong").first.click()
                page.wait_for_selector(
                    "#sourceFormat:text('No raster DPI')", state="attached"
                )
                page.wait_for_selector("#outputFormat:text('No raster DPI')")
                assert page.locator(".tools #detail").count() == 1
                page.wait_for_selector("#outPages img")
                page.wait_for_function("outPages.querySelector('img')?.naturalWidth>0")
                page.wait_for_timeout(380)
                page.screenshot(path=str(root / (mode + "-review.png")))
                for view_mode in ("PDF", "OCR only", "Overlay"):
                    page.get_by_text(view_mode, exact=True).click()
                    page.locator("#outPages .paper").first.dblclick(
                        position={"x": 35, "y": 65}
                    )
                    page.locator("#newText").wait_for()
                    page.keyboard.press("Escape")
                page.get_by_role("button", name="Tools", exact=False).click()
                page.get_by_role("button", name="Add text", exact=True).click()
                page.locator("#outPages .paper").first.click(
                    position={"x": 35, "y": 65}
                )
                page.locator("#newText").wait_for()
                page.keyboard.press("Escape")
                page.get_by_text("OCR only", exact=True).click()
                page.wait_for_selector("#outPages svg")
                if mode == "desktop":
                    # Hold one overlay read until an edit has advanced the revision.
                    first_page = page.input_value("#number")
                    revision = page.evaluate("doc.rev")
                    stale_url = f"**/pages/{first_page}/lines?rev={revision}"
                    suffix = stale_url.removeprefix("**")
                    delayed = []
                    page.route(stale_url, lambda route: delayed.append(route), times=1)
                    with page.expect_request(lambda r: r.url.endswith(suffix)):
                        page.get_by_text("Overlay", exact=True).click()
                    page.get_by_text("↻ Rotate", exact=True).click()
                    page.wait_for_function("!writing")
                    assert len(delayed) == 1
                    with page.expect_response(
                        lambda r: r.url.endswith(suffix) and r.status == 409
                    ):
                        delayed[0].continue_()
                    page.locator(f'#outPages [data-n="{first_page}"] svg').wait_for()
                    page.click("#undo")
                    page.wait_for_function("!writing")
                page.get_by_text("Overlay", exact=True).click()
                page.wait_for_selector("#outPages img")
                page.get_by_text("+", exact=True).click()
                page.wait_for_timeout(260)
                if mode == "desktop":
                    page.click("#raw")
                    page.wait_for_selector('#srcPages img[src*="/raw?"]')
                    page.click("#raw")
                    page.evaluate("srcPages.scrollTop=600;srcPages.scrollLeft=45")
                    page.wait_for_timeout(200)
                    assert page.evaluate(
                        "Math.abs(srcPages.scrollTop-outPages.scrollTop)<2&&Math.abs(srcPages.scrollLeft-outPages.scrollLeft)<2"
                    )
                    for _ in range(5):
                        page.get_by_text("+", exact=True).click()
                    page.wait_for_function(
                        "outPages.classList.contains('zoomed') && Array.from(outPages.images || outPages.querySelectorAll('img')).some(i => i.naturalWidth)"
                    )
                    viewport = page.locator("#outPages").bounding_box()
                    x, y = (
                        viewport["x"] + viewport["width"] / 2,
                        viewport["y"] + viewport["height"] / 2,
                    )
                    left = page.evaluate("outPages.scrollLeft")
                    page.mouse.move(x, y)
                    page.mouse.down()
                    page.mouse.move(x - 80, y, steps=5)
                    page.mouse.up()
                    assert page.evaluate("outPages.scrollLeft") > left
                    page.mouse.dblclick(x, y)
                    page.fill("#newText", "Added visible text")
                    page.select_option("#textLayer", "visible")
                    page.get_by_text("Apply to draft", exact=True).click()
                    page.wait_for_selector("#revision:text('Draft')")
                    page.get_by_text("OCR only", exact=True).click()
                    page.wait_for_function(
                        "outPages.textContent.includes('Added visible text')"
                    )
                    page.evaluate("scale(0)")
                    line = page.locator("#outPages text[data-line]").first
                    page.get_by_text("Overlay", exact=True).click()
                    for handle, dx, dy in [
                        ("move", -20, 15),
                        ("right", -12, 0),
                        ("left", 8, 0),
                        ("top", 0, -8),
                        ("bottom", 0, 5),
                        ("rotate", 8, 0),
                    ]:
                        if not page.locator(".ocr-handles").count():
                            line.click()
                        page.wait_for_function("!writing")
                        backdrop = line.evaluate_handle(
                            "(line) => line.closest('.paper').querySelector('img')"
                        )
                        grip = page.locator(f'[data-grip="{handle}"]').bounding_box()
                        assert grip
                        initial = line.evaluate(
                            "(line) => { const m = line.getScreenCTM(); return [m.a, m.b, m.e, m.f]; }"
                        )
                        with page.expect_response(
                            lambda r: r.url.endswith("/edit")
                            and r.request.method == "POST"
                        ) as saved:
                            x = grip["x"] + grip["width"] / 2
                            y = grip["y"] + grip["height"] / 2
                            page.mouse.move(x, y)
                            page.mouse.down()
                            for step in range(1, 5):
                                page.mouse.move(x + dx * step / 4, y + dy * step / 4)
                                preview = line.evaluate(
                                    "(line) => { const m = line.getScreenCTM(); return [m.a, m.b, m.e, m.f]; }"
                                )
                                if handle == "move":
                                    assert (
                                        abs(preview[2] - initial[2] - dx * step / 4) < 2
                                    )
                                    assert (
                                        abs(preview[3] - initial[3] - dy * step / 4) < 2
                                    )
                                if (
                                    handle in ("left", "right", "top", "bottom")
                                    and max(abs(dx), abs(dy)) * step / 4 >= 3
                                ):
                                    resized = page.locator(
                                        f'[data-grip="{handle}"]'
                                    ).bounding_box()
                                    assert (
                                        abs(
                                            resized["x"]
                                            + resized["width"] / 2
                                            - x
                                            - dx * step / 4
                                        )
                                        < 2
                                    )
                                    assert (
                                        abs(
                                            resized["y"]
                                            + resized["height"] / 2
                                            - y
                                            - dy * step / 4
                                        )
                                        < 2
                                    )
                                if handle == "rotate":
                                    from math import atan2, degrees

                                    change = degrees(
                                        atan2(preview[1], preview[0])
                                        - atan2(initial[1], initial[0])
                                    )
                                    assert abs((change + 180) % 360 - 180) < 25
                            before_release = line.bounding_box()
                            page.mouse.up()
                        assert saved.value.ok, saved.value.text()
                        page.wait_for_function("!writing")
                        after_save = line.bounding_box()
                        for metric in ("x", "y", "width", "height"):
                            assert (
                                abs(before_release[metric] - after_save[metric]) < 2
                            ), (handle, metric, before_release, after_save)
                        assert backdrop.evaluate(
                            "(image) => image !== null && image.isConnected"
                        )
                    assert page.locator(".ocr-handles [data-grip]").count() == 6
                    box = page.locator('[data-grip="move"]').bounding_box()
                    sheet = line.locator(
                        "xpath=ancestor::div[contains(@class,'paper')]"
                    ).bounding_box()
                    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
                    outside = sheet["x"] + sheet["width"] + box["width"] / 2 + 20
                    page.mouse.move(x, y)
                    page.mouse.down()
                    page.mouse.move(outside, y, steps=5)
                    page.wait_for_selector(".ocr-trash-blip.active")
                    page.mouse.move(x, y, steps=5)
                    page.wait_for_selector(".ocr-trash-blip.active", state="detached")
                    page.mouse.move(outside, y, steps=5)
                    page.mouse.up()
                    line.wait_for(state="detached")
                    page.keyboard.press("Control+z")
                    line.wait_for()
                    page.keyboard.press("Control+y")
                    line.wait_for(state="detached")
                    page.keyboard.press("Control+z")
                    line.wait_for()
                    line.click()
                    page.keyboard.press("Backspace")
                    line.wait_for(state="detached")
                    page.keyboard.press("Control+z")
                    line.wait_for()
                    for _ in range(7):
                        page.click("#undo")
                        page.wait_for_function("!writing")
                    page.wait_for_selector("#revision:text('Published')")
                    page.get_by_text("↻ Rotate", exact=True).click()
                    page.wait_for_selector("#revision:text('Draft')")
                    page.click("#undo")
                    page.wait_for_selector("#revision:text('Published')")
                page.get_by_text("+ Note", exact=True).click()
                page.fill("#nt", "Example note")
                page.get_by_text("Save note", exact=True).click()
                page.wait_for_selector("#toast:text('Saved')")
                assert page.evaluate(
                    "document.documentElement.scrollHeight<=innerHeight+1"
                )
                page.close()
            browser.close()
            assert not errors, errors
            print("DecypherPDF browser checks passed")
    finally:
        server.should_exit = True
        thread.join(timeout=10)


if __name__ == "__main__":
    main()
