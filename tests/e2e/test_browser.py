"""The web app in a real browser: clicks, streaming, saved state, small screens."""

import re

from playwright.sync_api import Page, expect


def open_report(page: Page, url: str) -> None:
    page.goto(url)
    page.locator("button.doc", has_text="report.pdf").click()
    page.locator("#preview-close").click()
    expect(page.locator("#question")).to_be_enabled(timeout=15_000)  # indexed


def ask(page: Page, question: str) -> None:
    page.locator("#question").fill(question)
    page.locator("#question").press("Enter")


def wait_for_answer(page: Page) -> None:
    """Until the answer is complete and saved: the page formats it when ``done`` arrives."""
    expect(page.locator(".message.assistant .body.rich")).to_have_count(1, timeout=15_000)


def test_clicking_a_document_opens_a_preview_of_the_pdf(page: Page, make_server_url):
    page.goto(make_server_url())
    page.locator("button.doc", has_text="report.pdf").click()

    preview = page.locator("#preview")
    expect(preview).to_have_attribute("open", "")
    expect(page.locator("#preview-title")).to_have_text("report.pdf")
    expect(page.locator("#preview-frame")).to_have_attribute("src", re.compile(r"/file$"))
    page.locator("#preview-close").click()
    expect(preview).not_to_have_attribute("open", "")

    page.locator("button.doc", has_text="report.pdf").click()  # Escape closes it too
    page.keyboard.press("Escape")
    expect(preview).not_to_have_attribute("open", "")
    expect(page.locator("#doc-title")).to_have_text("report.pdf")  # and it was selected


def test_an_answer_appears_word_by_word_and_cites_its_page(page: Page, make_server_url):
    open_report(page, make_server_url())
    ask(page, "What is the answer?")

    body = page.locator(".message.assistant .body")
    expect(body.locator(".thinking, .w").first).to_be_visible()
    # while it streams, the text arrives in whole words, never cut in the middle
    expect(body.locator(".w").first).to_be_attached(timeout=10_000)
    partial = body.inner_text()
    assert partial.strip() and not partial.endswith(("Th", "ans"))

    wait_for_answer(page)
    expect(body).to_contain_text("The answer is 42")
    expect(body).to_contain_text("annual figures.")

    page.locator(".message.assistant .cite").first.click()
    expect(page.locator("#source-panel")).to_be_visible()
    expect(page.locator("#source-text")).not_to_be_empty()


def test_a_reload_brings_back_the_document_and_the_conversation(page: Page, make_server_url):
    url = make_server_url()
    open_report(page, url)
    ask(page, "What is the answer?")
    wait_for_answer(page)

    page.reload()
    expect(page.locator("#doc-title")).to_have_text("report.pdf")
    expect(page.locator(".message.user .body")).to_have_text("What is the answer?")
    expect(page.locator(".message.assistant .body")).to_contain_text("The answer is 42")
    expect(page.locator("#conversations .conv")).to_have_count(1)


def test_a_restart_keeps_the_conversation(page: Page, make_server_url):
    open_report(page, make_server_url())
    ask(page, "What is the answer?")
    wait_for_answer(page)

    page.goto(make_server_url())  # restarted: same address, same data folder
    expect(page.locator(".message.user .body")).to_have_text("What is the answer?", timeout=15_000)
    expect(page.locator("#question")).to_be_enabled(timeout=15_000)  # loaded from the cache


def test_on_a_phone_the_documents_open_in_a_drawer(page: Page, make_server_url):
    page.set_viewport_size({"width": 390, "height": 800})
    page.goto(make_server_url())
    toggle = page.locator("#nav-toggle")
    expect(toggle).to_be_visible()

    toggle.click()
    expect(page.locator(".layout")).to_have_class(re.compile(r"\bnav-open\b"))
    expect(toggle).to_have_attribute("aria-expanded", "true")
    expect(page.locator("button.doc", has_text="report.pdf")).to_be_in_viewport()

    page.keyboard.press("Escape")
    expect(page.locator(".layout")).not_to_have_class(re.compile(r"\bnav-open\b"))
    expect(toggle).to_have_attribute("aria-expanded", "false")


def test_the_theme_switch_turns_on_the_dark_theme(page: Page, make_server_url):
    page.goto(make_server_url())
    html = page.locator("html")
    expect(html).not_to_have_attribute("data-theme", "dark")  # light by default
    page.locator("#theme-toggle").click()
    expect(html).to_have_attribute("data-theme", "dark")
    page.reload()
    expect(html).to_have_attribute("data-theme", "dark")  # remembered
