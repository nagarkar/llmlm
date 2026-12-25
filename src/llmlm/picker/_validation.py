"""Validate picker page URLs, candidate identities and saved picks before rendering."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import Choice, Page


def _on_host(url: str) -> bool:
    # Browsers strip tabs and line breaks before interpreting the URL's host.
    if any(char in url for char in "\t\r\n"):
        return False
    return url.startswith("/") and not url.startswith("//") and "\\" not in url


def _page_problems(page: Page) -> list[str]:
    problems: list[str] = []

    def path(what: str, url: str, of: str = "") -> None:
        if not _on_host(url):
            problems.append(
                f"{what} '{url}'{of} is not a path on the host: it must start with one '/'."
            )

    path("The way back", page.back_url)
    path("The post URL", page.post_url)
    path("The static prefix", page.static_prefix)
    if page.brand:
        for url in (
            page.brand.home_url,
            page.brand.logo_url,
            page.brand.favicon_url,
            page.brand.favicon_png_url,
            page.brand.touch_icon_url,
        ):
            if url:
                path("The brand URL", url)
    seen: set[str] = set()
    for choice in page.choices:
        if choice.id in seen:
            problems.append(f"Two choices carry the id '{choice.id}'.")
        seen.add(choice.id)
        files: set[str] = set()
        for candidate in choice.candidates:
            if candidate.file in files:
                problems.append(f"Choice '{choice.id}' offers the file '{candidate.file}' twice.")
            files.add(candidate.file)
            path("The image URL", candidate.url, f" of '{candidate.file}'")
        problems.extend(_page_pick_problems(choice, files))
    return problems


def _page_pick_problems(choice: Choice, files: set[str]) -> list[str]:
    problems: list[str] = []
    for position, pick in enumerate(choice.picks):
        if pick not in files:
            problems.append(
                f"Choice '{choice.id}' has the pick '{pick}', which is not one of its candidates."
            )
        elif pick in choice.picks[:position]:
            problems.append(f"Choice '{choice.id}' has the pick '{pick}' twice.")
    if not choice.several and len(choice.picks) > 1:
        problems.append(f"Choice '{choice.id}' takes one pick and has {len(choice.picks)}.")
    return problems
