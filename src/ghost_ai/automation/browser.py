"""Playwright-based browser automation adapter with accessible locators and safety checks."""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import quote_plus, urlparse

from playwright.async_api import (
    Browser,
    BrowserContext,
    Page,
    Playwright,
    async_playwright,
)
from playwright.async_api import (
    Error as PlaywrightError,
)
from playwright.async_api import (
    TimeoutError as PlaywrightTimeoutError,
)

from ghost_ai.automation.base import (
    BrowserAdapter,
    BrowserPageInfo,
    BrowserSearchResult,
    BrowserTabInfo,
    DownloadResult,
    ScreenshotResult,
)
from ghost_ai.automation.errors import (
    AutomationBlockedError,
    AutomationTimeoutError,
    BrowserAutomationError,
    automation_logger,
)
from ghost_ai.automation.permissions import AutomationPermissionGuard
from ghost_ai.config.settings import Settings

_CAPTCHA_MARKERS = (
    "verify you are human",
    "cf-turnstile",
    "g-recaptcha",
    "hcaptcha",
    "unusual traffic from your computer",
    "are you a robot",
)

_SEARCH_URL_TEMPLATES = {
    "duckduckgo": "https://html.duckduckgo.com/html/?q={query}",
    "google": "https://www.google.com/search?q={query}",
    "bing": "https://www.bing.com/search?q={query}",
}


def _validate_http_url(raw_url: str) -> str:
    parsed = urlparse(raw_url.strip())
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise BrowserAutomationError(
            f"Invalid or unsupported URL '{raw_url}'. Only http:// and https:// URLs are allowed.",
            action="browser_open",
        )
    return raw_url.strip()


def _default_filename(prefix: str, ext: str) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    return f"{prefix}_{stamp}.{ext}"


class PlaywrightBrowserAdapter(BrowserAdapter):
    """Async Playwright browser adapter supporting headless and visible modes."""

    def __init__(
        self,
        settings: Settings,
        permission_guard: AutomationPermissionGuard,
        *,
        playwright_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._guard = permission_guard
        self._playwright_factory = playwright_factory or async_playwright
        self._lock = asyncio.Lock()
        self._playwright_cm: Any | None = None
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._pages: list[Page] = []
        self._active_index: int = 0

    @property
    def timeout_ms(self) -> int:
        return max(1000, int(self._settings.ghost_automation_timeout_seconds * 1000))

    async def _ensure_page(self) -> Page:
        async with self._lock:
            if self._browser is None:
                try:
                    self._playwright_cm = self._playwright_factory()
                    self._playwright = await self._playwright_cm.start()
                    launch_kwargs: dict[str, Any] = {
                        "headless": self._settings.ghost_browser_headless,
                    }
                    if self._settings.ghost_browser_channel:
                        launch_kwargs["channel"] = self._settings.ghost_browser_channel
                    self._browser = await self._playwright.chromium.launch(**launch_kwargs)
                    self._context = await self._browser.new_context(accept_downloads=True)
                    self._context.set_default_timeout(self.timeout_ms)
                    page = await self._context.new_page()
                    page.set_default_timeout(self.timeout_ms)
                    self._pages = [page]
                    self._active_index = 0
                except Exception as exc:
                    await self._cleanup_unlocked()
                    raise BrowserAutomationError(
                        f"Failed to launch Playwright browser: {exc}",
                        action="browser_init",
                    ) from exc

            if not self._pages:
                assert self._context is not None
                page = await self._context.new_page()
                page.set_default_timeout(self.timeout_ms)
                self._pages.append(page)
                self._active_index = 0

            self._active_index = min(self._active_index, len(self._pages) - 1)
            return self._pages[self._active_index]

    async def _cleanup_unlocked(self) -> None:
        for res in (self._context, self._browser):
            if res is not None:
                try:
                    await res.close()
                except (PlaywrightError, RuntimeError, OSError) as exc:
                    automation_logger.debug("Ignoring browser cleanup error: %s", exc)
        if self._playwright_cm is not None:
            try:
                await self._playwright_cm.__aexit__(None, None, None)
            except (PlaywrightError, RuntimeError, OSError) as exc:
                automation_logger.debug("Ignoring playwright context exit error: %s", exc)
        self._pages = []
        self._active_index = 0
        self._context = None
        self._browser = None
        self._playwright = None
        self._playwright_cm = None

    async def close(self) -> None:
        async with self._lock:
            await self._cleanup_unlocked()

    async def _check_not_blocked(self, page: Page, action: str) -> None:
        try:
            html_snippet = (await page.content())[:12000].lower()
        except (PlaywrightError, RuntimeError):
            return
        for marker in _CAPTCHA_MARKERS:
            if marker in html_snippet:
                raise AutomationBlockedError(
                    "Target page presented a CAPTCHA or anti-bot verification gate; Ghost AI will not bypass it.",
                    action=action,
                )

    async def _extract_page_info(
        self,
        page: Page,
        *,
        max_chars: int = 8000,
        results: list[BrowserSearchResult] | None = None,
    ) -> BrowserPageInfo:
        title = await page.title()
        raw_text = await page.inner_text("body")
        cleaned = "\n".join(line.strip() for line in raw_text.splitlines() if line.strip())
        links_count = await page.locator("a").count()
        return BrowserPageInfo(
            url=page.url,
            title=title,
            text=cleaned[:max_chars],
            links_count=links_count,
            results=results or [],
        )

    async def open_url(self, url: str) -> BrowserPageInfo:
        safe_url = _validate_http_url(url)
        page = await self._ensure_page()
        try:
            await page.goto(safe_url, wait_until="domcontentloaded", timeout=self.timeout_ms)
            await self._check_not_blocked(page, "browser_open")
            return await self._extract_page_info(page)
        except AutomationBlockedError:
            raise
        except (PlaywrightTimeoutError, TimeoutError) as exc:
            raise AutomationTimeoutError(
                f"Timed out loading '{safe_url}'.",
                action="browser_open",
            ) from exc
        except Exception as exc:
            raise BrowserAutomationError(
                f"Failed to open '{safe_url}': {exc}",
                action="browser_open",
            ) from exc

    async def search(
        self,
        query: str,
        *,
        engine: str = "duckduckgo",
        max_results: int = 5,
    ) -> BrowserPageInfo:
        clean_query = query.strip()
        if not clean_query:
            raise BrowserAutomationError("Search query cannot be empty.", action="browser_search")
        engine_key = engine.strip().lower()
        template = _SEARCH_URL_TEMPLATES.get(engine_key)
        if template is None:
            raise BrowserAutomationError(
                f"Unsupported search engine '{engine}'. Choose from {sorted(_SEARCH_URL_TEMPLATES)}.",
                action="browser_search",
            )

        target_url = template.format(query=quote_plus(clean_query))
        page = await self._ensure_page()
        try:
            await page.goto(target_url, wait_until="domcontentloaded", timeout=self.timeout_ms)
            await self._check_not_blocked(page, "browser_search")
            results = await self._extract_search_results(page, engine_key, max_results)
            return await self._extract_page_info(page, results=results)
        except AutomationBlockedError:
            raise
        except (PlaywrightTimeoutError, TimeoutError) as exc:
            raise AutomationTimeoutError(
                f"Search timed out on '{engine_key}'.",
                action="browser_search",
            ) from exc
        except Exception as exc:
            raise BrowserAutomationError(
                f"Search failed: {exc}",
                action="browser_search",
            ) from exc

    async def _extract_search_results(
        self,
        page: Page,
        engine: str,
        max_results: int,
    ) -> list[BrowserSearchResult]:
        selectors = {
            "duckduckgo": ".result",
            "google": "div.g",
            "bing": "li.b_algo",
        }
        container = page.locator(selectors[engine])
        count = min(await container.count(), max_results)
        results: list[BrowserSearchResult] = []
        for idx in range(count):
            item = container.nth(idx)
            link = item.locator("a").first
            if await link.count() == 0:
                continue
            title = (await link.inner_text()).strip()
            href = (await link.get_attribute("href")) or ""
            snippet = (await item.inner_text()).strip()
            if title and href:
                results.append(
                    BrowserSearchResult(
                        title=title,
                        url=href,
                        snippet=snippet[:300],
                    )
                )
        return results

    async def read_page(self, *, max_chars: int = 8000) -> BrowserPageInfo:
        page = await self._ensure_page()
        try:
            await self._check_not_blocked(page, "browser_read_page")
            return await self._extract_page_info(page, max_chars=max_chars)
        except AutomationBlockedError:
            raise
        except (PlaywrightTimeoutError, TimeoutError) as exc:
            raise AutomationTimeoutError("Timed out reading active page.", action="browser_read_page") from exc
        except Exception as exc:
            raise BrowserAutomationError(f"Failed to read page: {exc}", action="browser_read_page") from exc

    async def _find_clickable(self, page: Page, target: str, role: str | None) -> Any:
        if role:
            loc = page.get_by_role(role, name=target).first  # type: ignore[arg-type]
            if await loc.count() > 0:
                return loc
        for candidate in (
            page.get_by_role("button", name=target).first,
            page.get_by_role("link", name=target).first,
            page.get_by_label(target).first,
            page.get_by_text(target, exact=False).first,
        ):
            if await candidate.count() > 0:
                return candidate
        return page.locator(target).first

    async def _find_input(self, page: Page, field: str) -> Any:
        for candidate in (
            page.get_by_label(field).first,
            page.get_by_placeholder(field).first,
            page.get_by_role("textbox", name=field).first,
        ):
            if await candidate.count() > 0:
                return candidate
        return page.locator(field).first

    async def click(self, target: str, *, role: str | None = None) -> BrowserPageInfo:
        page = await self._ensure_page()
        try:
            before_url = str(page.url)
            before_title = str(await page.title())

            locator = await self._find_clickable(page, target, role)
            if await locator.count() == 0:
                raise BrowserAutomationError(
                    f"Target '{target}' not found before clicking.",
                    action="browser_click",
                )

            # Re-verify target visibility, enabled state, and stable page URL right before clicking.
            rechecked = await self._find_clickable(page, target, role)
            if await rechecked.count() == 0:
                raise BrowserAutomationError(
                    f"Target '{target}' disappeared during pre-click recheck.",
                    action="browser_click",
                )
            if hasattr(rechecked, "is_visible") and not await rechecked.is_visible():
                raise BrowserAutomationError(
                    f"Target '{target}' is not visible before clicking.",
                    action="browser_click",
                )
            if hasattr(rechecked, "is_enabled") and not await rechecked.is_enabled():
                raise BrowserAutomationError(
                    f"Target '{target}' is disabled before clicking.",
                    action="browser_click",
                )
            if str(page.url) != before_url:
                raise BrowserAutomationError(
                    f"Page URL changed unexpectedly before clicking '{target}'.",
                    action="browser_click",
                )

            await rechecked.click(timeout=self.timeout_ms)
            await page.wait_for_load_state("domcontentloaded", timeout=self.timeout_ms)
            await self._check_not_blocked(page, "browser_click")
            info = await self._extract_page_info(page)
            info.verification = {
                "target": target,
                "target_rechecked": True,
                "verified_after": True,
                "before_url": before_url,
                "after_url": info.url,
                "before_title": before_title,
                "after_title": info.title,
                "url_changed": info.url != before_url,
                "title_changed": info.title != before_title,
            }
            return info
        except (AutomationBlockedError, AutomationTimeoutError, BrowserAutomationError):
            raise
        except (PlaywrightTimeoutError, TimeoutError) as exc:
            raise AutomationTimeoutError(
                f"Timed out clicking '{target}'.",
                action="browser_click",
            ) from exc
        except Exception as exc:
            raise BrowserAutomationError(
                f"Failed to click '{target}': {exc}",
                action="browser_click",
            ) from exc

    async def type_text(
        self,
        field: str,
        text: str,
        *,
        submit: bool = False,
    ) -> dict[str, Any]:
        page = await self._ensure_page()
        try:
            locator = await self._find_input(page, field)
            await locator.fill(text, timeout=self.timeout_ms)
            if submit:
                await locator.press("Enter", timeout=self.timeout_ms)
                await page.wait_for_load_state("domcontentloaded", timeout=self.timeout_ms)
            return {
                "field": field,
                "submitted": submit,
                "url": page.url,
                "title": await page.title(),
            }
        except (PlaywrightTimeoutError, TimeoutError) as exc:
            raise AutomationTimeoutError(
                f"Timed out typing into '{field}'.",
                action="browser_type",
            ) from exc
        except Exception as exc:
            raise BrowserAutomationError(
                f"Failed to type into '{field}': {exc}",
                action="browser_type",
            ) from exc

    async def scroll(
        self,
        *,
        direction: Literal["down", "up"] = "down",
        amount: int = 600,
    ) -> dict[str, Any]:
        page = await self._ensure_page()
        delta_y = amount if direction == "down" else -amount
        try:
            await page.mouse.wheel(0, delta_y)
            return {"direction": direction, "amount": amount, "url": page.url}
        except Exception as exc:
            raise BrowserAutomationError(
                f"Scroll failed: {exc}",
                action="browser_scroll",
            ) from exc

    async def screenshot(
        self,
        *,
        filename: str | None = None,
        full_page: bool = False,
    ) -> ScreenshotResult:
        page = await self._ensure_page()
        chosen = filename or _default_filename("browser", "png")
        output_path = self._guard.resolve_approved_output_path(chosen, subdir="screenshots")
        try:
            await page.screenshot(path=str(output_path), full_page=full_page, timeout=self.timeout_ms)
            viewport = page.viewport_size or {}
            return ScreenshotResult(
                path=str(output_path),
                width=viewport.get("width"),
                height=viewport.get("height"),
                source="browser",
            )
        except (PlaywrightTimeoutError, TimeoutError) as exc:
            raise AutomationTimeoutError("Browser screenshot timed out.", action="browser_screenshot") from exc
        except Exception as exc:
            raise BrowserAutomationError(
                f"Screenshot failed: {exc}",
                action="browser_screenshot",
            ) from exc

    async def manage_tabs(
        self,
        action: Literal["list", "new", "switch", "close"],
        *,
        tab_index: int | None = None,
        url: str | None = None,
    ) -> dict[str, Any]:
        await self._ensure_page()
        assert self._context is not None

        if action == "new":
            page = await self._context.new_page()
            page.set_default_timeout(self.timeout_ms)
            self._pages.append(page)
            self._active_index = len(self._pages) - 1
            if url:
                safe_url = _validate_http_url(url)
                await page.goto(safe_url, wait_until="domcontentloaded", timeout=self.timeout_ms)
        elif action == "switch":
            if tab_index is None or tab_index < 0 or tab_index >= len(self._pages):
                raise BrowserAutomationError(
                    f"Invalid tab_index {tab_index}; open tabs: {len(self._pages)}.",
                    action="browser_manage_tabs",
                )
            self._active_index = tab_index
            await self._pages[self._active_index].bring_to_front()
        elif action == "close":
            target_idx = self._active_index if tab_index is None else tab_index
            if target_idx < 0 or target_idx >= len(self._pages):
                raise BrowserAutomationError(
                    f"Invalid tab_index {target_idx}.",
                    action="browser_manage_tabs",
                )
            closing = self._pages.pop(target_idx)
            await closing.close()
            if not self._pages:
                fresh = await self._context.new_page()
                fresh.set_default_timeout(self.timeout_ms)
                self._pages.append(fresh)
                self._active_index = 0
            else:
                self._active_index = min(self._active_index, len(self._pages) - 1)

        tabs = [
            BrowserTabInfo(
                index=idx,
                url=p.url,
                title=await p.title(),
                active=(idx == self._active_index),
            ).model_dump()
            for idx, p in enumerate(self._pages)
        ]
        return {"active_tab": self._active_index, "tabs": tabs}

    async def download_file(
        self,
        target: str,
        *,
        filename: str | None = None,
    ) -> DownloadResult:
        page = await self._ensure_page()
        try:
            locator = await self._find_clickable(page, target, None)
            async with page.expect_download(timeout=self.timeout_ms) as download_info:
                await locator.click(timeout=self.timeout_ms)
            download = await download_info.value
            suggested = download.suggested_filename or _default_filename("download", "bin")
            output_path = self._guard.resolve_approved_output_path(
                filename or suggested,
                subdir="downloads",
            )
            await download.save_as(str(output_path))
            size_bytes = output_path.stat().st_size if output_path.exists() else 0
            return DownloadResult(
                path=str(output_path),
                suggested_filename=suggested,
                size_bytes=size_bytes,
            )
        except (PlaywrightTimeoutError, TimeoutError) as exc:
            raise AutomationTimeoutError(
                f"Download timed out for '{target}'.",
                action="browser_download",
            ) from exc
        except Exception as exc:
            raise BrowserAutomationError(
                f"Download failed for '{target}': {exc}",
                action="browser_download",
            ) from exc
