"""Fetch a URL and extract its main article content.

Uses trafilatura for boilerplate removal (nav, ads, footer) and to get a
clean text + title. Falls back to readability-style extraction when
trafilatura returns nothing.
"""
import ipaddress
import logging
import socket
import httpx
import trafilatura
from urllib.parse import urlparse

log = logging.getLogger(__name__)


class FetchError(Exception):
    pass


def _check_safe_url(url: str) -> None:
    """SSRF guard: reject URLs that resolve to private / loopback / link-local /
    metadata addresses (AWS 169.254.169.254, GCP, internal services, etc.).

    Resolves the host once and validates EVERY returned address — an attacker
    can't sneak in a public-then-private DNS rebind because we only fetch using
    the original hostname (httpx/Playwright re-resolve, but a TOCTOU-style
    attack still requires controlling DNS, which is acceptable risk for a
    local-only research tool). For stronger protection, switch to fetching by
    the validated IP and overriding Host header.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise FetchError(f"only http(s) URLs allowed: {url}")
    host = parsed.hostname
    if not host:
        raise FetchError(f"missing host in URL: {url}")

    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        raise FetchError(f"DNS resolution failed for {host}: {e}") from e

    for info in infos:
        ip_str = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            log.warning("ssrf-block: host=%s ip=%s url=%s", host, ip, url)
            raise FetchError(
                f"refused: {host} resolves to non-public address {ip} "
                f"(private/loopback/metadata)"
            )


# Chrome-on-macOS header set. Many bot-protected sites check the
# Sec-Fetch-* headers and bail if they're missing.
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,image/apng,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9,zh-TW;q=0.8,zh;q=0.7",
    "Accept-Encoding": "gzip, deflate, br",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
    "Sec-Ch-Ua": '"Google Chrome";v="131", "Chromium";v="131", "Not_A Brand";v="24"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Ch-Ua-Platform": '"macOS"',
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "Upgrade-Insecure-Requests": "1",
}


def _is_http_url(url: str) -> bool:
    p = urlparse(url)
    return p.scheme in ("http", "https") and bool(p.netloc)


def fetch_html(url: str, timeout: float = 25.0) -> tuple[str, dict]:
    """Return (html, debug_info). Raises FetchError on network/HTTP failure."""
    if not _is_http_url(url):
        raise FetchError(f"not a valid http(s) url: {url}")
    _check_safe_url(url)
    try:
        with httpx.Client(
            follow_redirects=True,
            timeout=timeout,
            headers=BROWSER_HEADERS,
            http2=False,
        ) as client:
            r = client.get(url)
            debug = {
                "status_code": r.status_code,
                "final_url": str(r.url),
                "content_type": r.headers.get("content-type", ""),
                "content_length": len(r.text),
            }
            if r.status_code >= 400:
                snippet = r.text[:300].replace("\n", " ").strip()
                raise FetchError(
                    f"HTTP {r.status_code} from {r.url} — body: {snippet!r}"
                )
            return r.text, debug
    except httpx.TimeoutException as e:
        raise FetchError(f"timeout after {timeout}s: {e}") from e
    except httpx.HTTPError as e:
        raise FetchError(f"network error: {type(e).__name__}: {e}") from e


def extract_article(html: str, url: str) -> tuple[str, str | None]:
    """Return (text, title). Raises FetchError if extraction yields nothing."""
    # primary: trafilatura with default settings
    text = trafilatura.extract(
        html,
        url=url,
        include_comments=False,
        include_tables=True,
        favor_recall=False,
    )

    # fallback 1: trafilatura with recall mode (more permissive, less precise)
    if not text or len(text.strip()) < 100:
        text = trafilatura.extract(
            html,
            url=url,
            include_comments=False,
            include_tables=True,
            favor_recall=True,
            no_fallback=False,
        )

    if not text or not text.strip():
        # diagnostic info to help user understand why
        body_len = len(html)
        has_react = "__NEXT_DATA__" in html or "id=\"__next\"" in html or "data-reactroot" in html
        hint = ""
        if body_len < 500:
            hint = " (page body very short — may be a redirect or block page)"
        elif has_react:
            hint = " (page looks like a JS-rendered SPA — content needs a headless browser)"
        elif "captcha" in html.lower() or "cloudflare" in html.lower():
            hint = " (looks like a bot-protection page)"
        raise FetchError(f"no main content extracted from {body_len}-byte page{hint}")

    title: str | None = None
    metadata = trafilatura.extract_metadata(html)
    if metadata and metadata.title:
        title = metadata.title.strip() or None

    return text.strip(), title


def fetch_html_playwright(url: str, timeout: float = 30.0) -> tuple[str, dict]:
    """Headless Chromium fetch for SPA / anti-bot sites. Raises FetchError on failure."""
    _check_safe_url(url)
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise FetchError(
            "playwright not installed — run: pip install playwright && playwright install chromium"
        )
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                user_agent=BROWSER_HEADERS["User-Agent"],
                locale="zh-TW,en-US",
                viewport={"width": 1280, "height": 800},
            )
            page = context.new_page()
            page.goto(url, wait_until="networkidle", timeout=int(timeout * 1000))
            html = page.content()
            final_url = page.url
            browser.close()
        debug = {
            "status_code": 200,
            "final_url": final_url,
            "content_type": "text/html",
            "content_length": len(html),
            "via_playwright": True,
        }
        return html, debug
    except Exception as e:
        raise FetchError(f"playwright error: {type(e).__name__}: {e}") from e


def fetch_and_extract(url: str) -> tuple[str, str | None]:
    """Fetch a URL and extract text. Falls back to Playwright for SPA/blocked pages."""
    # ---- try plain httpx ----
    try:
        html, _debug = fetch_html(url)
        try:
            return extract_article(html, url)
        except FetchError as extract_err:
            s = str(extract_err)
            if "SPA" not in s and "bot-protection" not in s:
                raise
            # fall through to Playwright
            httpx_err = extract_err
    except FetchError as fetch_err:
        s = str(fetch_err)
        # retry with Playwright only for bot-wall or total extraction failure
        if not any(kw in s for kw in ("HTTP 4", "HTTP 5", "cloudflare", "timeout")):
            raise
        httpx_err = fetch_err

    # ---- Playwright fallback ----
    log.info("fetch: falling back to playwright url=%s reason=%s", url, httpx_err)
    try:
        html, _debug = fetch_html_playwright(url)
        return extract_article(html, url)
    except FetchError as pw_err:
        # surface both errors so the user knows what happened
        raise FetchError(
            f"httpx failed ({httpx_err}); playwright also failed ({pw_err})"
        ) from pw_err


def probe(url: str) -> dict:
    """Diagnostic helper. Tries httpx then Playwright and records each stage."""
    result: dict = {"url": url, "stages": []}
    html: str | None = None

    # stage 1: httpx fetch
    try:
        html, debug = fetch_html(url)
        result["stages"].append({"name": "fetch", "ok": True, **debug})
    except FetchError as e:
        result["stages"].append({"name": "fetch", "ok": False, "error": str(e)})

    # stage 2: article extraction (if we got html)
    if html is not None:
        try:
            text, title = extract_article(html, url)
            result["stages"].append(
                {
                    "name": "extract",
                    "ok": True,
                    "title": title,
                    "text_length": len(text),
                    "preview": text[:300],
                }
            )
            return result
        except FetchError as e:
            result["stages"].append({"name": "extract", "ok": False, "error": str(e)})

    # stage 3: Playwright fallback
    try:
        html_pw, debug_pw = fetch_html_playwright(url)
        result["stages"].append({"name": "fetch_playwright", "ok": True, **debug_pw})
        try:
            text, title = extract_article(html_pw, url)
            result["stages"].append(
                {
                    "name": "extract_playwright",
                    "ok": True,
                    "title": title,
                    "text_length": len(text),
                    "preview": text[:300],
                }
            )
        except FetchError as e:
            result["stages"].append({"name": "extract_playwright", "ok": False, "error": str(e)})
    except FetchError as e:
        result["stages"].append({"name": "fetch_playwright", "ok": False, "error": str(e)})

    return result
