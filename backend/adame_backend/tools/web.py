from __future__ import annotations

import html
import ipaddress
import json
import re
import socket
import ssl
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Protocol

from .filesystem import clamp_int, require_string
from .registry import ToolContext, ToolRegistry


MAX_SEARCH_RESULTS = 20
MAX_EXTRACT_URLS = 5
MAX_WEB_TEXT_CHARS = 80_000
MAX_FETCH_BYTES = 3_000_000
DEFAULT_USER_AGENT = "Adame/0.1 local agent"

SECRET_IN_URL_RE = re.compile(
    r"("
    r"sk-[A-Za-z0-9_-]{20,}|"
    r"gh[pousr]_[A-Za-z0-9_]{20,}|"
    r"xox[baprs]-[A-Za-z0-9-]{20,}|"
    r"[A-Za-z0-9_-]{24,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{20,}"
    r")"
)

TEXT_CONTENT_TYPES = {
    "application/json",
    "application/ld+json",
    "application/xhtml+xml",
    "application/xml",
    "text/html",
    "text/markdown",
    "text/plain",
    "text/xml",
}


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str = ""
    source: str | None = None
    timestamp: str | None = None
    position: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "source": self.source or host_label(self.url),
            "timestamp": self.timestamp,
            "position": self.position,
        }


class WebSearchProvider(Protocol):
    name: str
    display_name: str

    def search(self, query: str, limit: int) -> list[SearchResult]:
        ...


class DuckDuckGoHtmlProvider:
    name = "duckduckgo_html"
    display_name = "DuckDuckGo HTML"

    def search(self, query: str, limit: int) -> list[SearchResult]:
        url = "https://duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
        html_text, _final_url = fetch_text(url, timeout=20)
        return parse_duckduckgo_results(html_text)[:limit]


SEARCH_PROVIDERS: dict[str, WebSearchProvider] = {
    DuckDuckGoHtmlProvider.name: DuckDuckGoHtmlProvider(),
}


def register_web_tools(registry: ToolRegistry) -> None:
    registry.register(
        name="web_search",
        description=(
            "Search the public web and return normalized result metadata. "
            "Use web_extract on selected result URLs when full page content is needed."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query."},
                "limit": {"type": "integer", "description": "Maximum results.", "default": 5, "maximum": MAX_SEARCH_RESULTS},
                "provider": {
                    "type": "string",
                    "description": "Search provider. Defaults to duckduckgo_html.",
                    "default": DuckDuckGoHtmlProvider.name,
                },
            },
            "required": ["query"],
        },
        handler=web_search,
        category="web",
        timeout_seconds=25,
    )
    registry.register(
        name="web_extract",
        description=(
            "Fetch one or more public HTTP(S) URLs and extract readable text with title, final URL, "
            "content type, truncation, and source metadata. Private/internal network URLs are blocked."
        ),
        parameters={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Single HTTP or HTTPS URL to fetch."},
                "urls": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of URLs to fetch. At most 5 per call.",
                },
                "limit": {"type": "integer", "description": "Maximum extracted characters per page.", "default": 20000, "maximum": MAX_WEB_TEXT_CHARS},
            },
        },
        handler=web_extract,
        category="web",
        timeout_seconds=45,
    )


def web_search(args: dict[str, Any], _context: ToolContext) -> dict[str, Any]:
    query = require_string(args, "query").strip()
    if not query:
        return {"success": False, "error": "query cannot be empty", "results": []}
    limit = clamp_int(args.get("limit", 5), 1, MAX_SEARCH_RESULTS)
    provider_name = str(args.get("provider") or DuckDuckGoHtmlProvider.name)
    provider = SEARCH_PROVIDERS.get(provider_name)
    if provider is None:
        return {
            "success": False,
            "error": f"Unknown web search provider: {provider_name}",
            "providers": sorted(SEARCH_PROVIDERS),
            "results": [],
        }

    try:
        results = provider.search(query, limit)
    except Exception as error:
        return {
            "success": False,
            "error": f"Search request failed via {provider.display_name}: {error}",
            "query": query,
            "provider": provider.name,
            "results": [],
        }

    normalized = [result.as_dict() for result in dedupe_results(results)[:limit]]
    return {
        "success": True,
        "query": query,
        "provider": provider.name,
        "resultCount": len(normalized),
        "results": normalized,
        "data": {"web": adame_compatible_search_results(normalized)},
    }


def web_extract(args: dict[str, Any], _context: ToolContext) -> dict[str, Any]:
    urls_or_error = extract_url_arguments(args)
    if isinstance(urls_or_error, dict):
        return urls_or_error
    urls = urls_or_error
    limit = clamp_int(args.get("limit", 20_000), 1_000, MAX_WEB_TEXT_CHARS)

    results = [extract_single_url(url, limit) for url in urls]
    success = any(not item.get("error") for item in results)
    response: dict[str, Any] = {
        "success": success,
        "results": results,
        "pagesExtracted": sum(1 for item in results if not item.get("error")),
    }

    if len(results) == 1:
        response.update(results[0])
    return response


def extract_url_arguments(args: dict[str, Any]) -> list[str] | dict[str, Any]:
    urls: list[str] = []
    if "urls" in args and args["urls"] is not None:
        raw_urls = args["urls"]
        if not isinstance(raw_urls, list):
            return {"success": False, "error": "urls must be an array of strings", "results": []}
        for item in raw_urls:
            if not isinstance(item, str):
                return {"success": False, "error": "urls must contain only strings", "results": []}
            urls.append(item.strip())
    elif "url" in args and args["url"] is not None:
        urls.append(require_string(args, "url").strip())
    else:
        return {"success": False, "error": "web_extract requires url or urls", "results": []}

    urls = [url for url in urls if url]
    if not urls:
        return {"success": False, "error": "web_extract URL list is empty", "results": []}
    if len(urls) > MAX_EXTRACT_URLS:
        return {"success": False, "error": f"web_extract accepts at most {MAX_EXTRACT_URLS} URLs per call", "results": []}
    return urls


def extract_single_url(url: str, limit: int) -> dict[str, Any]:
    safety_error = url_safety_error(url)
    if safety_error:
        return {"url": url, "title": "", "content": "", "error": safety_error}
    try:
        body, final_url, metadata = fetch_text_with_metadata(url, timeout=30)
    except Exception as error:
        return {"url": url, "title": "", "content": "", "error": f"Fetch failed: {error}"}

    redirected_safety_error = url_safety_error(final_url)
    if redirected_safety_error:
        return {"url": url, "finalUrl": final_url, "title": "", "content": "", "error": redirected_safety_error}

    content_type = metadata.get("contentType") or ""
    if content_type and content_type.split(";")[0].lower() not in TEXT_CONTENT_TYPES:
        return {
            "url": url,
            "finalUrl": final_url,
            "title": "",
            "content": "",
            "contentType": content_type,
            "error": f"Unsupported content type: {content_type}",
        }

    title, content = extract_readable_text(body, content_type)
    content = normalize_text(content)
    truncated = len(content) > limit
    return {
        "url": url,
        "finalUrl": final_url,
        "title": title or None,
        "content": content[:limit],
        "rawContent": content[:limit],
        "contentType": content_type or None,
        "source": host_label(final_url),
        "truncated": truncated,
        "contentChars": min(len(content), limit),
        "originalChars": len(content),
        "metadata": metadata,
    }


def fetch_text(url: str, timeout: int) -> tuple[str, str]:
    body, final_url, _metadata = fetch_text_with_metadata(url, timeout)
    return body, final_url


def fetch_text_with_metadata(url: str, timeout: int) -> tuple[str, str, dict[str, Any]]:
    safety_error = url_safety_error(url)
    if safety_error:
        raise ValueError(safety_error)

    opener = urllib.request.build_opener(SafeRedirectHandler(), urllib.request.HTTPSHandler(context=ssl_context()))
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": DEFAULT_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,text/plain,application/json,application/xml;q=0.9,*/*;q=0.4",
        },
    )
    with opener.open(request, timeout=timeout) as response:
        final_url = response.geturl()
        redirected_safety_error = url_safety_error(final_url)
        if redirected_safety_error:
            raise ValueError(redirected_safety_error)
        content_type = response.headers.get("content-type", "")
        raw = response.read(MAX_FETCH_BYTES + 1)
        truncated_bytes = len(raw) > MAX_FETCH_BYTES
        raw = raw[:MAX_FETCH_BYTES]
        charset = response.headers.get_content_charset() or "utf-8"
        status = getattr(response, "status", None) or response.getcode()
    metadata = {
        "status": status,
        "contentType": content_type,
        "bytesRead": len(raw),
        "truncatedBytes": truncated_bytes,
    }
    return raw.decode(charset, errors="replace"), final_url, metadata


def is_http_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        safety_error = url_safety_error(newurl)
        if safety_error:
            raise urllib.error.HTTPError(newurl, code, safety_error, headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def url_safety_error(url: str) -> str | None:
    decoded_url = urllib.parse.unquote(url)
    if SECRET_IN_URL_RE.search(url) or SECRET_IN_URL_RE.search(decoded_url):
        return "Blocked: URL contains what appears to be an API key or token. Secrets must not be sent in URLs."
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return "Only http and https URLs can be fetched."
    if not parsed.netloc or not parsed.hostname:
        return "URL must include a hostname."
    if parsed.username or parsed.password:
        return "Blocked: URLs with embedded credentials are not allowed."
    host = parsed.hostname.strip("[]").lower()
    if host in {"localhost", "ip6-localhost"} or host.endswith(".localhost") or host.endswith(".local"):
        return "Blocked: URL targets a private or internal network address."

    literal_error = literal_ip_safety_error(host)
    if literal_error:
        return literal_error

    resolved_error = resolved_host_safety_error(host)
    if resolved_error:
        return resolved_error
    return None


def literal_ip_safety_error(host: str) -> str | None:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return None
    if is_blocked_ip(address):
        return "Blocked: URL targets a private or internal network address."
    return None


def resolved_host_safety_error(host: str) -> str | None:
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return None
    for info in infos:
        address_text = info[4][0]
        try:
            address = ipaddress.ip_address(address_text)
        except ValueError:
            continue
        if is_blocked_ip(address):
            return "Blocked: URL resolves to a private or internal network address."
    return None


def is_blocked_ip(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return any(
        (
            address.is_private,
            address.is_loopback,
            address.is_link_local,
            address.is_multicast,
            address.is_reserved,
            address.is_unspecified,
        )
    )


def parse_duckduckgo_results(html_text: str) -> list[SearchResult]:
    parser = DuckDuckGoParser()
    parser.feed(html_text)
    if parser.results:
        return [SearchResult(position=index + 1, **result) for index, result in enumerate(parser.results)]

    results: list[SearchResult] = []
    data_results = re.findall(r"DDG\.pageLayout\.load\('d',\s*(\[.*?\])\s*\);", html_text, re.S)
    for payload in data_results:
        try:
            items = json.loads(payload)
        except json.JSONDecodeError:
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            title = strip_tags(str(item.get("t") or item.get("title") or ""))
            url = normalize_result_url(str(item.get("u") or item.get("url") or ""))
            snippet = strip_tags(str(item.get("a") or item.get("snippet") or ""))
            if title and is_result_url(url):
                results.append(SearchResult(title=title, url=url, snippet=snippet, position=len(results) + 1))
    return results


class DuckDuckGoParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self.current: dict[str, str] | None = None
        self.capture: str | None = None
        self.buffer: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {name: value or "" for name, value in attrs}
        classes = set(attr_map.get("class", "").split())
        if tag == "a" and "result__a" in classes:
            self.flush_current()
            self.current = {"title": "", "url": normalize_result_url(attr_map.get("href", "")), "snippet": ""}
            self.capture = "title"
            self.buffer = []
            return
        if self.current is not None and ("result__snippet" in classes or "result__body" in classes):
            self.capture = "snippet"
            self.buffer = []

    def handle_endtag(self, tag: str) -> None:
        if self.capture == "title" and tag == "a":
            if self.current is not None:
                self.current["title"] = normalize_text("".join(self.buffer))
            self.capture = None
            self.buffer = []
        elif self.capture == "snippet" and tag in {"a", "div"}:
            if self.current is not None and not self.current.get("snippet"):
                self.current["snippet"] = normalize_text("".join(self.buffer))
            self.capture = None
            self.buffer = []

    def handle_data(self, data: str) -> None:
        if self.capture:
            self.buffer.append(data)

    def close(self) -> None:
        super().close()
        self.flush_current()

    def feed(self, data: str) -> None:
        super().feed(data)
        self.flush_current()

    def flush_current(self) -> None:
        if self.current is None:
            return
        title = self.current.get("title", "").strip()
        url = self.current.get("url", "").strip()
        if title and is_result_url(url):
            self.results.append(self.current)
        self.current = None


def normalize_result_url(url: str) -> str:
    url = html.unescape(url).strip()
    parsed = urllib.parse.urlparse(url)
    query = urllib.parse.parse_qs(parsed.query)
    if "uddg" in query:
        url = query["uddg"][0]
    return urllib.parse.unquote(url)


def is_result_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def dedupe_results(results: list[SearchResult]) -> list[SearchResult]:
    deduped: list[SearchResult] = []
    seen: set[str] = set()
    for result in results:
        url = normalize_result_url(result.url)
        if url in seen or not is_result_url(url):
            continue
        seen.add(url)
        deduped.append(
            SearchResult(
                title=result.title,
                url=url,
                snippet=result.snippet,
                source=result.source or host_label(url),
                timestamp=result.timestamp,
                position=len(deduped) + 1,
            )
        )
    return deduped


def adame_compatible_search_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "description": item.get("snippet", ""),
            "position": index + 1,
        }
        for index, item in enumerate(results)
    ]


def extract_readable_text(body: str, content_type: str) -> tuple[str, str]:
    media_type = content_type.split(";")[0].strip().lower()
    if media_type in {"text/plain", "text/markdown", "application/json", "application/ld+json", "application/xml", "text/xml"}:
        return "", body
    parser = ReadableTextParser()
    parser.feed(body)
    return parser.title.strip(), parser.text()


def strip_tags(value: str) -> str:
    return normalize_text(re.sub(r"<[^>]+>", " ", html.unescape(value)))


def normalize_text(value: str) -> str:
    value = html.unescape(value)
    value = re.sub(r"[ \t\r\f\v]+", " ", value)
    value = re.sub(r" *\n *", "\n", value)
    return re.sub(r"\n{3,}", "\n\n", value).strip()


def host_label(url: str) -> str:
    host = urllib.parse.urlparse(url).hostname or ""
    return host.lower()


class ReadableTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self.title = ""
        self.skip_depth = 0
        self.in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript", "svg", "canvas"}:
            self.skip_depth += 1
            return
        if tag == "title":
            self.in_title = True
        if tag in {"article", "blockquote", "br", "dd", "div", "dt", "figcaption", "h1", "h2", "h3", "h4", "li", "p", "pre", "section", "td", "th", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg", "canvas"} and self.skip_depth:
            self.skip_depth -= 1
            return
        if tag == "title":
            self.in_title = False
            self.title = "".join(self.title_parts)
        if tag in {"article", "blockquote", "dd", "div", "dt", "figcaption", "h1", "h2", "h3", "h4", "li", "p", "pre", "section", "td", "th", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        if self.in_title:
            self.title_parts.append(data)
            return
        if data.strip():
            self.parts.append(data)

    def text(self) -> str:
        return "".join(self.parts)
