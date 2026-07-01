from __future__ import annotations

import re
import time
import urllib.parse
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

from .filesystem import clamp_int, optional_string, require_string
from .registry import ToolContext, ToolRegistry
from .web import fetch_text, is_http_url, normalize_text, strip_tags


@dataclass
class BrowserPage:
    url: str | None = None
    title: str | None = None
    html: str = ""
    text: str = ""
    links: list[dict[str, str]] = field(default_factory=list)
    images: list[dict[str, str]] = field(default_factory=list)
    history: list[str] = field(default_factory=list)
    form_values: dict[str, str] = field(default_factory=dict)
    dialogs: list[str] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)


BROWSER_SESSIONS: dict[str, BrowserPage] = {}
DEFAULT_BROWSER_SESSION = "default"

# Actions handled by the real Electron (Chromium) engine when a main process is
# available. Others (scroll/press/dialog) stay in the static provider.
ENGINE_ACTIONS = {"navigate", "snapshot", "click", "back", "get_images", "vision", "console"}


def _delegate(context: ToolContext, action: str, args: dict[str, Any]) -> dict[str, Any] | None:
    """Delegate to the embedded Electron browser if one is wired. Returns None to
    fall back to the static-HTML provider (e.g. in headless/test contexts)."""
    requester = getattr(context, "main_requester", None)
    if requester is None:
        return None
    payload = {"session": optional_string(args.get("session")) or DEFAULT_BROWSER_SESSION}
    for key in ("url", "target", "text", "direction", "key", "method", "action"):
        if key in args:
            payload[key] = args[key]
    try:
        response = requester(f"browser/{action}", payload)
    except Exception:
        return None
    if not isinstance(response, dict):
        return None
    # A bridge with no browser handler reports it could not service the request;
    # treat that as "fall back to static" rather than surfacing a confusing error.
    reason = str(response.get("reason") or response.get("error") or "")
    if "not implemented" in reason or "unavailable" in reason:
        return None
    return response


def register_browser_tools(registry: ToolRegistry) -> None:
    specs = [
        ("browser_navigate", "Navigate the local browser session to an HTTP(S) URL.", browser_navigate, {"url": {"type": "string"}}),
        ("browser_snapshot", "Return text, links, images, and form state from the current browser page.", browser_snapshot, {}),
        ("browser_click", "Follow a link by 1-based index or visible text in the current browser snapshot.", browser_click, {"target": {"type": "string"}}),
        ("browser_type", "Store text for a named form field in the browser session.", browser_type, {"target": {"type": "string"}, "text": {"type": "string"}}),
        ("browser_scroll", "Record a scroll request for the current browser session.", browser_scroll, {"direction": {"type": "string"}}),
        ("browser_back", "Navigate back in the browser session history.", browser_back, {}),
        ("browser_press", "Record a keyboard press request for the current browser session.", browser_press, {"key": {"type": "string"}}),
        ("browser_get_images", "Return images discovered in the current browser page.", browser_get_images, {}),
        ("browser_vision", "Return browser page metadata for vision-style inspection.", browser_vision, {}),
        ("browser_console", "Return console messages captured by the browser provider.", browser_console, {}),
        ("browser_cdp", "Run a limited Chrome DevTools Protocol-style command against the browser provider.", browser_cdp, {"method": {"type": "string"}}),
        ("browser_dialog", "Read or dismiss pending browser dialogs.", browser_dialog, {"action": {"type": "string"}}),
    ]
    for name, description, handler, properties in specs:
        registry.register(
            name=name,
            description=description,
            parameters={
                "type": "object",
                "properties": {
                    "session": {"type": "string", "description": "Browser session id.", "default": DEFAULT_BROWSER_SESSION},
                    **properties,
                },
            },
            handler=handler,
            mutating=name not in {"browser_snapshot", "browser_get_images", "browser_vision", "browser_console"},
            category="browser",
            approval="never",
            timeout_seconds=30,
        )


def browser_navigate(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    url = require_string(args, "url")
    if not is_http_url(url):
        return {"error": "browser_navigate only supports http and https URLs.", "url": url}
    delegated = _delegate(context, "navigate", args)
    if delegated is not None:
        return {**delegated, "engine": "electron"}
    page = get_page(args)
    if page.url:
        page.history.append(page.url)
    return load_page(page, url)


def browser_snapshot(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    delegated = _delegate(context, "snapshot", args)
    if delegated is not None:
        return {**delegated, "engine": "electron"}
    page = get_page(args)
    return snapshot(page)


def browser_click(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    target = require_string(args, "target")
    delegated = _delegate(context, "click", args)
    if delegated is not None:
        return {**delegated, "engine": "electron"}
    page = get_page(args)
    if not page.url:
        return {"error": "No browser page is loaded."}
    link = resolve_link_target(page, target)
    if link is None:
        return {"error": f"No link matched target: {target}", "links": page.links[:20]}
    page.history.append(page.url)
    return load_page(page, link["url"])


def browser_type(args: dict[str, Any], _context: ToolContext) -> dict[str, Any]:
    page = get_page(args)
    target = require_string(args, "target")
    text = require_string(args, "text")
    page.form_values[target] = text
    return {"target": target, "text": text, "formValues": dict(page.form_values)}


def browser_scroll(args: dict[str, Any], _context: ToolContext) -> dict[str, Any]:
    direction = optional_string(args.get("direction")) or "down"
    return {"direction": direction, "note": "Static browser provider recorded the scroll request."}


def browser_back(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    delegated = _delegate(context, "back", args)
    if delegated is not None:
        return {**delegated, "engine": "electron"}
    page = get_page(args)
    if not page.history:
        return {"error": "No browser history is available."}
    previous = page.history.pop()
    return load_page(page, previous, push_history=False)


def browser_press(args: dict[str, Any], _context: ToolContext) -> dict[str, Any]:
    key = require_string(args, "key")
    return {"key": key, "note": "Static browser provider recorded the key press request."}


def browser_get_images(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    delegated = _delegate(context, "get_images", args)
    if delegated is not None:
        return {"url": delegated.get("url"), "images": delegated.get("images", []), "engine": "electron"}
    page = get_page(args)
    return {"url": page.url, "images": page.images}


def browser_vision(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    delegated = _delegate(context, "vision", args)
    if delegated is not None:
        return {
            "url": delegated.get("url"),
            "title": delegated.get("title"),
            "summary": str(delegated.get("text") or "")[:2_000],
            "engine": "electron",
        }
    page = get_page(args)
    return {
        "url": page.url,
        "title": page.title,
        "summary": page.text[:2_000],
        "note": "Static browser provider has no rendered screenshot yet; browser_vision returns page metadata.",
    }


def browser_console(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    delegated = _delegate(context, "console", args)
    if delegated is not None:
        return {"url": delegated.get("url"), "messages": delegated.get("messages", []), "engine": "electron"}
    page = get_page(args)
    return {"url": page.url, "messages": []}


def browser_cdp(args: dict[str, Any], _context: ToolContext) -> dict[str, Any]:
    method = require_string(args, "method")
    return {"method": method, "error": "CDP is not available in the static browser provider."}


def browser_dialog(args: dict[str, Any], _context: ToolContext) -> dict[str, Any]:
    page = get_page(args)
    action = optional_string(args.get("action")) or "list"
    dialogs = list(page.dialogs)
    if action in {"accept", "dismiss", "clear"}:
        page.dialogs.clear()
    return {"action": action, "dialogs": dialogs}


def get_page(args: dict[str, Any]) -> BrowserPage:
    session = optional_string(args.get("session")) or DEFAULT_BROWSER_SESSION
    page = BROWSER_SESSIONS.get(session)
    if page is None:
        page = BrowserPage()
        BROWSER_SESSIONS[session] = page
    return page


def load_page(page: BrowserPage, url: str, *, push_history: bool = True) -> dict[str, Any]:
    html_text, final_url = fetch_text(url, timeout=30)
    parser = BrowserHTMLParser(final_url)
    parser.feed(html_text)
    page.url = final_url
    page.title = parser.title.strip() or None
    page.html = html_text
    page.text = normalize_text(parser.text())
    page.links = parser.links
    page.images = parser.images
    page.updated_at = time.time()
    return snapshot(page)


def snapshot(page: BrowserPage) -> dict[str, Any]:
    return {
        "url": page.url,
        "title": page.title,
        "text": page.text[:20_000],
        "textTruncated": len(page.text) > 20_000,
        "links": page.links[:100],
        "images": page.images[:100],
        "formValues": dict(page.form_values),
        "updatedAt": page.updated_at,
    }


def resolve_link_target(page: BrowserPage, target: str) -> dict[str, str] | None:
    try:
        index = int(target)
    except ValueError:
        index = -1
    if 1 <= index <= len(page.links):
        return page.links[index - 1]
    normalized = target.strip().lower()
    for link in page.links:
        if normalized in link["text"].lower() or normalized == link["url"].lower():
            return link
    return None


class BrowserHTMLParser(HTMLParser):
    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self.current_link: dict[str, str] | None = None
        self.links: list[dict[str, str]] = []
        self.images: list[dict[str, str]] = []
        self.skip_depth = 0
        self.in_title = False
        self.title = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_dict = {key: value or "" for key, value in attrs}
        if tag in {"script", "style", "noscript", "svg"}:
            self.skip_depth += 1
        if tag == "title":
            self.in_title = True
        if tag == "a" and attrs_dict.get("href"):
            self.current_link = {"url": urllib.parse.urljoin(self.base_url, attrs_dict["href"]), "text": ""}
        if tag == "img" and attrs_dict.get("src"):
            self.images.append(
                {
                    "url": urllib.parse.urljoin(self.base_url, attrs_dict["src"]),
                    "alt": attrs_dict.get("alt", ""),
                }
            )
        if tag in {"p", "div", "br", "li", "section", "article", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg"} and self.skip_depth:
            self.skip_depth -= 1
        if tag == "title":
            self.in_title = False
            self.title = "".join(self.title_parts)
        if tag == "a" and self.current_link is not None:
            self.current_link["text"] = strip_tags(self.current_link["text"]) or self.current_link["url"]
            self.links.append(self.current_link)
            self.current_link = None
        if tag in {"p", "div", "li", "section", "article", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        if self.in_title:
            self.title_parts.append(data)
        if self.current_link is not None:
            self.current_link["text"] += data
        self.parts.append(data)

    def text(self) -> str:
        return "".join(self.parts)
