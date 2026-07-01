import { BrowserWindow } from '../../shared/electron'
import type { JsonValue } from '../../shared/harness-types'

interface PageSnapshot {
  url: string | null
  title: string | null
  text: string
  links: { url: string; text: string }[]
  images: { url: string; alt: string }[]
  console?: string[]
}

interface SessionState {
  window: InstanceType<typeof BrowserWindow>
  console: string[]
  links: { url: string; text: string }[]
}

const TEXT_LIMIT = 20000

const EXTRACT_JS = `(() => {
  const links = Array.from(document.querySelectorAll('a[href]')).slice(0, 200).map((a) => ({
    url: a.href,
    text: (a.innerText || a.textContent || '').trim().slice(0, 200)
  }));
  const images = Array.from(document.querySelectorAll('img[src]')).slice(0, 200).map((i) => ({
    url: i.src,
    alt: i.getAttribute('alt') || ''
  }));
  const text = document.body ? document.body.innerText : '';
  return { url: location.href, title: document.title, text, links, images };
})()`

/**
 * A real browser engine backed by Electron's own Chromium. The agent's Python
 * browser_* tools delegate here over the main-process bridge, so pages are
 * JS-rendered (unlike the static-HTML fallback). Each browser session maps to a
 * hidden BrowserWindow; this is the local "provider" — cloud/CDP providers can
 * slot in behind the same request interface later.
 */
export class BrowserController {
  private sessions = new Map<string, SessionState>()

  private ensureSession(sessionId: string): SessionState {
    let state = this.sessions.get(sessionId)
    if (state && !state.window.isDestroyed()) {
      return state
    }
    const window = new BrowserWindow({
      show: false,
      width: 1280,
      height: 900,
      webPreferences: { offscreen: false, sandbox: true, contextIsolation: true }
    })
    state = { window, console: [], links: [] }
    window.webContents.on('console-message', (_event, _level, message) => {
      state!.console.push(message)
      if (state!.console.length > 200) state!.console.shift()
    })
    window.on('closed', () => this.sessions.delete(sessionId))
    this.sessions.set(sessionId, state)
    return state
  }

  private async extract(state: SessionState): Promise<PageSnapshot> {
    const raw = (await state.window.webContents.executeJavaScript(EXTRACT_JS, true)) as {
      url: string
      title: string
      text: string
      links: { url: string; text: string }[]
      images: { url: string; alt: string }[]
    }
    state.links = raw.links || []
    return {
      url: raw.url || null,
      title: raw.title || null,
      text: (raw.text || '').slice(0, TEXT_LIMIT),
      links: state.links.slice(0, 100),
      images: (raw.images || []).slice(0, 100),
      console: state.console.slice(-50)
    }
  }

  async handle(method: string, params: JsonValue): Promise<JsonValue> {
    const request = (params && typeof params === 'object' && !Array.isArray(params) ? params : {}) as Record<
      string,
      JsonValue
    >
    const sessionId = typeof request.session === 'string' && request.session ? request.session : 'default'
    const action = method.replace(/^browser\//, '')

    if (action === 'navigate') {
      const url = String(request.url ?? '')
      if (!/^https?:\/\//i.test(url)) {
        return { error: 'browser navigate requires an http(s) URL', url }
      }
      const state = this.ensureSession(sessionId)
      await state.window.loadURL(url)
      return this.extract(state) as unknown as JsonValue
    }

    const existing = this.sessions.get(sessionId)
    if (!existing || existing.window.isDestroyed()) {
      return { error: 'No page is loaded in this browser session.' }
    }

    if (action === 'snapshot' || action === 'vision' || action === 'get_images') {
      return (await this.extract(existing)) as unknown as JsonValue
    }
    if (action === 'console') {
      return { url: existing.window.webContents.getURL(), messages: existing.console.slice(-100) }
    }
    if (action === 'back') {
      if (existing.window.webContents.canGoBack()) {
        existing.window.webContents.goBack()
        await new Promise((resolve) => existing.window.webContents.once('did-finish-load', () => resolve(null)))
      }
      return (await this.extract(existing)) as unknown as JsonValue
    }
    if (action === 'click') {
      const target = String(request.target ?? '')
      const index = Number.parseInt(target, 10)
      let link = Number.isFinite(index) && index >= 1 ? existing.links[index - 1] : undefined
      if (!link) {
        const needle = target.trim().toLowerCase()
        link = existing.links.find((l) => l.text.toLowerCase().includes(needle) || l.url.toLowerCase() === needle)
      }
      if (!link) {
        return { error: `No link matched target: ${target}`, links: existing.links.slice(0, 20) }
      }
      await existing.window.loadURL(link.url)
      return (await this.extract(existing)) as unknown as JsonValue
    }
    return { error: `Unsupported browser action: ${action}` }
  }

  disposeAll(): void {
    for (const state of this.sessions.values()) {
      if (!state.window.isDestroyed()) state.window.destroy()
    }
    this.sessions.clear()
  }
}
