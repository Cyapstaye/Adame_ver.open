import { app, BrowserWindow, dialog, ipcMain, Menu, session, shell } from '../shared/electron'
import type { MenuItemConstructorOptions } from 'electron'
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync } from 'node:fs'
import { arch, homedir, platform } from 'node:os'
import { join } from 'node:path'
import { AdameRuntime } from './harness/runtime'
import { PtyManager } from './pty'
import { UpdaterManager } from './updater'
import type {
  AttachmentUploadInput,
  ChatSendOptions,
  ExecutionAuthMode,
  HostContext,
  JsonValue,
  SaveLocalProviderSettingsInput,
  UploadedAttachment,
  WorkspaceListResult
} from '../shared/harness-types'

const isDev = Boolean(process.env.ELECTRON_RENDERER_URL)
const MIN_WINDOW_WIDTH = 480
const DEFAULT_RENDERER_ZOOM_FACTOR = 0.7
function broadcast(channel: string, payload: unknown): void {
  for (const window of BrowserWindow.getAllWindows()) {
    window.webContents.send(channel, payload)
  }
}

let runtime: AdameRuntime | null = null
let updater: UpdaterManager | null = null
const ptyManager = new PtyManager((channel, payload) => broadcast(channel, payload))

function requireUpdater(): UpdaterManager {
  if (!updater) {
    throw new Error('Adame updater is not ready')
  }
  return updater
}

function requireRuntime(): AdameRuntime {
  if (!runtime) {
    throw new Error('Adame runtime is not ready')
  }
  return runtime
}

// Without an application menu, macOS never registers the Cut/Copy/Paste/Select-All
// accelerators, so Cmd+V does nothing in text fields. The standard viewMenu restores
// reload, zoom in/out/reset, DevTools (Cmd+Opt+I), and fullscreen shortcuts.
function buildApplicationMenu(): void {
  const isMac = process.platform === 'darwin'
  const template: MenuItemConstructorOptions[] = [
    ...(isMac ? ([{ role: 'appMenu' }] as MenuItemConstructorOptions[]) : []),
    { role: 'editMenu' },
    { role: 'viewMenu' },
    { role: 'windowMenu' }
  ]
  Menu.setApplicationMenu(Menu.buildFromTemplate(template))
}

// Electron warns (in dev) when the renderer has no Content-Security-Policy or one
// with "unsafe-eval". In dev, Vite's HMR genuinely needs "unsafe-eval", so we can't
// satisfy the warning with a strict policy — just suppress it. In production we inject
// a strict CSP (no eval) that still permits what the renderer legitimately uses:
// the OpenAI transcription endpoint, a local Ollama server, and dev-server previews
// shown in the right-bar <webview>.
function applyContentSecurityPolicy(): void {
  if (isDev) {
    process.env.ELECTRON_DISABLE_SECURITY_WARNINGS = 'true'
    return
  }

  const policy = [
    "default-src 'self'",
    "script-src 'self'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self' data:",
    "media-src 'self' blob:",
    "worker-src 'self' blob:",
    "connect-src 'self' https://api.openai.com http://localhost:* http://127.0.0.1:*",
    // The right-bar <webview> renders agent-started dev servers and local HTML files.
    "frame-src 'self' file: http: https:"
  ].join('; ')

  session.defaultSession.webRequest.onHeadersReceived((details, callback) => {
    callback({
      responseHeaders: {
        ...details.responseHeaders,
        'Content-Security-Policy': [policy]
      }
    })
  })
}

function createMainWindow(): void {
  const mainWindow = new BrowserWindow({
    width: 1280,
    height: 820,
    minWidth: MIN_WINDOW_WIDTH,
    minHeight: 680,
    title: 'Adame',
    backgroundColor: '#f6f4ef',
    titleBarStyle: 'hiddenInset',
    trafficLightPosition: { x: 18, y: 18 },
    webPreferences: {
      preload: join(__dirname, '../preload/index.mjs'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
      // Right-bar HTML files render in an embedded <webview> tag.
      webviewTag: true
    }
  })

  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    shell.openExternal(url)
    return { action: 'deny' }
  })

  mainWindow.webContents.once('did-finish-load', () => {
    mainWindow.webContents.setZoomFactor(DEFAULT_RENDERER_ZOOM_FACTOR)
  })

  if (isDev && process.env.ELECTRON_RENDERER_URL) {
    mainWindow.loadURL(process.env.ELECTRON_RENDERER_URL)
  } else {
    mainWindow.loadFile(join(__dirname, '../renderer/index.html'))
  }
}

function registerIpcHandlers(): void {
  ipcMain.handle('app:get-host-context', (): HostContext => {
    return {
      appVersion: app.getVersion(),
      platform: platform(),
      arch: arch(),
      homeDir: homedir()
    }
  })

  ipcMain.handle('updater:check', () => requireUpdater().check())
  ipcMain.handle('updater:download', () => requireUpdater().download())
  ipcMain.handle('updater:install', () => requireUpdater().install())
  ipcMain.handle('updater:get-status', () => requireUpdater().getStatus())

  ipcMain.handle('backend:get-status', () => requireRuntime().getStatus())

  ipcMain.handle('backend:ping', () => requireRuntime().ping())
  ipcMain.handle('credentials:openai-status', () => requireRuntime().getOpenAiApiKeyStatus())
  ipcMain.handle('credentials:save-openai-key', (_event, apiKey: string) => requireRuntime().saveOpenAiApiKey(apiKey))
  ipcMain.handle('credentials:openai-key', () => requireRuntime().getOpenAiApiKey())
  ipcMain.handle('credentials:openai-oauth-status', () => requireRuntime().getOpenAiOAuthStatus())
  ipcMain.handle('credentials:openai-oauth-start', () => requireRuntime().startOpenAiOAuth())
  ipcMain.handle('credentials:openai-oauth-logout', () => requireRuntime().logoutOpenAiOAuth())
  ipcMain.handle('credentials:anthropic-status', () => requireRuntime().getAnthropicApiKeyStatus())
  ipcMain.handle('credentials:anthropic-key', () => requireRuntime().getAnthropicApiKey())
  ipcMain.handle('credentials:save-anthropic-key', (_event, apiKey: string) =>
    requireRuntime().saveAnthropicApiKey(apiKey)
  )
  ipcMain.handle('credentials:deepseek-status', () => requireRuntime().getDeepSeekApiKeyStatus())
  ipcMain.handle('credentials:deepseek-key', () => requireRuntime().getDeepSeekApiKey())
  ipcMain.handle('credentials:save-deepseek-key', (_event, apiKey: string) =>
    requireRuntime().saveDeepSeekApiKey(apiKey)
  )
  ipcMain.handle('local-provider:get-settings', () => requireRuntime().getLocalProviderSettings())
  ipcMain.handle('local-provider:save-settings', (_event, settings: SaveLocalProviderSettingsInput) =>
    requireRuntime().saveLocalProviderSettings(settings)
  )
  ipcMain.handle('sessions:list', () => requireRuntime().listSessions())
  ipcMain.handle('sessions:create', (_event, workspacePath: string | null = null) => requireRuntime().createSession(workspacePath))
  ipcMain.handle('sessions:branch', (_event, sessionId: string, title: string | null = null, fromMessageId: number | null = null) =>
    requireRuntime().branchSession(sessionId, title, fromMessageId)
  )
  ipcMain.handle('sessions:load', (_event, sessionId: string) => requireRuntime().loadSession(sessionId))
  ipcMain.handle('sessions:archive', (_event, sessionId: string) => requireRuntime().archiveSession(sessionId))
  ipcMain.handle('sessions:rename', (_event, sessionId: string, title: string) =>
    requireRuntime().renameSession(sessionId, title)
  )
  ipcMain.handle('sessions:set-pinned', (_event, sessionId: string, pinned: boolean) =>
    requireRuntime().setSessionPinned(sessionId, pinned)
  )
  ipcMain.handle('sessions:delete', (_event, sessionId: string) => requireRuntime().deleteSession(sessionId))
  ipcMain.handle('workspace:get', () => requireRuntime().getWorkspace())
  ipcMain.handle('workspace:list', () => requireRuntime().listWorkspaces())
  ipcMain.handle('workspace:add', async (event) => {
    return addWorkspaceFromDialog(BrowserWindow.fromWebContents(event.sender))
  })
  ipcMain.handle('workspace:select', (_event, workspacePath: string) => {
    if (!existsSync(workspacePath)) {
      throw new Error('Selected workspace does not exist')
    }
    return requireRuntime().selectWorkspacePath(workspacePath)
  })
  ipcMain.handle('workspace:clear', () => requireRuntime().clearWorkspace())
  ipcMain.handle('workspace:remove', (_event, workspacePath: string) => requireRuntime().removeWorkspacePath(workspacePath))
  ipcMain.handle('terminal:open', async (event, sessionWorkspacePath: string | null = null) => {
    const appRuntime = requireRuntime()
    const ownerWindow = BrowserWindow.fromWebContents(event.sender)
    // Session-bound terminal: a workspace path was supplied, so open it directly with
    // no picker or confirmation.
    if (sessionWorkspacePath) {
      // The session's workspace (its output folder) may not have been created yet —
      // ensure it exists, then open it directly.
      if (!existsSync(sessionWorkspacePath)) {
        mkdirSync(sessionWorkspacePath, { recursive: true })
      }
      await openTerminal(sessionWorkspacePath)
      const name = sessionWorkspacePath.split(/[\\/]/).filter(Boolean).pop() ?? sessionWorkspacePath
      return { opened: true, workspace: { path: sessionWorkspacePath, name } }
    }
    let workspace = await appRuntime.getWorkspace()
    if (!workspace.path) {
      workspace = (await addWorkspaceFromDialog(ownerWindow)).current
    }
    if (!workspace.path) {
      return { opened: false, workspace }
    }
    const authMode = await appRuntime.getExecutionAuthMode()
    if (authMode.mode === 'passive') {
      const confirmation = ownerWindow
        ? await dialog.showMessageBox(ownerWindow, {
            type: 'question',
            buttons: ['Open Terminal', 'Cancel'],
            defaultId: 0,
            cancelId: 1,
            message: 'Open Terminal for this workspace?',
            detail: workspace.path
          })
        : await dialog.showMessageBox({
            type: 'question',
            buttons: ['Open Terminal', 'Cancel'],
            defaultId: 0,
            cancelId: 1,
            message: 'Open Terminal for this workspace?',
            detail: workspace.path
          })
      if (confirmation.response !== 0) {
        return { opened: false, workspace }
      }
    }
    await openTerminal(workspace.path)
    return { opened: true, workspace }
  })
  ipcMain.handle('execution-auth:get', () => requireRuntime().getExecutionAuthMode())
  ipcMain.handle('execution-auth:set', (_event, mode: ExecutionAuthMode) => requireRuntime().setExecutionAuthMode(mode))
  ipcMain.handle('tools:list', () => requireRuntime().listTools())
  ipcMain.handle('tools:status', (_event, sessionId: string | null = null) => requireRuntime().getToolStatus(sessionId))
  ipcMain.handle('tools:configure', (_event, key: string, value: JsonValue) => requireRuntime().configureTool(key, value))
  ipcMain.handle('skills:list-config', () => requireRuntime().listSkillConfig())
  ipcMain.handle('skills:create-config', (_event, input: unknown) => requireRuntime().createSkillConfig(input))
  ipcMain.handle('skills:import-config', async () => importSkillFromDialog(BrowserWindow.getFocusedWindow()))
  ipcMain.handle('skills:import-path', (_event, path: string) => requireRuntime().importSkillConfig({ path }))
  ipcMain.handle('skills:update-config', (_event, id: string, input: unknown) => requireRuntime().updateSkillConfig(id, input))
  ipcMain.handle('skills:delete-config', (_event, id: string) => requireRuntime().deleteSkillConfig(id))
  ipcMain.handle('skills:restore-default', (_event, id: string) => requireRuntime().restoreSkillDefault(id))
  ipcMain.handle('process:list', (_event, sessionId: string | null = null) => requireRuntime().listProcesses(sessionId))
  ipcMain.handle('process:stop', (_event, processId: string, sessionId: string | null = null) =>
    requireRuntime().stopProcess(processId, sessionId)
  )
  ipcMain.handle('artifacts:open', (_event, path: string) => requireRuntime().openArtifact(path))
  ipcMain.handle('artifacts:read', (_event, path: string) => requireRuntime().readArtifact(path))
  ipcMain.handle('artifacts:reveal', (_event, path: string) => requireRuntime().revealArtifact(path))
  ipcMain.handle('files:diff', (_event, sessionId: string, turnId: string, path: string) =>
    requireRuntime().fileDiff(sessionId, turnId, path)
  )
  ipcMain.handle('context:status', (_event, sessionId: string) => requireRuntime().getContextStatus(sessionId))
  ipcMain.handle('run-graph:detail', (_event, sessionId: string, turnId: string) =>
    requireRuntime().getRunGraphDetail(sessionId, turnId)
  )
  ipcMain.handle('clarify:respond', (_event, requestId: string, answer: string | null, cancelled: boolean) =>
    requireRuntime().resolveClarification(requestId, answer, cancelled)
  )
  ipcMain.handle('memory:list', (_event, query: string | null = null) => requireRuntime().listMemory(query))
  ipcMain.handle('memory:delete', (_event, id: string) => requireRuntime().deleteMemory(id))
  ipcMain.handle('attachments:upload', (_event, input: AttachmentUploadInput) => requireRuntime().uploadAttachment(input))
  ipcMain.handle(
    'chat:send',
    (
      _event,
      sessionId: string,
      message: string,
      attachments: UploadedAttachment[] = [],
      options: ChatSendOptions = {}
    ) => {
      return requireRuntime().sendChatPrompt(sessionId, message, attachments, options)
    }
  )
  ipcMain.handle('chat:interrupt', (_event, sessionId: string) => requireRuntime().interruptChat(sessionId))

  // Embedded terminal (in-app pty tabs).
  ipcMain.handle('pty:create', (_event, cwd: string, cols = 80, rows = 24) => {
    const target = cwd && existsSync(cwd) ? cwd : (cwd ? (mkdirSync(cwd, { recursive: true }), cwd) : homedir())
    return ptyManager.create(target, cols, rows)
  })
  ipcMain.handle('pty:write', (_event, id: string, data: string) => {
    ptyManager.write(id, data)
  })
  ipcMain.handle('pty:resize', (_event, id: string, cols: number, rows: number) => {
    ptyManager.resize(id, cols, rows)
  })
  ipcMain.handle('pty:kill', (_event, id: string) => {
    ptyManager.kill(id)
  })
}

async function importSkillFromDialog(ownerWindow: InstanceType<typeof BrowserWindow> | null) {
  const result = ownerWindow
    ? await dialog.showOpenDialog(ownerWindow, {
        title: 'Choose skill folder',
        properties: ['openDirectory']
      })
    : await dialog.showOpenDialog({
        title: 'Choose skill folder',
        properties: ['openDirectory']
      })

  if (result.canceled || result.filePaths.length === 0) {
    return null
  }
  return requireRuntime().importSkillConfig({ path: result.filePaths[0] })
}

async function addWorkspaceFromDialog(ownerWindow: InstanceType<typeof BrowserWindow> | null): Promise<WorkspaceListResult> {
  const result = ownerWindow
    ? await dialog.showOpenDialog(ownerWindow, {
        title: 'Choose Adame workspace',
        properties: ['openDirectory', 'createDirectory']
      })
    : await dialog.showOpenDialog({
        title: 'Choose Adame workspace',
        properties: ['openDirectory', 'createDirectory']
      })

  if (result.canceled || result.filePaths.length === 0) {
    return requireRuntime().listWorkspaces()
  }
  return requireRuntime().addWorkspacePath(result.filePaths[0])
}

function openTerminal(workspacePath: string): Promise<void> {
  if (!existsSync(workspacePath)) {
    throw new Error('Selected workspace does not exist')
  }
  if (process.platform !== 'darwin') {
    throw new Error('Terminal opening is currently implemented for macOS')
  }

  return new Promise((resolve, reject) => {
    const child = spawn('open', ['-a', 'Terminal', workspacePath], {
      detached: true,
      stdio: 'ignore'
    })

    child.once('error', reject)
    child.once('spawn', () => {
      child.unref()
      resolve()
    })
  })
}

app.whenReady().then(() => {
  runtime = new AdameRuntime(app)
  runtime.onChatEvent((event) => {
    for (const window of BrowserWindow.getAllWindows()) {
      window.webContents.send('chat:event', event)
    }
  })
  updater = new UpdaterManager(app, broadcast)
  // Voice input needs the mic; grant media permission to our own renderer.
  session.defaultSession.setPermissionRequestHandler((_wc, permission, callback) => {
    callback(permission === 'media')
  })

  applyContentSecurityPolicy()

  buildApplicationMenu()
  registerIpcHandlers()
  createMainWindow()

  // Check for updates once on launch (no-op in dev). The renderer also re-checks
  // on mount; both funnel through the same status broadcast.
  void updater.check()

  app.on('activate', () => {
    const windows = BrowserWindow.getAllWindows()
    if (windows.length === 0) {
      createMainWindow()
    } else {
      const mainWindow = windows[0]
      if (mainWindow.isMinimized()) {
        mainWindow.restore()
      }
      mainWindow.show()
      mainWindow.focus()
    }
  })
})

// Right-bar <webview> previews get their own zoom + devtools shortcuts: when the
// webview is focused, cmd/ctrl +/-/0 zoom that page and cmd/ctrl+alt+i toggles its
// devtools — scoped to the embedded page, not the whole app.
app.on('web-contents-created', (_event, contents) => {
  if (contents.getType() !== 'webview') {
    return
  }
  contents.on('before-input-event', (event, input) => {
    if (input.type !== 'keyDown' || !(input.meta || input.control)) {
      return
    }
    const key = input.key.toLowerCase()
    if (input.alt) {
      if (key === 'i') {
        if (contents.isDevToolsOpened()) contents.closeDevTools()
        else contents.openDevTools({ mode: 'detach' })
        event.preventDefault()
      }
      return
    }
    if (key === '=' || key === '+') {
      contents.setZoomLevel(contents.getZoomLevel() + 0.5)
      event.preventDefault()
    } else if (key === '-') {
      contents.setZoomLevel(contents.getZoomLevel() - 0.5)
      event.preventDefault()
    } else if (key === '0') {
      contents.setZoomLevel(0)
      event.preventDefault()
    }
  })
})

app.on('will-quit', () => {
  ptyManager.killAll()
  runtime?.terminate()
})

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit()
  }
})
