import { EventEmitter } from 'node:events'
import { mkdirSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { ChildProcessWithoutNullStreams, spawn } from 'node:child_process'
import type { App } from '../../shared/electron'
import type { BackendStatus, JsonValue } from '../../shared/harness-types'

interface JsonRpcRequest {
  jsonrpc: '2.0'
  id: number
  method: string
  params?: JsonValue
}

interface JsonRpcResponse {
  jsonrpc: '2.0'
  id: number
  result?: JsonValue
  error?: {
    code: number
    message: string
    data?: JsonValue
  }
}

interface PendingCall {
  resolve: (value: JsonValue) => void
  reject: (error: Error) => void
  timeout: NodeJS.Timeout
  // Present for idle-mode calls: rearms the inactivity clock on backend activity.
  resetTimeout?: () => void
}

type BackendRequestHandler = (method: string, params: JsonValue) => Promise<JsonValue> | JsonValue

export class BackendBridge extends EventEmitter {
  private child: ChildProcessWithoutNullStreams | null = null
  private nextId = 1
  private stdoutBuffer = ''
  private pending = new Map<number, PendingCall>()
  private readonly dataDir: string
  // What we spawn and where. In dev these point at `python3 backend/server.py`;
  // in a packaged app at the standalone PyInstaller binary. `serverPath` is kept
  // purely for status reporting (the resolved command).
  private readonly command: string
  private readonly commandArgs: string[]
  private readonly cwd: string
  // Where the bundled (read-only, ships-with-the-app) skills live. Only set in a
  // packaged app; null in dev, where skills.py resolves them from the repo tree.
  private readonly bundledSkillsDir: string | null
  private readonly serverPath: string
  private lastError: string | null = null
  private lastExitCode: number | null = null
  private requestHandler: BackendRequestHandler | null = null

  constructor(app: App) {
    super()
    if (app.isPackaged) {
      // Packaged app: run the self-contained PyInstaller executable shipped in
      // Resources/backend-bin (see electron-builder `extraResources`). No system
      // Python is required — the interpreter and deps are baked into the binary.
      const backendDir = join(process.resourcesPath, 'backend-bin')
      this.command = join(backendDir, 'adame-backend')
      this.commandArgs = []
      this.cwd = backendDir
      this.serverPath = this.command
      // Bundled skills ship as extraResources at Resources/skills (see
      // electron-builder config), not baked into the binary.
      this.bundledSkillsDir = join(process.resourcesPath, 'skills')
    } else {
      // Dev: run the backend straight from Python source, exactly as before.
      // ADAME_PYTHON overrides the interpreter (e.g. a project venv).
      this.serverPath = join(app.getAppPath(), 'backend', 'server.py')
      this.command = process.env.ADAME_PYTHON ?? 'python3'
      this.commandArgs = [this.serverPath]
      this.cwd = dirname(this.serverPath)
      this.bundledSkillsDir = null
    }
    this.dataDir = join(app.getPath('userData'), 'Adame')
    mkdirSync(this.dataDir, { recursive: true })
  }

  getStatus(): BackendStatus {
    return {
      phase: this.child ? 'ready' : this.lastError ? 'error' : 'stopped',
      pid: this.child?.pid ?? null,
      dataDir: this.dataDir,
      serverPath: this.serverPath,
      lastError: this.lastError,
      lastExitCode: this.lastExitCode
    }
  }

  setRequestHandler(handler: BackendRequestHandler): void {
    this.requestHandler = handler
  }

  async initialize(): Promise<void> {
    this.start()
    await this.call('initialize', {
      clientInfo: {
        name: 'adame-electron',
        version: '0.1.0'
      }
    })
  }

  start(): void {
    if (this.child) return

    this.lastError = null
    this.lastExitCode = null
    this.child = spawn(this.command, this.commandArgs, {
      cwd: this.cwd,
      env: {
        ...process.env,
        ADAME_DATA_DIR: this.dataDir,
        ...(this.bundledSkillsDir ? { ADAME_BUNDLED_SKILLS_DIR: this.bundledSkillsDir } : {}),
        PYTHONUNBUFFERED: '1'
      },
      stdio: ['pipe', 'pipe', 'pipe']
    })

    this.child.stdout.setEncoding('utf8')
    this.child.stdout.on('data', (chunk: string) => this.handleStdout(chunk))

    this.child.stderr.setEncoding('utf8')
    this.child.stderr.on('data', (chunk: string) => {
      this.lastError = chunk.trim() || this.lastError
      // TEMP: surface reasoning timing diagnostics to the dev terminal.
      if (chunk.includes('[reasoning-timing]')) {
        // eslint-disable-next-line no-console
        console.error(chunk.trim())
      }
      this.emit('stderr', chunk)
    })

    this.child.on('error', (error) => {
      this.lastError = error.message
      this.rejectAll(error)
      this.child = null
    })

    this.child.on('exit', (code) => {
      this.lastExitCode = code
      this.rejectAll(new Error(`Adame backend exited with code ${code ?? 'unknown'}`))
      this.child = null
      this.emit('exit', code)
    })
  }

  async call<T = JsonValue>(
    method: string,
    params?: JsonValue,
    timeoutMs = 10000,
    options?: { idle?: boolean }
  ): Promise<T> {
    this.start()
    if (!this.child) {
      throw new Error('Adame backend is not running')
    }

    const id = this.nextId++
    const request: JsonRpcRequest = {
      jsonrpc: '2.0',
      id,
      method,
      params
    }

    const result = await new Promise<JsonValue>((resolve, reject) => {
      const fire = (): NodeJS.Timeout =>
        setTimeout(() => {
          this.pending.delete(id)
          reject(
            new Error(
              options?.idle
                ? `Backend went silent for ${Math.round(timeoutMs / 1000)}s: ${method}`
                : `Backend call timed out: ${method}`
            )
          )
        }, timeoutMs)

      const entry: PendingCall = { resolve, reject, timeout: fire() }
      if (options?.idle) {
        // Inactivity timeout, not total-duration: any backend notification is a
        // sign of life and rearms the clock. Used for chat/prompt, which can
        // legitimately run as long as the agent keeps making progress.
        entry.resetTimeout = () => {
          clearTimeout(entry.timeout)
          entry.timeout = fire()
        }
      }
      this.pending.set(id, entry)
      this.child?.stdin.write(`${JSON.stringify(request)}\n`)
    })

    return result as T
  }

  async stop(): Promise<void> {
    if (!this.child) return

    try {
      await this.call('shutdown', {}, 1000)
    } catch {
      // The process may already be exiting; kill below handles the fallback.
    }

    if (this.child) {
      this.child.kill()
      this.child = null
    }
  }

  terminate(): void {
    if (!this.child) return

    this.rejectAll(new Error('Adame backend terminated'))
    this.child.kill()
    this.child = null
  }

  private handleStdout(chunk: string): void {
    this.stdoutBuffer += chunk

    while (true) {
      const newlineIndex = this.stdoutBuffer.indexOf('\n')
      if (newlineIndex === -1) return

      const line = this.stdoutBuffer.slice(0, newlineIndex).trim()
      this.stdoutBuffer = this.stdoutBuffer.slice(newlineIndex + 1)
      if (!line) continue

      try {
        const frame = JSON.parse(line) as JsonRpcResponse | { method?: string; params?: JsonValue; id?: number }
        this.handleFrame(frame)
      } catch (error) {
        this.lastError = error instanceof Error ? error.message : String(error)
        this.emit('parse-error', line)
      }
    }
  }

  private handleFrame(frame: JsonRpcResponse | { method?: string; params?: JsonValue; id?: number }): void {
    if ('id' in frame && typeof frame.id === 'number' && !('method' in frame)) {
      const pending = this.pending.get(frame.id)
      if (!pending) return

      clearTimeout(pending.timeout)
      this.pending.delete(frame.id)
      if ('error' in frame && frame.error) {
        pending.reject(new Error(frame.error.message))
      } else {
        pending.resolve(('result' in frame ? frame.result : null) ?? null)
      }
      return
    }

    if ('method' in frame && frame.method) {
      if (typeof frame.id === 'number') {
        void this.respondToBackendRequest(frame.id, frame.method, frame.params ?? null)
      } else {
        this.emit('notification', { method: frame.method, params: frame.params ?? null })
        // Any notification (e.g. session/update) proves the backend is alive, so
        // rearm the inactivity clock on idle-mode calls like chat/prompt.
        for (const pending of this.pending.values()) {
          pending.resetTimeout?.()
        }
      }
    }
  }

  private async respondToBackendRequest(id: number, method: string, params: JsonValue): Promise<void> {
    if (!this.requestHandler) {
      this.child?.stdin.write(
        `${JSON.stringify({
          jsonrpc: '2.0',
          id,
          error: {
            code: -32601,
            message: `Main-process method not implemented: ${method}`
          }
        })}\n`
      )
      return
    }

    try {
      const result = await this.requestHandler(method, params)
      this.child?.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', id, result: result ?? null })}\n`)
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      const response = {
        jsonrpc: '2.0',
        id,
        error: {
          code: -32603,
          message
        }
      }
      this.child?.stdin.write(`${JSON.stringify(response)}\n`)
    }
  }

  private rejectAll(error: Error): void {
    for (const [id, pending] of this.pending) {
      clearTimeout(pending.timeout)
      pending.reject(error)
      this.pending.delete(id)
    }
  }
}
