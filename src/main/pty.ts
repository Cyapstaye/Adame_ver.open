import * as pty from 'node-pty'
import { randomUUID } from 'node:crypto'

export interface PtyDataEvent {
  id: string
  data: string
}

export interface PtyExitEvent {
  id: string
  exitCode: number
}

type Emit = (channel: string, payload: unknown) => void

/**
 * Owns the per-tab pseudo-terminals. Each `create` spawns a real shell rooted at a
 * directory; output is streamed to the renderer over `pty:data`, and the renderer
 * feeds keystrokes back via `write`. Sized by the xterm fit addon through `resize`.
 */
export class PtyManager {
  private readonly terminals = new Map<string, pty.IPty>()

  constructor(private readonly emit: Emit) {}

  create(cwd: string, cols = 80, rows = 24): string {
    const id = randomUUID()
    const shell = process.env.SHELL || (process.platform === 'win32' ? 'powershell.exe' : '/bin/zsh')
    const proc = pty.spawn(shell, [], {
      name: 'xterm-256color',
      cols,
      rows,
      cwd,
      env: process.env as { [key: string]: string }
    })
    this.terminals.set(id, proc)
    proc.onData((data: string) => this.emit('pty:data', { id, data } satisfies PtyDataEvent))
    proc.onExit(({ exitCode }: { exitCode: number }) => {
      this.terminals.delete(id)
      this.emit('pty:exit', { id, exitCode } satisfies PtyExitEvent)
    })
    return id
  }

  write(id: string, data: string): void {
    this.terminals.get(id)?.write(data)
  }

  resize(id: string, cols: number, rows: number): void {
    try {
      this.terminals.get(id)?.resize(Math.max(1, cols), Math.max(1, rows))
    } catch {
      /* a resize on a just-exited pty is harmless to drop */
    }
  }

  kill(id: string): void {
    const proc = this.terminals.get(id)
    if (!proc) {
      return
    }
    try {
      proc.kill()
    } catch {
      /* already gone */
    }
    this.terminals.delete(id)
  }

  killAll(): void {
    for (const id of [...this.terminals.keys()]) {
      this.kill(id)
    }
  }
}
