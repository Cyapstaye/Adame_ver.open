import electronUpdater from 'electron-updater'
import type { App } from '../shared/electron'
import type { UpdateStatus } from '../shared/harness-types'

// electron-updater ships as CommonJS; under "type": "module" the named export
// isn't reliably reachable, so pull autoUpdater off the default export.
const { autoUpdater } = electronUpdater

type Broadcast = (channel: string, payload: UpdateStatus) => void

// Wraps electron-updater's autoUpdater behind a small status machine. The button
// is MANUAL: we never auto-download — the renderer drives check → download →
// install and reflects each transition via the broadcast `updater:status` event.
export class UpdaterManager {
  private readonly app: App
  private readonly broadcast: Broadcast
  private status: UpdateStatus

  constructor(app: App, broadcast: Broadcast) {
    this.app = app
    this.broadcast = broadcast
    this.status = {
      state: 'idle',
      currentVersion: app.getVersion(),
      version: null,
      percent: null,
      error: null
    }

    // In dev there's no app-update.yml and autoUpdater throws on use, so we only
    // wire the real updater in a packaged app. Dev stays a benign 'idle'.
    if (!app.isPackaged) return

    autoUpdater.autoDownload = false
    autoUpdater.autoInstallOnAppQuit = true

    autoUpdater.on('checking-for-update', () => this.set({ state: 'checking', error: null }))
    autoUpdater.on('update-available', (info) =>
      this.set({ state: 'available', version: info.version, error: null })
    )
    autoUpdater.on('update-not-available', (info) =>
      this.set({ state: 'not-available', version: info.version, percent: null, error: null })
    )
    autoUpdater.on('download-progress', (progress) =>
      this.set({ state: 'downloading', percent: Math.round(progress.percent) })
    )
    autoUpdater.on('update-downloaded', (info) =>
      this.set({ state: 'downloaded', version: info.version, percent: 100, error: null })
    )
    autoUpdater.on('error', (err) =>
      this.set({ state: 'error', percent: null, error: err == null ? 'Update failed' : String(err.message ?? err) })
    )
  }

  private set(patch: Partial<UpdateStatus>): void {
    this.status = { ...this.status, ...patch }
    this.broadcast('updater:status', this.status)
  }

  getStatus(): UpdateStatus {
    return this.status
  }

  async check(): Promise<UpdateStatus> {
    if (!this.app.isPackaged) return this.status
    try {
      await autoUpdater.checkForUpdates()
    } catch (err) {
      this.set({ state: 'error', error: err instanceof Error ? err.message : String(err) })
    }
    return this.status
  }

  async download(): Promise<UpdateStatus> {
    if (!this.app.isPackaged) return this.status
    // Only meaningful once an update is known to be available.
    if (this.status.state !== 'available' && this.status.state !== 'error') return this.status
    try {
      this.set({ state: 'downloading', percent: 0, error: null })
      await autoUpdater.downloadUpdate()
    } catch (err) {
      this.set({ state: 'error', percent: null, error: err instanceof Error ? err.message : String(err) })
    }
    return this.status
  }

  install(): void {
    if (!this.app.isPackaged) return
    if (this.status.state !== 'downloaded') return
    // Relaunches the app into the new version.
    autoUpdater.quitAndInstall()
  }
}
