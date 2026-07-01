import * as electron from 'electron'

export const app = electron.app
export const BrowserWindow = electron.BrowserWindow
export const Menu = electron.Menu
export const dialog = electron.dialog
export const ipcMain = electron.ipcMain
export const shell = electron.shell
export const session = electron.session
export const safeStorage = electron.safeStorage
export const contextBridge = electron.contextBridge
export const ipcRenderer = electron.ipcRenderer
export const webUtils = electron.webUtils

export type { App, IpcRendererEvent } from 'electron'
