import { contextBridge, ipcRenderer, webUtils, type IpcRendererEvent } from '../shared/electron'
import type {
  AdameBridge,
  ApiKeyStatus,
  ArtifactOpenResult,
  ArtifactReadResult,
  AttachmentUploadInput,
  AttachmentUploadResult,
  BackendPingResult,
  BackendProcessResult,
  BackendStatus,
  ChatInterruptResult,
  ChatPromptResult,
  ChatSendOptions,
  ChatEvent,
  ContextStatus,
  FileDiffResult,
  MemoryListResult,
  ExecutionAuthMode,
  ExecutionAuthModeResult,
  HostContext,
  JsonValue,
  LoadedSession,
  LocalProviderSettings,
  OpenAiOAuthStatus,
  PtyDataEvent,
  PtyExitEvent,
  RunGraphDetailResult,
  SaveApiKeyResult,
  SaveLocalProviderSettingsInput,
  UpdateStatus,
  SessionSummary,
  TerminalOpenResult,
  ToolListResult,
  ToolStatusResult,
  SkillConfigCreateInput,
  SkillConfigItem,
  SkillConfigListResult,
  SkillConfigUpdateInput,
  UploadedAttachment,
  WorkspaceContext,
  WorkspaceListResult
} from '../shared/harness-types'

const bridge: AdameBridge = {
  app: {
    getHostContext: () => ipcRenderer.invoke('app:get-host-context') as Promise<HostContext>
  },
  updater: {
    check: () => ipcRenderer.invoke('updater:check') as Promise<UpdateStatus>,
    download: () => ipcRenderer.invoke('updater:download') as Promise<UpdateStatus>,
    install: () => ipcRenderer.invoke('updater:install') as Promise<void>,
    getStatus: () => ipcRenderer.invoke('updater:get-status') as Promise<UpdateStatus>,
    onStatus: (listener: (status: UpdateStatus) => void) => {
      const handler = (_event: IpcRendererEvent, status: UpdateStatus): void => listener(status)
      ipcRenderer.on('updater:status', handler)
      return () => ipcRenderer.removeListener('updater:status', handler)
    }
  },
  backend: {
    getStatus: () => ipcRenderer.invoke('backend:get-status') as Promise<BackendStatus>,
    ping: () => ipcRenderer.invoke('backend:ping') as Promise<BackendPingResult>
  },
  credentials: {
    getOpenAiApiKeyStatus: () => ipcRenderer.invoke('credentials:openai-status') as Promise<ApiKeyStatus>,
    saveOpenAiApiKey: (apiKey: string) =>
      ipcRenderer.invoke('credentials:save-openai-key', apiKey) as Promise<SaveApiKeyResult>,
    getOpenAiKey: () => ipcRenderer.invoke('credentials:openai-key') as Promise<string | null>,
    getOpenAiOAuthStatus: () =>
      ipcRenderer.invoke('credentials:openai-oauth-status') as Promise<OpenAiOAuthStatus>,
    startOpenAiOAuth: () => ipcRenderer.invoke('credentials:openai-oauth-start') as Promise<OpenAiOAuthStatus>,
    logoutOpenAiOAuth: () =>
      ipcRenderer.invoke('credentials:openai-oauth-logout') as Promise<OpenAiOAuthStatus>,
    getAnthropicApiKeyStatus: () => ipcRenderer.invoke('credentials:anthropic-status') as Promise<ApiKeyStatus>,
    getAnthropicKey: () => ipcRenderer.invoke('credentials:anthropic-key') as Promise<string | null>,
    saveAnthropicApiKey: (apiKey: string) =>
      ipcRenderer.invoke('credentials:save-anthropic-key', apiKey) as Promise<SaveApiKeyResult>,
    getDeepSeekApiKeyStatus: () => ipcRenderer.invoke('credentials:deepseek-status') as Promise<ApiKeyStatus>,
    getDeepSeekKey: () => ipcRenderer.invoke('credentials:deepseek-key') as Promise<string | null>,
    saveDeepSeekApiKey: (apiKey: string) =>
      ipcRenderer.invoke('credentials:save-deepseek-key', apiKey) as Promise<SaveApiKeyResult>
  },
  localProvider: {
    getSettings: () => ipcRenderer.invoke('local-provider:get-settings') as Promise<LocalProviderSettings>,
    saveSettings: (settings: SaveLocalProviderSettingsInput) =>
      ipcRenderer.invoke('local-provider:save-settings', settings) as Promise<LocalProviderSettings>
  },
  sessions: {
    list: () => ipcRenderer.invoke('sessions:list') as Promise<SessionSummary[]>,
    create: (workspacePath?: string | null) => ipcRenderer.invoke('sessions:create', workspacePath ?? null) as Promise<SessionSummary>,
    branch: (sessionId: string, title?: string | null, fromMessageId?: number | null) =>
      ipcRenderer.invoke('sessions:branch', sessionId, title ?? null, fromMessageId ?? null) as Promise<LoadedSession>,
    load: (sessionId: string) => ipcRenderer.invoke('sessions:load', sessionId) as Promise<LoadedSession>,
    archive: (sessionId: string) => ipcRenderer.invoke('sessions:archive', sessionId) as Promise<SessionSummary>,
    rename: (sessionId: string, title: string) =>
      ipcRenderer.invoke('sessions:rename', sessionId, title) as Promise<SessionSummary>,
    setPinned: (sessionId: string, pinned: boolean) =>
      ipcRenderer.invoke('sessions:set-pinned', sessionId, pinned) as Promise<SessionSummary>,
    delete: (sessionId: string) => ipcRenderer.invoke('sessions:delete', sessionId) as Promise<SessionSummary>
  },
  workspace: {
    get: () => ipcRenderer.invoke('workspace:get') as Promise<WorkspaceContext>,
    list: () => ipcRenderer.invoke('workspace:list') as Promise<WorkspaceListResult>,
    add: () => ipcRenderer.invoke('workspace:add') as Promise<WorkspaceListResult>,
    select: (workspacePath: string) => ipcRenderer.invoke('workspace:select', workspacePath) as Promise<WorkspaceListResult>,
    clear: () => ipcRenderer.invoke('workspace:clear') as Promise<WorkspaceListResult>,
    remove: (workspacePath: string) => ipcRenderer.invoke('workspace:remove', workspacePath) as Promise<WorkspaceListResult>
  },
  terminal: {
    open: (workspacePath: string | null = null) =>
      ipcRenderer.invoke('terminal:open', workspacePath) as Promise<TerminalOpenResult>
  },
  pty: {
    create: (cwd: string, cols = 80, rows = 24) => ipcRenderer.invoke('pty:create', cwd, cols, rows) as Promise<string>,
    write: (id: string, data: string) => ipcRenderer.invoke('pty:write', id, data) as Promise<void>,
    resize: (id: string, cols: number, rows: number) => ipcRenderer.invoke('pty:resize', id, cols, rows) as Promise<void>,
    kill: (id: string) => ipcRenderer.invoke('pty:kill', id) as Promise<void>,
    onData: (listener: (event: PtyDataEvent) => void) => {
      const handler = (_event: IpcRendererEvent, event: PtyDataEvent): void => listener(event)
      ipcRenderer.on('pty:data', handler)
      return () => ipcRenderer.removeListener('pty:data', handler)
    },
    onExit: (listener: (event: PtyExitEvent) => void) => {
      const handler = (_event: IpcRendererEvent, event: PtyExitEvent): void => listener(event)
      ipcRenderer.on('pty:exit', handler)
      return () => ipcRenderer.removeListener('pty:exit', handler)
    }
  },
  attachments: {
    upload: (input: AttachmentUploadInput) =>
      ipcRenderer.invoke('attachments:upload', input) as Promise<AttachmentUploadResult>,
    getLocalPath: (file: File) => {
      try {
        return webUtils.getPathForFile(file)
      } catch {
        return ''
      }
    }
  },
  executionAuth: {
    getMode: () => ipcRenderer.invoke('execution-auth:get') as Promise<ExecutionAuthModeResult>,
    setMode: (mode: ExecutionAuthMode) =>
      ipcRenderer.invoke('execution-auth:set', mode) as Promise<ExecutionAuthModeResult>
  },
  tools: {
    list: () => ipcRenderer.invoke('tools:list') as Promise<ToolListResult>,
    status: (sessionId?: string | null) => ipcRenderer.invoke('tools:status', sessionId ?? null) as Promise<ToolStatusResult>,
    configure: (key: string, value: JsonValue) => ipcRenderer.invoke('tools:configure', key, value) as Promise<JsonValue>
  },
  skills: {
    list: () => ipcRenderer.invoke('skills:list-config') as Promise<SkillConfigListResult>,
    create: (input: SkillConfigCreateInput) => ipcRenderer.invoke('skills:create-config', input) as Promise<SkillConfigItem>,
    importExisting: () => ipcRenderer.invoke('skills:import-config') as Promise<SkillConfigItem | null>,
    importPath: (path: string) => ipcRenderer.invoke('skills:import-path', path) as Promise<SkillConfigItem>,
    update: (id: string, input: SkillConfigUpdateInput) => ipcRenderer.invoke('skills:update-config', id, input) as Promise<SkillConfigItem>,
    delete: (id: string) => ipcRenderer.invoke('skills:delete-config', id) as Promise<{ deleted: boolean; id: string }>,
    restore: (id: string) => ipcRenderer.invoke('skills:restore-default', id) as Promise<SkillConfigItem>
  },
  process: {
    list: (sessionId?: string | null) => ipcRenderer.invoke('process:list', sessionId ?? null) as Promise<BackendProcessResult>,
    stop: (processId: string, sessionId?: string | null) =>
      ipcRenderer.invoke('process:stop', processId, sessionId ?? null) as Promise<BackendProcessResult>
  },
  artifacts: {
    open: (path: string) => ipcRenderer.invoke('artifacts:open', path) as Promise<ArtifactOpenResult>,
    read: (path: string) => ipcRenderer.invoke('artifacts:read', path) as Promise<ArtifactReadResult>,
    revealInFolder: (path: string) => ipcRenderer.invoke('artifacts:reveal', path) as Promise<{ revealed: boolean }>
  },
  files: {
    diff: (sessionId: string, turnId: string, path: string) =>
      ipcRenderer.invoke('files:diff', sessionId, turnId, path) as Promise<FileDiffResult>
  },
  context: {
    status: (sessionId: string) => ipcRenderer.invoke('context:status', sessionId) as Promise<ContextStatus>
  },
  runGraph: {
    detail: (sessionId: string, turnId: string) =>
      ipcRenderer.invoke('run-graph:detail', sessionId, turnId) as Promise<RunGraphDetailResult>
  },
  clarify: {
    respond: (requestId: string, answer: string | null, cancelled: boolean) =>
      ipcRenderer.invoke('clarify:respond', requestId, answer, cancelled) as Promise<{ resolved: boolean }>
  },
  memory: {
    list: (query?: string | null) => ipcRenderer.invoke('memory:list', query ?? null) as Promise<MemoryListResult>,
    delete: (id: string) => ipcRenderer.invoke('memory:delete', id) as Promise<{ deleted: boolean; id: string }>
  },
  chat: {
    send: (
      sessionId: string,
      message: string,
      attachments: UploadedAttachment[] = [],
      options: ChatSendOptions = {}
    ) => ipcRenderer.invoke('chat:send', sessionId, message, attachments, options) as Promise<ChatPromptResult>,
    interrupt: (sessionId: string) =>
      ipcRenderer.invoke('chat:interrupt', sessionId) as Promise<ChatInterruptResult>,
    onEvent: (listener: (event: ChatEvent) => void) => {
      const handler = (_event: IpcRendererEvent, event: ChatEvent): void => listener(event)
      ipcRenderer.on('chat:event', handler)
      return () => ipcRenderer.removeListener('chat:event', handler)
    }
  }
}

contextBridge.exposeInMainWorld('adame', bridge)
