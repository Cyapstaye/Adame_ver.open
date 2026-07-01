export type JsonValue = null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue }

export type BackendPhase = 'starting' | 'ready' | 'stopped' | 'error'

export type ExecutionAuthMode = 'passive' | 'autonomous'
export type ModelProvider = 'openai' | 'anthropic' | 'deepseek' | 'local'

export interface HostContext {
  appVersion: string
  platform: NodeJS.Platform
  arch: string
  homeDir: string
}

// Auto-updater lifecycle, surfaced to the renderer's update pill.
//   idle          - not yet checked (e.g. dev, or before first check)
//   checking      - querying the update feed
//   available     - a newer version exists, not yet downloaded (button: Download)
//   downloading   - download in progress (percent populated)
//   downloaded    - ready to install on restart (button: Restart)
//   not-available - already on the latest version
//   error         - last operation failed (message in `error`)
export type UpdateState =
  | 'idle'
  | 'checking'
  | 'available'
  | 'downloading'
  | 'downloaded'
  | 'not-available'
  | 'error'

export interface UpdateStatus {
  state: UpdateState
  currentVersion: string
  // The available/downloaded version, when known.
  version: string | null
  // Download progress 0–100, only meaningful while state === 'downloading'.
  percent: number | null
  // Human-readable failure reason, only set when state === 'error'.
  error: string | null
}

export interface BackendStatus {
  phase: BackendPhase
  pid: number | null
  dataDir: string
  serverPath: string
  lastError: string | null
  lastExitCode: number | null
}

export interface BackendPingResult {
  ok: boolean
  version: string
  provider: ModelProvider
  defaultModel: 'gpt-5.5' | string
  dataDir: string
}

export interface SessionSummary {
  id: string
  source: string
  title: string | null
  model: string | null
  provider: string | null
  workspacePath: string | null
  parentSessionId: string | null
  createdAt: number
  updatedAt: number
  branchedAt: number | null
  endReason: string | null
  pinnedAt: number | null
  archivedAt: number | null
  messageCount: number
}

export interface ChatMessage {
  id: number
  sessionId: string
  role: string
  content: string
  toolCallId: string | null
  toolCalls: JsonValue | null
  toolName: string | null
  createdAt: number
  tokenCount: number | null
  finishReason: string | null
  turnId: string | null
}

export interface PersistedRunGraph {
  turnId: string
  title: string | null
  status: RunNodeStatus
  nodes: RunGraphNode[]
}

export type OutputFileOrigin = 'promoted' | 'modified' | 'created'

export interface OutputFile {
  turnId: string
  path: string
  name: string
  mimeType: string
  origin: OutputFileOrigin
  size: number | null
  createdAt: number
}

export interface LoadedSession {
  session: SessionSummary
  messages: ChatMessage[]
  runGraphs?: PersistedRunGraph[]
  outputFiles?: OutputFile[]
  // Persisted reasoning text, keyed { turnId: { nodeId: text } }. Seeds the live
  // reasoning state on load so it survives an app restart.
  reasoningByTurn?: Record<string, Record<string, string>>
}

export interface ApiKeyStatus {
  configured: boolean
  source: 'safeStorage' | 'environment' | 'none'
  encryptionAvailable: boolean
  maskedKey: string | null
}

export interface SaveApiKeyResult {
  configured: boolean
}

// "Sign in with ChatGPT" (OAuth) state for the OpenAI provider. Never carries the
// tokens themselves — those stay encrypted in the main process.
export interface OpenAiOAuthStatus {
  connected: boolean
  accountId: string | null
  planType: string | null
  expiresAt: string | null
}

export interface LocalProviderSettings {
  baseUrl: string | null
  model: string | null
}

export interface SaveLocalProviderSettingsInput {
  baseUrl?: string | null
  model?: string | null
}

export interface ChatPromptResult {
  stopReason: string
  message: string
}

export interface ChatSendOptions {
  maxMode?: boolean
  imageEdit?: boolean
  provider?: ModelProvider
  model?: string
}

export interface ChatInterruptResult {
  interrupted: boolean
  newlyRequested: boolean
}

export type RunNodeStatus = 'pending' | 'running' | 'completed' | 'failed' | 'stopped'

export type RunNodeKind = 'orchestrator' | 'llm' | 'tool' | 'system' | 'subagent' | 'chapter' | 'orchestrated' | 'linear' | 'plan'

export interface RunNodeToolCall {
  name: string
  arguments: string | null
  result: string | null
}

export interface RunGraphNode {
  id: string
  parentId: string | null
  sequence: number
  title: string
  subtitle: string | null
  kind: RunNodeKind
  status: RunNodeStatus
  startedAt: number | null
  completedAt: number | null
  durationMs: number | null
  detail: string | null
  batchId?: string | null
  batchSize?: number | null
  input?: string | null
  output?: string | null
  toolCalls?: RunNodeToolCall[] | null
  // True on a load-time light node whose heavy fields were stripped; the renderer
  // lazy-loads the full detail on expand.
  detailStripped?: boolean
}

export interface RunGraphDetailResult {
  turnId: string
  nodes: RunGraphNode[]
}

export interface ClarificationRequest {
  requestId: string
  question: string
  options: string[]
}

export type RunGraphEventType =
  | 'run_started'
  | 'node_started'
  | 'node_completed'
  | 'node_failed'
  | 'run_completed'
  | 'run_failed'

export interface RunGraphEvent {
  type: RunGraphEventType
  sessionId: string
  turnId: string
  title: string | null
  status: RunNodeStatus
  node: RunGraphNode | null
  timestamp: number
}

export interface ChatEvent {
  sessionId: string
  update:
    | {
        type: 'agent_message_chunk'
        delta: string
      }
    | {
        // Live reasoning-summary stream for the executing ("Working") run node.
        // Live-only — not persisted, vanishes on reload. Keyed by node so the
        // renderer can attach it under the right chapter.
        type: 'reasoning_delta'
        turnId: string
        nodeId: string
        delta: string
      }
    | {
        type: 'final'
        message: string
        interrupted?: boolean
      }
    | {
        // The background title worker finished: swap the optimistic query-title for the
        // model-generated session title immediately, rather than at the post-turn refresh.
        type: 'session_title'
        title: string
      }
    | {
        type: 'error'
        message: string
      }
    | {
        type: 'run_graph'
        event: RunGraphEvent
      }
    | {
        type:
          | 'tool_started'
          | 'tool_delta'
          | 'tool_completed'
          | 'tool_failed'
          | 'permission_requested'
          | 'clarification_requested'
          | 'artifact_created'
        event: JsonValue
      }
    | {
        type: 'output_files'
        event: {
          turnId: string
          files: OutputFile[]
        }
      }
}

export interface AttachmentUploadInput {
  name: string
  mimeType: string
  size: number
  base64?: string
  path?: string
}

export interface UploadedAttachment {
  id: string
  name: string
  mimeType: string
  size: number
  path: string
  createdAt: number
}

export interface AttachmentUploadResult {
  attachment: UploadedAttachment
}

export interface WorkspaceContext {
  path: string | null
  name: string | null
}

export interface WorkspaceListResult {
  current: WorkspaceContext
  workspaces: WorkspaceContext[]
}

export interface TerminalOpenResult {
  opened: boolean
  workspace: WorkspaceContext
}

export interface ExecutionAuthModeResult {
  mode: ExecutionAuthMode
}

export interface ToolStatus {
  name: string
  category: string
  toolset: string
  mutating: boolean
  approval: string
  available: boolean
  unavailableReason: string | null
  timeoutSeconds: number | null
  resultBudget: number
}

export interface ToolListResult {
  tools: JsonValue[]
}

export interface ToolStatusResult {
  tools: ToolStatus[]
}

export interface BackendProcessResult {
  result: JsonValue
}

export interface ArtifactOpenResult {
  opened: boolean
  path: string
}

export interface ArtifactReadResult {
  path: string
  mimeType: string
  dataUrl: string
}

export interface FileDiffResult {
  hasDiff: boolean
  diff: string
}

export interface ContextStatus {
  replayTokens: number
  thresholdTokens: number
  usagePercent: number
  hasSummary: boolean
  compactedThroughId: number | null
  replayMessageCount: number
}

export interface MemoryItem {
  id: string
  target: string
  content: string
  tags: string[]
  createdAt: number
  updatedAt: number
}

export interface MemoryListResult {
  memories: MemoryItem[]
}

export interface PtyDataEvent {
  id: string
  data: string
}

export interface PtyExitEvent {
  id: string
  exitCode: number
}


export interface SkillConfigItem {
  id: string
  name: string
  description: string
  source: 'custom' | 'default' | 'agent' | 'user' | 'bundled'
  enabled: boolean
  content: string
  overridden?: boolean
  updatedAt?: number
}

export interface SkillConfigListResult {
  skills: SkillConfigItem[]
}

export interface SkillConfigUpdateInput {
  enabled?: boolean
  content?: string
}

export interface SkillConfigCreateInput {
  name: string
  description?: string
}

export interface SkillConfigImportInput {
  path: string
}

export interface AdameBridge {
  app: {
    getHostContext: () => Promise<HostContext>
  }
  updater: {
    // Trigger a feed check. No-op-ish in dev (returns an 'idle' status).
    check: () => Promise<UpdateStatus>
    // Start downloading an available update.
    download: () => Promise<UpdateStatus>
    // Quit and install a downloaded update (relaunches the app).
    install: () => Promise<void>
    // Current cached status without triggering a check.
    getStatus: () => Promise<UpdateStatus>
    // Subscribe to status changes; returns an unsubscribe fn.
    onStatus: (listener: (status: UpdateStatus) => void) => () => void
  }
  backend: {
    getStatus: () => Promise<BackendStatus>
    ping: () => Promise<BackendPingResult>
  }
  credentials: {
    getOpenAiApiKeyStatus: () => Promise<ApiKeyStatus>
    saveOpenAiApiKey: (apiKey: string) => Promise<SaveApiKeyResult>
    getOpenAiKey: () => Promise<string | null>
    getOpenAiOAuthStatus: () => Promise<OpenAiOAuthStatus>
    startOpenAiOAuth: () => Promise<OpenAiOAuthStatus>
    logoutOpenAiOAuth: () => Promise<OpenAiOAuthStatus>
    getAnthropicApiKeyStatus: () => Promise<ApiKeyStatus>
    getAnthropicKey: () => Promise<string | null>
    saveAnthropicApiKey: (apiKey: string) => Promise<SaveApiKeyResult>
    getDeepSeekApiKeyStatus: () => Promise<ApiKeyStatus>
    getDeepSeekKey: () => Promise<string | null>
    saveDeepSeekApiKey: (apiKey: string) => Promise<SaveApiKeyResult>
  }
  localProvider: {
    getSettings: () => Promise<LocalProviderSettings>
    saveSettings: (settings: SaveLocalProviderSettingsInput) => Promise<LocalProviderSettings>
  }
  sessions: {
    list: () => Promise<SessionSummary[]>
    create: (workspacePath?: string | null) => Promise<SessionSummary>
    branch: (sessionId: string, title?: string | null, fromMessageId?: number | null) => Promise<LoadedSession>
    load: (sessionId: string) => Promise<LoadedSession>
    archive: (sessionId: string) => Promise<SessionSummary>
    rename: (sessionId: string, title: string) => Promise<SessionSummary>
    setPinned: (sessionId: string, pinned: boolean) => Promise<SessionSummary>
    delete: (sessionId: string) => Promise<SessionSummary>
  }
  workspace: {
    get: () => Promise<WorkspaceContext>
    list: () => Promise<WorkspaceListResult>
    add: () => Promise<WorkspaceListResult>
    select: (workspacePath: string) => Promise<WorkspaceListResult>
    clear: () => Promise<WorkspaceListResult>
    remove: (workspacePath: string) => Promise<WorkspaceListResult>
  }
  terminal: {
    open: (workspacePath?: string | null) => Promise<TerminalOpenResult>
  }
  pty: {
    create: (cwd: string, cols?: number, rows?: number) => Promise<string>
    write: (id: string, data: string) => Promise<void>
    resize: (id: string, cols: number, rows: number) => Promise<void>
    kill: (id: string) => Promise<void>
    onData: (listener: (event: PtyDataEvent) => void) => () => void
    onExit: (listener: (event: PtyExitEvent) => void) => () => void
  }
  attachments: {
    upload: (input: AttachmentUploadInput) => Promise<AttachmentUploadResult>
    getLocalPath: (file: File) => string
  }
  executionAuth: {
    getMode: () => Promise<ExecutionAuthModeResult>
    setMode: (mode: ExecutionAuthMode) => Promise<ExecutionAuthModeResult>
  }
  tools: {
    list: () => Promise<ToolListResult>
    status: (sessionId?: string | null) => Promise<ToolStatusResult>
    configure: (key: string, value: JsonValue) => Promise<JsonValue>
  }
  skills: {
    list: () => Promise<SkillConfigListResult>
    create: (input: SkillConfigCreateInput) => Promise<SkillConfigItem>
    importExisting: () => Promise<SkillConfigItem | null>
    importPath: (path: string) => Promise<SkillConfigItem>
    update: (id: string, input: SkillConfigUpdateInput) => Promise<SkillConfigItem>
    delete: (id: string) => Promise<{ deleted: boolean; id: string }>
    restore: (id: string) => Promise<SkillConfigItem>
  }
  process: {
    list: (sessionId?: string | null) => Promise<BackendProcessResult>
    stop: (processId: string, sessionId?: string | null) => Promise<BackendProcessResult>
  }
  artifacts: {
    open: (path: string) => Promise<ArtifactOpenResult>
    read: (path: string) => Promise<ArtifactReadResult>
    revealInFolder: (path: string) => Promise<{ revealed: boolean }>
  }
  files: {
    diff: (sessionId: string, turnId: string, path: string) => Promise<FileDiffResult>
  }
  context: {
    status: (sessionId: string) => Promise<ContextStatus>
  }
  runGraph: {
    detail: (sessionId: string, turnId: string) => Promise<RunGraphDetailResult>
  }
  clarify: {
    respond: (requestId: string, answer: string | null, cancelled: boolean) => Promise<{ resolved: boolean }>
  }
  memory: {
    list: (query?: string | null) => Promise<MemoryListResult>
    delete: (id: string) => Promise<{ deleted: boolean; id: string }>
  }
  chat: {
    send: (
      sessionId: string,
      message: string,
      attachments?: UploadedAttachment[],
      options?: ChatSendOptions
    ) => Promise<ChatPromptResult>
    interrupt: (sessionId: string) => Promise<ChatInterruptResult>
    onEvent: (listener: (event: ChatEvent) => void) => () => void
  }
}
