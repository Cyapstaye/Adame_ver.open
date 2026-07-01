import { Fragment, useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { Terminal } from '@xterm/xterm'
import { FitAddon } from '@xterm/addon-fit'
import ReactMarkdown from 'react-markdown'
import type { Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import hljs from 'highlight.js'
import { startVoiceCapture, type VoiceCaptureHandle } from './realtime'
import '@xterm/xterm/css/xterm.css'
import 'highlight.js/styles/github.css'
import type { CSSProperties, ChangeEvent, DragEvent, FormEvent, KeyboardEvent, MouseEvent, PointerEvent, ReactElement, ReactNode } from 'react'
import type {
  ApiKeyStatus,
  ChatEvent,
  ChatMessage,
  ClarificationRequest,
  ExecutionAuthMode,
  PersistedRunGraph,
  LoadedSession,
  LocalProviderSettings,
  ModelProvider,
  OpenAiOAuthStatus,
  SaveLocalProviderSettingsInput,
  OutputFile,
  RunGraphEvent,
  RunGraphNode,
  RunNodeToolCall,
  RunNodeStatus,
  SessionSummary,
  UpdateStatus,
  UploadedAttachment,
  WorkspaceContext,
  WorkspaceListResult
} from '../../shared/harness-types'

const MAX_ATTACHMENTS_PER_MESSAGE = 20
const ATTACHMENT_LIMIT_ERROR = 'You can add at most 20 attachments to a message. Please select fewer attachments.'
const LEFT_SIDEBAR_WIDTH = 310
// At/above this window width the right bar docks (50/50 split); below it the bar
// opens as an 80%-wide overlay popup that doesn't push the session panes.
const RIGHT_BAR_DOCK_MIN_WIDTH = 800
const SESSION_WINDOW_MIN_WIDTH = 480
const MULTI_SESSION_MIN_WIDTH = SESSION_WINDOW_MIN_WIDTH * 2
const SESSION_WINDOW_MIN_HEIGHT = 520
const SESSION_HEADER_HEIGHT = 64
const USER_MESSAGE_COLLAPSED_LINES = 11
const SKILL_SLASH_RECENT_KEY = 'adame.recentSkillCalls.v1'
const MAX_SKILL_SLASH_SUGGESTIONS = 3
// Resize-handle bounds for the right pane (width) and terminal panel (height).
const MIN_RIGHT_BAR_WIDTH = 320
const MIN_TERMINAL_HEIGHT = 140
const DEFAULT_TERMINAL_HEIGHT = 300
const TERMINAL_PANEL_EXIT_MS = 220
const COMPOSER_EXIT_ANIMATION_MS = 220

interface ModelOption {
  id: string
  name: string
  provider: ModelProvider
}

const MODEL_SECTIONS: { id: string; label: string; models: ModelOption[] }[] = [
  { id: 'openai', label: 'OpenAI', models: [{ id: 'gpt-5.5', name: 'GPT-5.5', provider: 'openai' }] },
  {
    id: 'anthropic',
    label: 'Anthropic',
    models: [
      { id: 'claude-fable-5', name: 'Fable 5', provider: 'anthropic' },
      { id: 'claude-opus-4-8', name: 'Opus 4.8', provider: 'anthropic' },
      { id: 'claude-sonnet-5', name: 'Sonnet 5', provider: 'anthropic' },
      { id: 'claude-sonnet-4-6', name: 'Sonnet 4.6', provider: 'anthropic' }
    ]
  },
  {
    id: 'deepseek',
    label: 'DeepSeek',
    models: [
      { id: 'deepseek-v4-flash', name: 'DeepSeek V4 Flash', provider: 'deepseek' },
      { id: 'deepseek-v4-pro', name: 'DeepSeek V4 Pro', provider: 'deepseek' }
    ]
  }
]
// Selection is keyed by provider + id: a local server may legitimately expose a
// model id identical to a built-in cloud id (e.g. behind a LiteLLM proxy), and a
// bare-id key would silently resolve to the cloud entry.
const DEFAULT_MODEL_KEY = 'openai:gpt-5.5'

function modelOptionKey(model: ModelOption): string {
  return `${model.provider}:${model.id}`
}
const SESSION_VIEW_MODES = [1, 2, 4] as const
const DEV_DUMMY_SESSIONS: SessionSummary[] = [
  makeDevDummySession('dev-dummy-session-1', 'Refactor auth middleware', 4),
  makeDevDummySession('dev-dummy-session-2', 'Add edge case tests', 3),
  makeDevDummySession('dev-dummy-session-3', 'Migrate user schema', 2),
  makeDevDummySession('dev-dummy-session-4', 'Debug slow queries', 5)
]

function providerDisplayName(provider: ModelProvider): string {
  if (provider === 'anthropic') {
    return 'Anthropic'
  }
  if (provider === 'deepseek') {
    return 'DeepSeek'
  }
  if (provider === 'local') {
    return 'Local'
  }
  return 'OpenAI'
}

type SessionViewMode = (typeof SESSION_VIEW_MODES)[number]
type ComposerPresence = 'enter' | 'exit'
type SettingsTab = 'account' | 'interface'
type ConfigureCard = 'soul' | 'skills' | null
type SkillSectionKey = 'custom' | 'default'

interface SkillConfigItem {
  id: string
  name: string
  description: string
  source: 'custom' | 'default' | 'agent' | 'user' | 'bundled'
  enabled: boolean
  content: string
  overridden?: boolean
  updatedAt?: number
}

function isCustomSkillSource(source: SkillConfigItem['source']): boolean {
  return source === 'custom' || source === 'user' || source === 'agent'
}

function normalizeSkillSearch(value: string): string {
  return value.trim().toLocaleLowerCase()
}

function readRecentSkillIds(): string[] {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(SKILL_SLASH_RECENT_KEY) ?? '[]')
    return Array.isArray(parsed) ? parsed.filter((item): item is string => typeof item === 'string') : []
  } catch {
    return []
  }
}

function buildSkillSlashPrompt(skillName: string, remainder: string): string {
  const trimmedRemainder = remainder.trim()
  return [`Use the skill named "${skillName}" for this turn.`, trimmedRemainder ? `User request: ${trimmedRemainder}` : '']
    .filter(Boolean)
    .join('\n\n')
}

function resolveSkillSlashPrompt(message: string, skills: SkillConfigItem[]): { message: string; skill: SkillConfigItem | null } {
  const slashSkill = message.match(/^\/skill\s+(.+)$/i)
  if (!slashSkill) return { message, skill: null }
  const body = slashSkill[1].trim()
  if (!body) return { message, skill: null }
  const enabledSkills = skills.filter((skill) => skill.enabled)
  const byNameLength = [...enabledSkills].sort((a, b) => b.name.length - a.name.length)
  const matched = byNameLength.find((skill) => {
    const name = skill.name.toLocaleLowerCase()
    const lowerBody = body.toLocaleLowerCase()
    return lowerBody === name || lowerBody.startsWith(`${name} `)
  })
  if (!matched) return { message: buildSkillSlashPrompt(body, ''), skill: null }
  return { message: buildSkillSlashPrompt(matched.name, body.slice(matched.name.length)), skill: matched }
}

function getComposerSkillCallHighlight(text: string, skills: SkillConfigItem[]): { start: number; end: number } | null {
  const slashSkill = text.match(/^\/skill\s+(.+)$/i)
  if (!slashSkill) return null
  const bodyStart = slashSkill[0].indexOf(slashSkill[1])
  if (bodyStart < 0) return null
  const body = slashSkill[1]
  const lowerBody = body.toLocaleLowerCase()
  const matched = [...skills]
    .filter((skill) => skill.enabled)
    .sort((a, b) => b.name.length - a.name.length)
    .find((skill) => {
      const name = skill.name.toLocaleLowerCase()
      return lowerBody === name || lowerBody.startsWith(`${name} `) || lowerBody.startsWith(`${name}\n`)
    })
  if (!matched) return null
  return { start: 0, end: bodyStart + matched.name.length }
}

const formatSkillUpdatedAt = (timestamp?: number): string => {
  if (!timestamp || !Number.isFinite(timestamp)) return 'Unknown'
  const date = new Date(timestamp * 1000)
  if (Number.isNaN(date.getTime())) return 'Unknown'
  return date.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' })
}

interface ComposerExitState {
  paneIndex: number
  token: number
}

interface SessionContextMenuState {
  sessionId: string
  x: number
  y: number
}

interface RenameSessionState {
  sessionId: string
  title: string
}

interface ProjectSessionGroup {
  workspacePath: string
  workspaceName: string
  sessions: SessionSummary[]
}

interface PendingAttachmentFile {
  file: File
  name: string
}

// A double-click on a pane only collapses to single view when it lands on blank
// background — not on any of this content/interactive chrome. The assistant message
// container is intentionally NOT here: it's full-width and would swallow every
// expand-click, so it's handled specially (only its actual text blocks the expand).
const PANE_CONTENT_SELECTOR =
  '.user-message-bubble, .image-gallery, .artifact-images, .artifact-image, .run-block, .reasoning-panel, .chat-dock, .session-chip, button, a, input, textarea, select, [role="dialog"], [role="menu"]'

// Pure: the slot map after a view-mode switch.
function planSlots(
  current: SessionSlotMap,
  fromMode: SessionViewMode,
  toMode: SessionViewMode,
  fromSelected: number
): SessionSlotMap {
  const from = current[fromMode]
  if (toMode === 1) {
    return { ...current, 1: [from[fromSelected] ?? null] }
  }
  if (toMode === 2) {
    if (fromMode === 4) {
      // Show the selected pane's row, and promote it to the 4-view's top row so the
      // other row stays "beneath" on a later 2 → 4 (no duplication).
      const rowStart = fromSelected < 2 ? 0 : 2
      const otherStart = rowStart === 0 ? 2 : 0
      const reordered = [from[rowStart] ?? null, from[rowStart + 1] ?? null, from[otherStart] ?? null, from[otherStart + 1] ?? null]
      return { ...current, 2: [reordered[0], reordered[1]], 4: reordered }
    }
    // 1 → 2: viewed session first; the other pane starts blank.
    return { ...current, 2: [from[0] ?? null, null] }
  }
  // toMode === 4
  if (fromMode === 2) {
    return { ...current, 4: [from[0] ?? null, from[1] ?? null, current[4][2] ?? null, current[4][3] ?? null] }
  }
  // 1 → 4: viewed session first; the rest start blank.
  return { ...current, 4: [from[0] ?? null, null, null, null] }
}

interface LiveGalleryState {
  images: RenderedArtifact[]
  total: number
  waveSize: number
  running: boolean
}

interface RunCanvasState {
  sessionId: string
  turnId: string
  title: string | null
  status: RunNodeStatus
  nodes: Record<string, RunGraphNode>
  nodeOrder: string[]
  startedAt: number
  updatedAt: number
  // Live runs carry full node detail in memory; persisted (reloaded) runs load
  // light nodes and fetch heavy detail on first expand.
  detailLoaded?: boolean
}

// Stable empty reasoning map so messages without reasoning don't get a fresh object
// (and a needless re-render) on every render pass.
const EMPTY_REASONING: Record<string, string> = {}

interface SessionTranscriptState {
  session: LoadedSession['session'] | null
  messages: ChatMessage[]
  loading: boolean
  error: string | null
}

interface RenderMessage {
  id: string
  numericId?: number
  role: string
  content: string
  pending?: boolean
  turnId?: string | null
  finishReason?: string | null
  userOrdinal?: number
}

interface UserMessageVersionNavigation {
  sessionIds: string[]
  currentIndex: number
}

interface PendingUserMessageEdit {
  messageId: number
  previousMessageId: number | null
  draftBeforeEdit: { text: string; attachments: UploadedAttachment[] }
}

// What the right-bar viewer is showing: a workspace/output file, or a live URL
// (e.g. a localhost dev server the agent started) rendered in an embedded webview.
type RightBarTarget =
  | { sessionId: string; kind: 'file'; path: string; name: string; turnId: string }
  | { sessionId: string; kind: 'url'; url: string; name: string }

type RightBarTab = RightBarTarget & { id: string }

type SessionSlotMap = Record<SessionViewMode, Array<string | null>>
type SelectedPaneMap = Record<SessionViewMode, number>

interface BrowserFileSystemEntry {
  isFile: boolean
  isDirectory: boolean
  name: string
}

interface BrowserFileSystemFileEntry extends BrowserFileSystemEntry {
  file: (success: (file: File) => void, error?: (error: DOMException) => void) => void
}

interface BrowserFileSystemDirectoryEntry extends BrowserFileSystemEntry {
  createReader: () => {
    readEntries: (
      success: (entries: BrowserFileSystemEntry[]) => void,
      error?: (error: DOMException) => void
    ) => void
  }
}

type DataTransferItemWithEntry = DataTransferItem & {
  webkitGetAsEntry?: () => BrowserFileSystemEntry | null
}

function makeDevDummySession(id: string, title: string, messageCount: number): SessionSummary {
  const timestamp = Date.now()
  return {
    id,
    source: 'dev-fixture',
    title,
    model: 'gpt-5.5',
    provider: 'openai',
    workspacePath: '/Users/a1/Desktop/HARNESS APP',
    parentSessionId: null,
    createdAt: timestamp,
    updatedAt: timestamp,
    branchedAt: null,
    endReason: null,
    pinnedAt: null,
    archivedAt: null,
    messageCount
  }
}

function isDevDummySessionId(sessionId: string | null): boolean {
  return Boolean(sessionId?.startsWith('dev-dummy-session-'))
}

export function App(): ReactElement {
  const isElectronHost = Boolean(window.adame)
  const [sessions, setSessions] = useState<SessionSummary[]>([])
  // Sidebar entries shown the instant a first query is sent, titled with the query.
  // The post-reply refresh replaces them with the backend's auto-titled session.
  const [optimisticSessions, setOptimisticSessions] = useState<SessionSummary[]>([])
  // Sessions whose turn finished while the user wasn't viewing them → blue sidebar
  // dot until they open the session. Cleared when the session becomes visible.
  const [unseenSessions, setUnseenSessions] = useState<Set<string>>(() => new Set())
  const [workspace, setWorkspace] = useState<WorkspaceContext>({ path: null, name: null })
  const [apiKeyStatus, setApiKeyStatus] = useState<ApiKeyStatus | null>(null)
  // "Sign in with ChatGPT" (OAuth) state for the OpenAI provider; supersedes the API
  // key when connected. isConnectingOpenAiOAuth gates the button during the browser flow.
  const [openAiOAuthStatus, setOpenAiOAuthStatus] = useState<OpenAiOAuthStatus | null>(null)
  const [isConnectingOpenAiOAuth, setIsConnectingOpenAiOAuth] = useState(false)
  const [anthropicApiKeyStatus, setAnthropicApiKeyStatus] = useState<ApiKeyStatus | null>(null)
  const [deepSeekApiKeyStatus, setDeepSeekApiKeyStatus] = useState<ApiKeyStatus | null>(null)
  const [isSettingsOpen, setIsSettingsOpen] = useState(false)
  // Small popup off the sidebar Settings button → opens the big modal on a chosen tab.
  const [isSettingsMenuOpen, setIsSettingsMenuOpen] = useState(false)
  const [settingsTab, setSettingsTab] = useState<SettingsTab>('interface')
  // Hidden "admin" toggle in the settings popup; gates a future mode (details TBD).
  const [isAdminMode, setIsAdminMode] = useState(false)
  // Configure ("Soul.md") view: a full main-pane screen. The soul orb expands into an
  // editor when clicked.
  const [isConfigureOpen, setIsConfigureOpen] = useState(false)
  const [expandedConfigureCard, setExpandedConfigureCard] = useState<ConfigureCard>(null)
  const [skills, setSkills] = useState<SkillConfigItem[]>([])
  const [skillsLoading, setSkillsLoading] = useState(false)
  const [skillsError, setSkillsError] = useState<string | null>(null)
  const [skillsLoadAttempt, setSkillsLoadAttempt] = useState(0)
  const [openSkillId, setOpenSkillId] = useState<string | null>(null)
  // Editable soul body (the file minus its parsed title). In-session only for now —
  // persisting back to soul.md needs a read/save IPC.
  const [soulBody, setSoulBody] = useState(INITIAL_SOUL.body)
  const [savedSoulBody, setSavedSoulBody] = useState(INITIAL_SOUL.body)
  const [apiKeyInput, setApiKeyInput] = useState('')
  const [anthropicApiKeyInput, setAnthropicApiKeyInput] = useState('')
  const [deepSeekApiKeyInput, setDeepSeekApiKeyInput] = useState('')
  // Local (OpenAI-compatible) provider: persisted Base URL/model/optional-key
  // status plus the settings form inputs and the discovered model list.
  const [localProviderSettings, setLocalProviderSettings] = useState<LocalProviderSettings | null>(null)
  const [localBaseUrlInput, setLocalBaseUrlInput] = useState('')
  const [localModelInput, setLocalModelInput] = useState('')
  // What the last settings load returned, to tell pristine inputs from edits.
  const lastLoadedApiKeyValues = useRef<{ openAi: string; anthropic: string; deepSeek: string }>({
    openAi: '',
    anthropic: '',
    deepSeek: ''
  })
  const lastLoadedLocalSettings = useRef<{ baseUrl: string; model: string }>({
    baseUrl: '',
    model: ''
  })
  const [settingsMessage, setSettingsMessage] = useState<string | null>(null)
  const [settingsError, setSettingsError] = useState<string | null>(null)
  const [accountSettingsSaved, setAccountSettingsSaved] = useState(false)
  const accountSettingsSavedTimer = useRef<number | null>(null)
  const [prompt, setPrompt] = useState('')
  const [composerSelectionStart, setComposerSelectionStart] = useState(0)
  const [composerScrollTop, setComposerScrollTop] = useState(0)
  const [activeSkillSuggestionIndex, setActiveSkillSuggestionIndex] = useState(-1)
  const [recentSkillIds, setRecentSkillIds] = useState<string[]>(() => (typeof window === 'undefined' ? [] : readRecentSkillIds()))
  const [composerError, setComposerError] = useState<string | null>(null)
  // Voice input: record the mic, then transcribe the clip into the composer.
  const [isRecording, setIsRecording] = useState(false)
  const transcriberRef = useRef<VoiceCaptureHandle | null>(null)
  const [workspaceOptions, setWorkspaceOptions] = useState<WorkspaceContext[]>([])
  const [isWorkspacePickerOpen, setIsWorkspacePickerOpen] = useState(false)
  const [workspaceSearch, setWorkspaceSearch] = useState('')
  // Per-session send state, so a run in one session never blocks another session's
  // composer. A session id is in `sendingSessions` while its turn is in flight.
  const [sendingSessions, setSendingSessions] = useState<Set<string>>(() => new Set())
  const [interruptingSessions, setInterruptingSessions] = useState<Set<string>>(() => new Set())
  // Pending clarification questions the agent is blocked on, queued per session.
  const [clarificationsBySession, setClarificationsBySession] = useState<Record<string, ClarificationRequest[]>>({})
  // Live image-batch galleries, keyed [sessionId][turnId], fed by artifact_created events.
  const [liveGalleries, setLiveGalleries] = useState<Record<string, Record<string, LiveGalleryState>>>({})
  // Curated per-turn output files, keyed [sessionId][turnId]; from load + output_files events.
  const [outputFilesByTurn, setOutputFilesByTurn] = useState<Record<string, Record<string, OutputFile[]>>>({})
  const [executionAuthMode, setExecutionAuthModeState] = useState<ExecutionAuthMode>('autonomous')
  const [isExecutionAuthMenuOpen, setIsExecutionAuthMenuOpen] = useState(false)
  const [isModelMenuOpen, setIsModelMenuOpen] = useState(false)
  const [selectedModelKey, setSelectedModelKey] = useState(DEFAULT_MODEL_KEY)
  // The model menu is an accordion: at most one provider section is expanded. Opening
  // the menu defaults to the selected model's section; clicking a header swaps which is
  // open (or collapses it). Holds the section id, or null when all are collapsed.
  const [expandedModelSection, setExpandedModelSection] = useState<string | null>(null)
  // MAX mode → backend sends extra-high reasoning effort on each call.
  const [isMaxMode, setIsMaxMode] = useState(false)
  const [attachments, setAttachments] = useState<UploadedAttachment[]>([])
  // A gallery image "queued" into the composer: shown big in a dim popup, attached
  // to the next sent message.
  const [queueImagePath, setQueueImagePath] = useState<string | null>(null)
  // Clicking an attachment pill dims its pane and renders the image inline.
  const [attachmentPreview, setAttachmentPreview] = useState<{ sessionId: string; path: string; name: string } | null>(null)
  const [queueImageDataUrl, setQueueImageDataUrl] = useState<string | null>(null)
  // The composited overlay (original image + the green marks on top), as a PNG data URL,
  // or null. A ref so painting never re-renders the overlay; read at send time and sent as
  // the second image alongside the clean original.
  const queueOverlayRef = useRef<string | null>(null)
  // Per-session composer drafts. `prompt`/`attachments` hold the *active* composer;
  // these preserve each session's own text+attachments so switching panes shows
  // that session's composer, not a shared one.
  const [draftsByComposer, setDraftsByComposer] = useState<
    Record<string, { text: string; attachments: UploadedAttachment[] }>
  >({})
  const [isDragOverComposer, setIsDragOverComposer] = useState(false)
  const [isUploadingAttachment, setIsUploadingAttachment] = useState(false)
  const [isSidebarCollapsedByUser, setIsSidebarCollapsedByUser] = useState(false)
  // App-update affordance in the sidebar chrome, driven by the real auto-updater.
  // null until the first status arrives from main (renders nothing).
  const [updateStatus, setUpdateStatus] = useState<UpdateStatus | null>(null)
  // When auto-collapsed at narrow widths, the sidebar opens as an overlay drawer.
  const [isSidebarOverlayOpen, setIsSidebarOverlayOpen] = useState(false)
  // Right bar (blank for now): closed by default; the toolbar button opens it. Docks
  // when there's room, otherwise opens as a right-side overlay drawer.
  const [isRightBarOpen, setIsRightBarOpen] = useState(false)
  // The right bar is a multi-tab pane: each open file/preview is a tab with a chip.
  const [rightBarTabs, setRightBarTabs] = useState<RightBarTab[]>([])
  const [activeRightBarTabId, setActiveRightBarTabId] = useState<string | null>(null)
  // The tab whose webview currently has focus (its chip glows; cmd+/-/devtools route
  // to that web content via the main process).
  const [focusedWebviewTabId, setFocusedWebviewTabId] = useState<string | null>(null)
  // User-dragged sizes for the resize handles (null right width = default 50/80%).
  const [rightBarWidth, setRightBarWidth] = useState<number | null>(null)
  const [terminalHeight, setTerminalHeight] = useState(DEFAULT_TERMINAL_HEIGHT)
  // While dragging a handle, a full-window shield captures mouse events so a webview
  // can't swallow them mid-drag.
  const [resizingAxis, setResizingAxis] = useState<'col' | 'row' | null>(null)
  // Embedded terminal panel: a list of open pty tabs (keyed by id, labelled by the
  // directory they run in) shown in a slide-up panel at the bottom of the workspace.
  const [terminals, setTerminals] = useState<{ id: string; cwd: string }[]>([])
  const [activeTerminalId, setActiveTerminalId] = useState<string | null>(null)
  const [isTerminalPanelClosing, setIsTerminalPanelClosing] = useState(false)
  const [mainContentHeight, setMainContentHeight] = useState(0)
  const mainContentRef = useRef<HTMLDivElement | null>(null)
  const [sessionTranscripts, setSessionTranscripts] = useState<Record<string, SessionTranscriptState>>({})
  const [editingUserMessages, setEditingUserMessages] = useState<Record<string, PendingUserMessageEdit>>({})
  const [pendingUserMessages, setPendingUserMessages] = useState<Record<string, ChatMessage>>({})
  const [assistantDrafts, setAssistantDrafts] = useState<Record<string, string>>({})
  // Live reasoning-summary text, keyed by turn → node. Kept OUTSIDE the run object so
  // rebuilding runs (persisted-merge, run-graph events) can never drop it. Live-only:
  // resets on a full app reload, as designed.
  const [reasoningByTurn, setReasoningByTurn] = useState<Record<string, Record<string, string>>>({})
  const [chatErrors, setChatErrors] = useState<Record<string, string>>({})
  const [runsBySession, setRunsBySession] = useState<Record<string, RunCanvasState[]>>({})
  const [collapsedRunsByTurn, setCollapsedRunsByTurn] = useState<Record<string, boolean>>({})
  const [expandedRun, setExpandedRun] = useState<{ sessionId: string; turnId: string } | null>(null)
  const [requestedSessionViewMode, setRequestedSessionViewMode] = useState<SessionViewMode>(1)
  const [appWindowWidth, setAppWindowWidth] = useState(0)
  const [mainPageWidth, setMainPageWidth] = useState(0)
  const [mainPageHeight, setMainPageHeight] = useState(0)
  const [sessionSlotsByMode, setSessionSlotsByMode] = useState<SessionSlotMap>({
    1: [null],
    2: [null, null],
    4: [null, null, null, null]
  })
  const [selectedPaneByMode, setSelectedPaneByMode] = useState<SelectedPaneMap>({ 1: 0, 2: 0, 4: 0 })
  // Brief flag that plays the multi→single entrance animation.
  const [singleViewEntering, setSingleViewEntering] = useState(false)
  const [draggedPaneIndex, setDraggedPaneIndex] = useState<number | null>(null)
  const [exitingComposerPane, setExitingComposerPane] = useState<ComposerExitState | null>(null)
  const [sessionContextMenu, setSessionContextMenu] = useState<SessionContextMenuState | null>(null)
  const [imageContextMenu, setImageContextMenu] = useState<{ x: number; y: number; path: string } | null>(null)
  const [renameSession, setRenameSession] = useState<RenameSessionState | null>(null)
  const [renameError, setRenameError] = useState<string | null>(null)
  // Inline (double-click) rename in the sidebar: the session whose title is being edited.
  const [editingSessionId, setEditingSessionId] = useState<string | null>(null)
  const [collapsedProjectPaths, setCollapsedProjectPaths] = useState<Set<string>>(() => new Set())
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const composerTextareaRef = useRef<HTMLTextAreaElement | null>(null)
  const mainPageRef = useRef<HTMLElement | null>(null)
  const paneRefs = useRef<Array<HTMLElement | null>>([])
  const composerExitTimerRef = useRef<number | null>(null)
  // The chat-event listener is registered once; it reads the currently-SELECTED
  // session through this ref (not a stale closure) to decide if a finished turn is
  // "unseen". Being merely visible in multi-session view does not count as selected.
  const selectedSessionIdRef = useRef<string | null>(null)
  // The composer key (session id, or a per-slot key for a blank pane) whose draft
  // is currently loaded into prompt/attachments — used to save it on switch.
  const composerKeyRef = useRef<string | null>(null)

  const completedSessions = useMemo(() => {
    // Merge in optimistic entries for sessions the backend list doesn't yet include
    // (a first query that hasn't produced its persisted/auto-titled session).
    const knownIds = new Set(sessions.map((session) => session.id))
    const pending = optimisticSessions.filter((session) => !knownIds.has(session.id))
    return [...pending, ...sessions]
      .filter((session) => session.title && session.messageCount > 0)
      .sort(compareSessionsForSidebar)
  }, [sessions, optimisticSessions])
  const sessionsById = useMemo(() => new Map(completedSessions.map((session) => [session.id, session])), [completedSessions])
  // The left sidebar is session-family level, not version level: message-edit branches
  // stay reachable from the inline back/forward controls under the edited message, but
  // they must not create extra Chat rows or fake Project groups from inherited workspaces.
  const sidebarSessions = useMemo(
    () =>
      completedSessions.filter(
        (session) => getSidebarRepresentativeSessionId(session.id, (sessionId) => sessionsById.get(sessionId) ?? null) === session.id
      ),
    [completedSessions, sessionsById]
  )
  const projectSessionGroups = useMemo(() => groupProjectSessions(sidebarSessions), [sidebarSessions])
  // "Chats" = sessions without a user-chosen workspace (the auto-assigned
  // <id>_output folder doesn't count as a project).
  const chatSessions = useMemo(
    () => sidebarSessions.filter((session) => !sessionHasRealWorkspace(session)),
    [sidebarSessions]
  )
  // Per-session sidebar status: running (a turn is active) > unseen (finished while
  // the user wasn't looking) > idle.
  const sessionStatuses = useMemo(() => {
    const status: Record<string, 'running' | 'unseen' | 'idle'> = {}
    for (const [sessionId, runs] of Object.entries(runsBySession)) {
      if (runs.some((run) => run.status === 'running')) {
        status[sessionId] = 'running'
      }
    }
    for (const id of sendingSessions) {
      status[id] = 'running'
    }
    for (const sessionId of unseenSessions) {
      if (!status[sessionId]) {
        status[sessionId] = 'unseen'
      }
    }
    return status
  }, [runsBySession, sendingSessions, unseenSessions])
  const sidebarSessionStatuses = useMemo(() => {
    const status: Record<string, 'running' | 'unseen' | 'idle'> = {}
    const priority = { idle: 0, unseen: 1, running: 2 } as const
    for (const [sessionId, sessionStatus] of Object.entries(sessionStatuses)) {
      const sidebarSessionId = getSidebarSessionId(sessionId)
      const current = status[sidebarSessionId] ?? 'idle'
      if (priority[sessionStatus] > priority[current]) {
        status[sidebarSessionId] = sessionStatus
      }
    }
    return status
  }, [sessionStatuses, sessionsById, sessionTranscripts])
  const isMultiSessionViewAvailable = mainPageWidth === 0 || mainPageWidth >= MULTI_SESSION_MIN_WIDTH
  // 4-up needs two rows that each clear the minimum pane height; otherwise fall back
  // to 2-up. Measured on the content area, which the terminal panel shrinks.
  const measuredContentHeight = mainContentHeight || (mainPageHeight ? mainPageHeight - SESSION_HEADER_HEIGHT : 0)
  const isFourSessionViewAvailable = measuredContentHeight === 0 || measuredContentHeight >= SESSION_WINDOW_MIN_HEIGHT * 2
  const requestedSessionColumnCount = requestedSessionViewMode === 1 ? 1 : 2
  const requestedMainFieldMinWidth = SESSION_WINDOW_MIN_WIDTH * requestedSessionColumnCount
  const expandedMainFieldWidth = Math.max(0, appWindowWidth - LEFT_SIDEBAR_WIDTH)
  const isSidebarAutoCollapsed = appWindowWidth > 0 && expandedMainFieldWidth <= requestedMainFieldMinWidth
  // Right bar docks (50/50 split, pushing the panes) on wide screens; below 800px it
  // opens as an 80%-wide overlay popup that doesn't push the panes.
  const rightBarIsOverlay = appWindowWidth > 0 && appWindowWidth < RIGHT_BAR_DOCK_MIN_WIDTH
  const isRightBarDocked = isRightBarOpen && !rightBarIsOverlay
  const isRightBarDrawer = isRightBarOpen && rightBarIsOverlay
  // A docked right bar takes half the screen, leaving no room for the left bar, so
  // the left auto-folds while it's open (reversible — it returns when the right closes).
  const isSidebarCollapsed = isSidebarCollapsedByUser || isSidebarAutoCollapsed || isRightBarDocked
  const sessionViewMode: SessionViewMode = !isMultiSessionViewAvailable
    ? 1
    : requestedSessionViewMode === 4 && !isFourSessionViewAvailable
      ? 2
      : requestedSessionViewMode
  const visibleSessionSlots = sessionSlotsByMode[sessionViewMode]
  const selectedPaneIndex = Math.min(selectedPaneByMode[sessionViewMode] ?? 0, sessionViewMode - 1)
  const selectedSessionId = visibleSessionSlots[selectedPaneIndex] ?? null
  // The composer reflects only the SELECTED session's busy state — other running
  // sessions don't disable it.
  const isSelectedSessionSending = Boolean(selectedSessionId && sendingSessions.has(selectedSessionId))
  const isSelectedSessionInterrupting = Boolean(selectedSessionId && interruptingSessions.has(selectedSessionId))
  // The composer currently shown (the selected pane's). A blank pane gets a stable
  // per-slot key so its draft survives switching away and back.
  const activeComposerKey = selectedSessionId ?? `new:${sessionViewMode}:${selectedPaneIndex}`
  const visibleSessionIdsKey = visibleSessionSlots.filter(Boolean).join('|')
  const selectedSidebarSessionId = selectedSessionId ? getSidebarSessionId(selectedSessionId) : null
  const visibleSidebarSessionIds = visibleSessionSlots
    .filter((sessionId): sessionId is string => sessionId !== null)
    .map((sessionId) => getSidebarSessionId(sessionId))
  const filteredWorkspaceOptions = useMemo(() => {
    const query = workspaceSearch.trim().toLowerCase()
    if (!query) {
      return workspaceOptions
    }
    return workspaceOptions.filter((option) => {
      const name = option.name?.toLowerCase() ?? ''
      const path = option.path?.toLowerCase() ?? ''
      return name.includes(query) || path.includes(query)
    })
  }, [workspaceOptions, workspaceSearch])

  async function refreshSessions(): Promise<void> {
    const bridge = window.adame
    if (!bridge) {
      setSessions(import.meta.env.DEV ? DEV_DUMMY_SESSIONS : [])
      return
    }
    try {
      const realSessions = await bridge.sessions.list()
      setSessions(import.meta.env.DEV && realSessions.length === 0 ? DEV_DUMMY_SESSIONS : realSessions)
      // Drop optimistic entries the backend now returns (it owns the title now).
      const known = new Set(realSessions.map((session) => session.id))
      setOptimisticSessions((current) => current.filter((session) => !known.has(session.id)))
    } catch {
      setSessions(import.meta.env.DEV ? DEV_DUMMY_SESSIONS : [])
    }
  }

  async function loadSessionIntoState(sessionId: string): Promise<void> {
    if (isDevDummySessionId(sessionId)) {
      setSessionTranscripts((current) => ({
        ...current,
        [sessionId]: current[sessionId] ?? {
          session: sessionsById.get(sessionId) ?? null,
          messages: [],
          loading: false,
          error: null
        }
      }))
      return
    }

    const bridge = window.adame
    if (!bridge) {
      return
    }

    setSessionTranscripts((current) => ({
      ...current,
      [sessionId]: {
        session: current[sessionId]?.session ?? sessionsById.get(sessionId) ?? null,
        messages: current[sessionId]?.messages ?? [],
        loading: true,
        error: null
      }
    }))

    try {
      const loaded = await bridge.sessions.load(sessionId)
      setSessionTranscripts((current) => ({
        ...current,
        [sessionId]: {
          session: loaded.session,
          messages: loaded.messages,
          loading: false,
          error: null
        }
      }))
      setRunsBySession((current) => mergePersistedRuns(current, sessionId, loaded.runGraphs ?? []))
      setOutputFilesByTurn((current) => ({ ...current, [sessionId]: groupOutputFiles(loaded.outputFiles ?? []) }))
      // Seed persisted reasoning, but let any live (in-memory) reasoning win for turns
      // currently streaming — they hold the freshest text.
      if (loaded.reasoningByTurn) {
        setReasoningByTurn((current) => ({ ...loaded.reasoningByTurn, ...current }))
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to load session.'
      // The session no longer exists (e.g. deleted while stuck): self-heal by
      // dropping the ghost from the list/slots instead of leaving a stuck error.
      if (/session not found/i.test(message)) {
        removeSessionFromAllSlots(sessionId)
        setSessionTranscripts((current) => removeRecordKey(current, sessionId))
        setRunsBySession((current) => removeRecordKey(current, sessionId))
        setSessions((current) => current.filter((session) => session.id !== sessionId))
        return
      }
      setSessionTranscripts((current) => ({
        ...current,
        [sessionId]: {
          session: current[sessionId]?.session ?? sessionsById.get(sessionId) ?? null,
          messages: current[sessionId]?.messages ?? [],
          loading: false,
          error: message
        }
      }))
    }
  }

  async function refreshApiKeyStatus(): Promise<void> {
    const bridge = window.adame
    if (!bridge) {
      setApiKeyStatus(null)
      setOpenAiOAuthStatus(null)
      setAnthropicApiKeyStatus(null)
      setDeepSeekApiKeyStatus(null)
      return
    }
    const [openAiStatus, openAiOAuth, anthropicStatus, deepSeekStatus, openAiKey, anthropicKey, deepSeekKey] =
      await Promise.all([
        bridge.credentials.getOpenAiApiKeyStatus(),
        bridge.credentials.getOpenAiOAuthStatus(),
        bridge.credentials.getAnthropicApiKeyStatus(),
        bridge.credentials.getDeepSeekApiKeyStatus(),
        bridge.credentials.getOpenAiKey(),
        bridge.credentials.getAnthropicKey(),
        bridge.credentials.getDeepSeekKey()
      ])
    const loadedOpenAiKey = openAiKey ?? ''
    const loadedAnthropicKey = anthropicKey ?? ''
    const loadedDeepSeekKey = deepSeekKey ?? ''
    setOpenAiOAuthStatus(openAiOAuth)
    setApiKeyStatus(openAiStatus)
    setAnthropicApiKeyStatus(anthropicStatus)
    setDeepSeekApiKeyStatus(deepSeekStatus)
    setApiKeyInput((current) =>
      current === '' || current === lastLoadedApiKeyValues.current.openAi ? loadedOpenAiKey : current
    )
    setAnthropicApiKeyInput((current) =>
      current === '' || current === lastLoadedApiKeyValues.current.anthropic ? loadedAnthropicKey : current
    )
    setDeepSeekApiKeyInput((current) =>
      current === '' || current === lastLoadedApiKeyValues.current.deepSeek ? loadedDeepSeekKey : current
    )
    lastLoadedApiKeyValues.current = {
      openAi: loadedOpenAiKey,
      anthropic: loadedAnthropicKey,
      deepSeek: loadedDeepSeekKey
    }
  }

  async function refreshLocalProviderSettings(): Promise<void> {
    const bridge = window.adame
    if (!bridge) {
      setLocalProviderSettings(null)
      return
    }
    const settings = await bridge.localProvider.getSettings()
    setLocalProviderSettings(settings)
    const loadedBaseUrl = settings.baseUrl ?? ''
    const loadedModel = settings.model ?? ''
    // The load resolves seconds after launch (it waits for the Python backend),
    // so only seed inputs the user hasn't started editing.
    setLocalBaseUrlInput((current) =>
      current === '' || current === lastLoadedLocalSettings.current.baseUrl ? loadedBaseUrl : current
    )
    setLocalModelInput((current) =>
      current === '' || current === lastLoadedLocalSettings.current.model ? loadedModel : current
    )
    lastLoadedLocalSettings.current = { baseUrl: loadedBaseUrl, model: loadedModel }
  }

  async function refreshWorkspace(): Promise<void> {
    const bridge = window.adame
    if (!bridge) {
      setWorkspace({ path: null, name: null })
      setWorkspaceOptions([])
      return
    }
    applyWorkspaceList(await bridge.workspace.list())
  }

  function applyWorkspaceList(result: WorkspaceListResult): void {
    setWorkspace(result.current)
    setWorkspaceOptions(result.workspaces)
  }

  async function refreshExecutionAuthMode(): Promise<void> {
    const bridge = window.adame
    if (!bridge) {
      setExecutionAuthModeState('autonomous')
      return
    }
    const result = await bridge.executionAuth.getMode()
    setExecutionAuthModeState(result.mode)
  }

  function startNewChat(): void {
    setIsConfigureOpen(false)
    setIsSidebarOverlayOpen(false)
    setPrompt('')
    setAttachments([])
    setComposerError(null)
    if (selectedSessionId) {
      setChatErrors((current) => removeRecordKey(current, selectedSessionId))
    }
    replaceSessionSlot(sessionViewMode, selectedPaneIndex, null)
  }

  function closeSessionWindow(paneIndex: number): void {
    const isClosingSelectedPane = paneIndex === selectedPaneIndex
    if (isClosingSelectedPane) {
      setPrompt('')
      setAttachments([])
      setComposerError(null)
      setIsWorkspacePickerOpen(false)
      setIsExecutionAuthMenuOpen(false)
    }
    replaceSessionSlot(sessionViewMode, paneIndex, null)
  }

  function toggleSidebar(): void {
    // Opening the left bar folds a docked right bar (the half-screen right bar leaves
    // no room for both), then reveals the left — as an overlay on narrow screens.
    if (isRightBarDocked) {
      setIsRightBarOpen(false)
      if (isSidebarAutoCollapsed) {
        setIsSidebarOverlayOpen(true)
      } else {
        setIsSidebarCollapsedByUser(false)
      }
      return
    }
    // Narrow widths: the bar is auto-collapsed, so the toggle opens/closes it as an
    // overlay drawer rather than docking it (which would crush the main field).
    if (isSidebarAutoCollapsed) {
      setIsSidebarOverlayOpen((open) => !open)
      return
    }
    setIsSidebarCollapsedByUser((current) => !current)
  }

  // Add a right-bar tab (or focus the matching one if it's already open).
  function openRightBarTab(tab: RightBarTarget, matchKey: string): void {
    const existing = rightBarTabs.find((candidate) =>
      (candidate.kind === 'url' ? candidate.url : candidate.path) === matchKey
    )
    if (existing) {
      setActiveRightBarTabId(existing.id)
    } else {
      const id = crypto.randomUUID()
      setRightBarTabs((tabs) => [...tabs, { ...tab, id }])
      setActiveRightBarTabId(id)
    }
    setIsRightBarOpen(true)
    setIsSidebarOverlayOpen(false)
  }

  function openFileInRightBar(sessionId: string, path: string, name: string, turnId: string): void {
    openRightBarTab({ sessionId, kind: 'file', path, name, turnId }, path)
  }

  function openUrlInRightBar(sessionId: string, url: string): void {
    openRightBarTab({ sessionId, kind: 'url', url, name: url.replace(/^https?:\/\//, '') }, url)
  }

  function activateRightBarTab(id: string): void {
    setActiveRightBarTabId(id)
    // The previously-selected tab's webview unmounts (killed); focus resets with it.
    setFocusedWebviewTabId(null)
  }

  function closeRightBarTab(id: string): void {
    const index = rightBarTabs.findIndex((tab) => tab.id === id)
    const next = rightBarTabs.filter((tab) => tab.id !== id)
    setRightBarTabs(next)
    if (next.length === 0) {
      setActiveRightBarTabId(null)
      setIsRightBarOpen(false)
    } else if (activeRightBarTabId === id) {
      setActiveRightBarTabId((next[index] ?? next[index - 1] ?? next[0]).id)
    }
    setFocusedWebviewTabId((current) => (current === id ? null : current))
  }

  // Drag the right pane's left edge. Docked: capped so the session panes keep their
  // min width. Overlay: it floats over the panes, so it can grow to the full window.
  function startRightBarResize(event: MouseEvent<HTMLDivElement>): void {
    event.preventDefault()
    const maxWidth = rightBarIsOverlay
      ? appWindowWidth
      : Math.max(MIN_RIGHT_BAR_WIDTH, appWindowWidth - SESSION_WINDOW_MIN_WIDTH)
    const onMove = (move: globalThis.MouseEvent): void => {
      setRightBarWidth(Math.min(Math.max(appWindowWidth - move.clientX, MIN_RIGHT_BAR_WIDTH), maxWidth))
    }
    const onUp = (): void => {
      document.removeEventListener('mousemove', onMove)
      document.removeEventListener('mouseup', onUp)
      setResizingAxis(null)
    }
    document.addEventListener('mousemove', onMove)
    document.addEventListener('mouseup', onUp)
    setResizingAxis('col')
  }

  // Drag the terminal panel's top edge, capped so the session content keeps at least
  // one pane's min height above it.
  function startTerminalResize(event: MouseEvent<HTMLDivElement>): void {
    event.preventDefault()
    const available = (mainPageHeight || window.innerHeight) - SESSION_HEADER_HEIGHT - SESSION_WINDOW_MIN_HEIGHT
    const maxHeight = Math.max(MIN_TERMINAL_HEIGHT, available)
    const onMove = (move: globalThis.MouseEvent): void => {
      setTerminalHeight(Math.min(Math.max(window.innerHeight - move.clientY, MIN_TERMINAL_HEIGHT), maxHeight))
    }
    const onUp = (): void => {
      document.removeEventListener('mousemove', onMove)
      document.removeEventListener('mouseup', onUp)
      setResizingAxis(null)
    }
    document.addEventListener('mousemove', onMove)
    document.addEventListener('mouseup', onUp)
    setResizingAxis('row')
  }

  function toggleRightBar(): void {
    setIsRightBarOpen((open) => {
      if (!open) setIsSidebarOverlayOpen(false) // opening: fold a left overlay
      return !open
    })
  }

  // transcribe=true finishes the recording and transcribes it; false discards it.
  function stopVoiceInput(transcribe: boolean): void {
    if (transcribe) transcriberRef.current?.stop()
    else transcriberRef.current?.cancel()
    transcriberRef.current = null
    setIsRecording(false)
  }

  async function toggleVoiceInput(): Promise<void> {
    if (isRecording) {
      stopVoiceInput(true) // clicking the mic again ends + transcribes the clip
      return
    }
    const bridge = window.adame
    if (!bridge) {
      setComposerError('Voice input is available in the app window.')
      return
    }
    const apiKey = await bridge.credentials.getOpenAiKey()
    if (!apiKey) {
      setComposerError('Add an OpenAI API key in Settings to use voice input.')
      return
    }
    setComposerError(null)
    setIsRecording(true)
    try {
      transcriberRef.current = await startVoiceCapture({
        apiKey,
        // Append the transcript to whatever's in the composer (you then hit send).
        onTranscript: (text) => setPrompt((current) => (current.trim() ? `${current.trimEnd()} ${text}` : text)),
        onError: (message) => {
          setComposerError(message)
          stopVoiceInput(false)
        }
      })
    } catch {
      setComposerError('Could not start voice input.')
      setIsRecording(false)
    }
  }

  function toggleProjectGroup(workspacePath: string): void {
    setCollapsedProjectPaths((current) => {
      const next = new Set(current)
      if (next.has(workspacePath)) {
        next.delete(workspacePath)
      } else {
        next.add(workspacePath)
      }
      return next
    })
  }

  function handleSidebarToggleKeyDown(event: KeyboardEvent<HTMLButtonElement>): void {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      toggleSidebar()
    }
  }

  // View-mode transitions, derived from the current view + selected pane. The grid
  // is 2 columns: mode 2 is one row [0,1]; mode 4 is two rows [0,1] / [2,3].
  //  • → 1: show the selected pane's session (rule 1).
  //  • 2 → 4: keep the two on top, reveal the remembered other two beneath (rule 2).
  //  • 4 → 2: show the row that holds the selected pane (rule 3).
  //  • 1 → multi: the viewed session becomes the first pane.
  function setSessionViewMode(mode: SessionViewMode): void {
    if (mode !== 1 && !isMultiSessionViewAvailable) {
      return
    }
    if (mode === sessionViewMode) {
      return
    }
    clearComposerExit()
    const fromMode = sessionViewMode
    const fromSelected = selectedPaneIndex

    setSessionSlotsByMode((current) => planSlots(current, fromMode, mode, fromSelected))

    setSelectedPaneByMode((current) => {
      if (mode === 1) {
        return { ...current, 1: 0 }
      }
      if (mode === 2) {
        // 4 → 2 keeps the selected pane within its row; otherwise the carried one is first.
        return { ...current, 2: fromMode === 4 ? fromSelected % 2 : 0 }
      }
      // mode === 4: 2 → 4 keeps the selected top-row index; 1 → 4 selects the first pane.
      return { ...current, 4: fromMode === 2 ? fromSelected : 0 }
    })

    setRequestedSessionViewMode(mode)
  }

  function replaceSessionSlot(mode: SessionViewMode, paneIndex: number, sessionId: string | null): void {
    setSessionSlotsByMode((current) => {
      const slots = [...current[mode]]
      slots[paneIndex] = sessionId
      return { ...current, [mode]: slots }
    })
  }

  function selectPane(paneIndex: number): void {
    if (paneIndex !== selectedPaneIndex) {
      scheduleComposerExit(selectedPaneIndex)
    }
    setSelectedPaneByMode((current) => ({ ...current, [sessionViewMode]: paneIndex }))
  }

  // Collapse multi-view to single view, showing the given pane's session.
  function focusPaneAsSingle(paneIndex: number): void {
    if (sessionViewMode === 1) {
      return
    }
    const sessionId = visibleSessionSlots[paneIndex] ?? null
    clearComposerExit()
    setSessionSlotsByMode((current) => ({ ...current, 1: [sessionId] }))
    setSelectedPaneByMode((current) => ({ ...current, 1: 0 }))
    setRequestedSessionViewMode(1)
    setSingleViewEntering(true)
    window.setTimeout(() => setSingleViewEntering(false), 320)
  }

  // Double-click on blank space inside the chat thread → single view for that
  // session. "Blank" includes the empty areas inside a .chat-message row (around
  // the bubble); it excludes actual content (bubbles, galleries, pills) and
  // anything outside the thread (header, composer).
  function handlePaneBackgroundDoubleClick(paneIndex: number, event: MouseEvent<HTMLElement>): void {
    if (sessionViewMode === 1) {
      return
    }
    const target = event.target as HTMLElement | null
    if (!target || !target.closest('.chat-thread') || target.closest(PANE_CONTENT_SELECTOR)) {
      return
    }
    // The assistant message content is full-width, so double-clicking its empty areas
    // should still expand. Only bail if the double-click actually hit text (a word got
    // selected); double-clicking blank space selects nothing.
    if (target.closest('.assistant-message-content')) {
      const selection = window.getSelection()
      if (selection && !selection.isCollapsed && selection.toString().trim()) {
        return
      }
    }
    focusPaneAsSingle(paneIndex)
  }

  function scheduleComposerExit(paneIndex: number): void {
    if (composerExitTimerRef.current !== null) {
      window.clearTimeout(composerExitTimerRef.current)
    }

    const token = window.performance.now()
    setExitingComposerPane({ paneIndex, token })
    composerExitTimerRef.current = window.setTimeout(() => {
      setExitingComposerPane((current) => (current?.token === token ? null : current))
      composerExitTimerRef.current = null
    }, COMPOSER_EXIT_ANIMATION_MS)
  }

  function clearComposerExit(): void {
    if (composerExitTimerRef.current !== null) {
      window.clearTimeout(composerExitTimerRef.current)
      composerExitTimerRef.current = null
    }
    setExitingComposerPane(null)
  }

  function selectSession(sessionId: string): void {
    setIsConfigureOpen(false)
    setIsSidebarOverlayOpen(false)
    const existingIndex = visibleSessionSlots.indexOf(sessionId)
    if (existingIndex !== -1) {
      selectPane(existingIndex)
      return
    }

    const emptyIndex = visibleSessionSlots.findIndex((slot) => slot === null)
    const targetIndex =
      visibleSessionSlots[selectedPaneIndex] === null ? selectedPaneIndex : emptyIndex === -1 ? selectedPaneIndex : emptyIndex
    if (targetIndex !== selectedPaneIndex) {
      scheduleComposerExit(selectedPaneIndex)
    }
    replaceSessionSlot(sessionViewMode, targetIndex, sessionId)
    setSelectedPaneByMode((current) => ({ ...current, [sessionViewMode]: targetIndex }))
  }

  function getSidebarSessionId(sessionId: string): string {
    return getSidebarRepresentativeSessionId(
      sessionId,
      (candidateId) => sessionsById.get(candidateId) ?? sessionTranscripts[candidateId]?.session ?? null
    )
  }

  function selectSidebarSession(sidebarSessionId: string): void {
    setIsConfigureOpen(false)
    setIsSidebarOverlayOpen(false)
    const existingIndex = visibleSessionSlots.findIndex(
      (sessionId) => sessionId !== null && getSidebarSessionId(sessionId) === sidebarSessionId
    )
    if (existingIndex !== -1) {
      selectPane(existingIndex)
      return
    }
    selectSession(sidebarSessionId)
  }

  function getVersionFamilySessionIds(sessionId: string): string[] {
    const session = sessionsById.get(sessionId) ?? sessionTranscripts[sessionId]?.session
    const anchorId = session?.parentSessionId ?? sessionId
    const ids = new Set<string>([anchorId, sessionId])
    for (const candidate of completedSessions) {
      if (candidate.parentSessionId === anchorId || candidate.parentSessionId === sessionId) {
        ids.add(candidate.id)
      }
    }
    return [...ids].filter((id) => sessionsById.has(id) || id === sessionId)
  }

  function switchSessionVersion(currentSessionId: string, nextSessionId: string): void {
    if (currentSessionId === nextSessionId) {
      return
    }
    setIsConfigureOpen(false)
    setIsSidebarOverlayOpen(false)
    const paneIndex = visibleSessionSlots.indexOf(currentSessionId)
    if (paneIndex === -1) {
      selectSession(nextSessionId)
      return
    }
    if (paneIndex !== selectedPaneIndex) {
      scheduleComposerExit(selectedPaneIndex)
    }
    replaceSessionSlot(sessionViewMode, paneIndex, nextSessionId)
    setSelectedPaneByMode((current) => ({ ...current, [sessionViewMode]: paneIndex }))
    void loadSessionIntoState(nextSessionId)
  }

  function userMessageTextsForSession(sessionId: string): string[] {
    return (sessionTranscripts[sessionId]?.messages ?? [])
      .filter((message) => message.role === 'user')
      .map((message) => parseUserMessageContent(message.content).text)
  }

  function getUserMessageVersionNavigation(sessionId: string, message: RenderMessage): UserMessageVersionNavigation | null {
    if (message.pending || message.userOrdinal == null) {
      return null
    }
    const familyIds = getVersionFamilySessionIds(sessionId)
    if (familyIds.length < 2) {
      return null
    }
    const ordinal = message.userOrdinal
    const currentTexts = userMessageTextsForSession(sessionId)
    if (currentTexts[ordinal] == null) {
      return null
    }
    const candidates = familyIds.filter((candidateId) => {
      const texts = userMessageTextsForSession(candidateId)
      if (texts[ordinal] == null) {
        return false
      }
      for (let index = 0; index < ordinal; index += 1) {
        if (texts[index] !== currentTexts[index]) {
          return false
        }
      }
      return true
    })
    if (candidates.length < 2 || !candidates.includes(sessionId)) {
      return null
    }
    const distinctTextsAtTurn = new Set(candidates.map((candidateId) => userMessageTextsForSession(candidateId)[ordinal]))
    if (distinctTextsAtTurn.size < 2) {
      return null
    }
    candidates.sort((a, b) => {
      const left = sessionsById.get(a) ?? sessionTranscripts[a]?.session
      const right = sessionsById.get(b) ?? sessionTranscripts[b]?.session
      return (left?.createdAt ?? 0) - (right?.createdAt ?? 0)
    })
    return { sessionIds: candidates, currentIndex: candidates.indexOf(sessionId) }
  }

  async function copyUserMessageText(text: string): Promise<void> {
    try {
      await navigator.clipboard.writeText(text)
    } catch {
      const textarea = document.createElement('textarea')
      textarea.value = text
      textarea.style.position = 'fixed'
      textarea.style.left = '-9999px'
      document.body.appendChild(textarea)
      textarea.select()
      document.execCommand('copy')
      textarea.remove()
    }
  }

  function changeUserMessage(sessionId: string, message: RenderMessage, text: string): void {
    const transcript = sessionTranscripts[sessionId]
    if (!transcript?.session || message.numericId == null) {
      setComposerError('Changing a message is available after the session is loaded in the Electron app window.')
      return
    }

    const messageIndex = transcript.messages.findIndex((candidate) => candidate.id === message.numericId)
    if (messageIndex === -1) {
      setComposerError('Could not find that message in the loaded session.')
      return
    }
    const previousMessage = messageIndex > 0 ? transcript.messages[messageIndex - 1] : null
    const draftBeforeEdit =
      activeComposerKey === sessionId ? { text: prompt, attachments } : draftsByComposer[sessionId] ?? { text: '', attachments: [] }
    setEditingUserMessages((current) => ({
      ...current,
      [sessionId]: {
        messageId: message.numericId as number,
        previousMessageId: previousMessage?.id ?? null,
        draftBeforeEdit
      }
    }))
    setDraftsByComposer((current) => ({
      ...current,
      [sessionId]: { text, attachments: [] }
    }))
    const paneIndex = visibleSessionSlots.indexOf(sessionId)
    if (paneIndex !== -1 && paneIndex !== selectedPaneIndex) {
      scheduleComposerExit(selectedPaneIndex)
      setSelectedPaneByMode((current) => ({ ...current, [sessionViewMode]: paneIndex }))
    }
    if (activeComposerKey === sessionId) {
      setPrompt(text)
      setAttachments([])
    }
    setComposerError(null)
  }

  function cancelUserMessageEdit(sessionId: string): void {
    const edit = editingUserMessages[sessionId]
    if (!edit) {
      return
    }
    setEditingUserMessages((current) => removeRecordKey(current, sessionId))
    setDraftsByComposer((current) => ({
      ...current,
      [sessionId]: edit.draftBeforeEdit
    }))
    if (activeComposerKey === sessionId) {
      setPrompt(edit.draftBeforeEdit.text)
      setAttachments(edit.draftBeforeEdit.attachments)
    }
    setComposerError(null)
  }

  async function prepareEditedSendSession(
    bridge: NonNullable<typeof window.adame>,
    sourceSessionId: string,
    edit: PendingUserMessageEdit,
    message: string
  ): Promise<string> {
    const transcript = sessionTranscripts[sourceSessionId]
    if (!transcript?.session) {
      throw new Error('Changing a message is available after the session is loaded in the Electron app window.')
    }

    const title = `Change: ${firstLine(message).slice(0, 80) || 'message'}`
    if (edit.previousMessageId != null) {
      const loaded = await bridge.sessions.branch(sourceSessionId, title, edit.previousMessageId)
      const branchSession = loaded.session
      const branchedAt = Date.now() / 1000
      setSessionTranscripts((current) => {
        const sourceTranscript = current[sourceSessionId]
        return {
          ...current,
          ...(sourceTranscript?.session
            ? {
                [sourceSessionId]: {
                  ...sourceTranscript,
                  session: { ...sourceTranscript.session, endReason: 'branched', branchedAt }
                }
              }
            : {}),
          [branchSession.id]: { session: loaded.session, messages: loaded.messages, loading: false, error: null }
        }
      })
      setSessions((current) =>
        current.map((session) =>
          session.id === sourceSessionId
            ? { ...session, endReason: 'branched', branchedAt, updatedAt: Math.max(session.updatedAt, branchedAt) }
            : session
        )
      )
      setRunsBySession((current) => mergePersistedRuns(current, branchSession.id, loaded.runGraphs ?? []))
      setOutputFilesByTurn((current) => ({ ...current, [branchSession.id]: groupOutputFiles(loaded.outputFiles ?? []) }))
      return branchSession.id
    }

    const freshSession = await bridge.sessions.create(transcript.session.workspacePath)
    setSessionTranscripts((current) => ({
      ...current,
      [freshSession.id]: { session: freshSession, messages: [], loading: false, error: null }
    }))
    return freshSession.id
  }

  function openSessionContextMenu(sessionId: string, event: MouseEvent<HTMLButtonElement>): void {
    event.preventDefault()
    event.stopPropagation()
    const menuWidth = 168
    const menuHeight = 124
    setSessionContextMenu({
      sessionId,
      x: Math.min(event.clientX, Math.max(8, window.innerWidth - menuWidth - 8)),
      y: Math.min(event.clientY, Math.max(8, window.innerHeight - menuHeight - 8))
    })
  }

  function openImageContextMenu(path: string, event: MouseEvent<HTMLElement>): void {
    event.preventDefault()
    event.stopPropagation()
    const menuWidth = 168
    const menuHeight = 88
    setImageContextMenu({
      path,
      x: Math.min(event.clientX, Math.max(8, window.innerWidth - menuWidth - 8)),
      y: Math.min(event.clientY, Math.max(8, window.innerHeight - menuHeight - 8))
    })
  }

  function removeSessionFromAllSlots(sessionId: string): void {
    setSessionSlotsByMode((current) => ({
      1: current[1].map((slot) => (slot === sessionId ? null : slot)),
      2: current[2].map((slot) => (slot === sessionId ? null : slot)),
      4: current[4].map((slot) => (slot === sessionId ? null : slot))
    }))
  }

  async function togglePinnedSession(sessionId: string): Promise<void> {
    const session = sessions.find((candidate) => candidate.id === sessionId)
    const pinned = !session?.pinnedAt
    setSessionContextMenu(null)

    if (isDevDummySessionId(sessionId)) {
      setSessions((current) =>
        current.map((candidate) =>
          candidate.id === sessionId ? { ...candidate, pinnedAt: pinned ? Date.now() / 1000 : null } : candidate
        )
      )
      return
    }

    const bridge = window.adame
    if (!bridge) {
      return
    }
    try {
      await bridge.sessions.setPinned(sessionId, pinned)
      await refreshSessions()
    } catch (error) {
      setComposerError(error instanceof Error ? error.message : 'Failed to update session.')
    }
  }

  function startRenamingSession(sessionId: string): void {
    const session = sessions.find((candidate) => candidate.id === sessionId)
    setSessionContextMenu(null)
    setRenameError(null)
    setRenameSession({ sessionId, title: session?.title ?? '' })
  }

  // Inline sidebar rename: commit the typed title (Enter or blur). Empty/unchanged is a
  // no-op; the input is uncontrolled so typing never re-renders and steals focus.
  async function commitInlineRename(sessionId: string, rawTitle: string): Promise<void> {
    setEditingSessionId((current) => (current === sessionId ? null : current))
    const title = rawTitle.trim()
    const session = sessions.find((candidate) => candidate.id === sessionId)
    if (!title || title === (session?.title ?? '')) {
      return
    }
    if (isDevDummySessionId(sessionId)) {
      setSessions((current) =>
        current.map((item) => (item.id === sessionId ? { ...item, title, updatedAt: Date.now() / 1000 } : item))
      )
      return
    }
    const bridge = window.adame
    if (!bridge) {
      return
    }
    try {
      const updated = await bridge.sessions.rename(sessionId, title)
      setSessionTranscripts((current) => {
        const transcript = current[sessionId]
        if (!transcript) {
          return current
        }
        return { ...current, [sessionId]: { ...transcript, session: updated } }
      })
      await refreshSessions()
    } catch (error) {
      setComposerError(error instanceof Error ? error.message : 'Failed to rename session.')
    }
  }

  async function submitSessionRename(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault()
    if (!renameSession) {
      return
    }

    const title = renameSession.title.trim()
    if (!title) {
      setRenameError('Name is required.')
      return
    }

    const sessionId = renameSession.sessionId
    setRenameError(null)

    if (isDevDummySessionId(sessionId)) {
      setSessions((current) =>
        current.map((session) => (session.id === sessionId ? { ...session, title, updatedAt: Date.now() / 1000 } : session))
      )
      setRenameSession(null)
      return
    }

    const bridge = window.adame
    if (!bridge) {
      setRenameError('Renaming is available in the Electron app window.')
      return
    }

    try {
      const updated = await bridge.sessions.rename(sessionId, title)
      setSessionTranscripts((current) => {
        const transcript = current[sessionId]
        if (!transcript) {
          return current
        }
        return {
          ...current,
          [sessionId]: {
            ...transcript,
            session: updated
          }
        }
      })
      setRenameSession(null)
      await refreshSessions()
    } catch (error) {
      setRenameError(error instanceof Error ? error.message : 'Failed to rename session.')
    }
  }

  async function deleteSession(sessionId: string): Promise<void> {
    setSessionContextMenu(null)
    removeSessionFromAllSlots(sessionId)
    setSessionTranscripts((current) => removeRecordKey(current, sessionId))
    setPendingUserMessages((current) => removeRecordKey(current, sessionId))
    setAssistantDrafts((current) => removeRecordKey(current, sessionId))
    setChatErrors((current) => removeRecordKey(current, sessionId))
    setRunsBySession((current) => removeRecordKey(current, sessionId))
    // Drop it from the list immediately so a stuck/odd session always disappears
    // from the bar — even if the backend delete is slow or errors.
    setSessions((current) => current.filter((session) => session.id !== sessionId))

    if (isDevDummySessionId(sessionId)) {
      return
    }

    const bridge = window.adame
    if (!bridge) {
      return
    }
    try {
      await bridge.sessions.delete(sessionId)
      await refreshSessions()
    } catch (error) {
      setComposerError(error instanceof Error ? error.message : 'Failed to delete session.')
      await refreshSessions()
    }
  }

  function handleSessionPaneDragStart(paneIndex: number, event: DragEvent<HTMLElement>): void {
    setDraggedPaneIndex(paneIndex)
    event.dataTransfer.effectAllowed = 'move'
    event.dataTransfer.setData('application/x-adame-session-pane-index', String(paneIndex))
    // Drag the whole session window, not just the chip: use the pane as the drag
    // image, grabbed under the cursor. The source pane dims (.dragging) so it reads
    // as the session being lifted out and moved.
    const pane = paneRefs.current[paneIndex]
    if (pane) {
      const rect = pane.getBoundingClientRect()
      // Round the pane only for the drag-image snapshot, then revert so the in-grid
      // pane stays square. The captured ghost keeps the rounded corners.
      pane.classList.add('drag-ghost')
      void pane.offsetWidth // force a reflow so the snapshot includes the radius
      try {
        event.dataTransfer.setDragImage(pane, event.clientX - rect.left, event.clientY - rect.top)
      } catch {
        /* setDragImage can throw in rare cases; the move still works without it */
      }
      window.setTimeout(() => pane.classList.remove('drag-ghost'), 0)
    }
  }

  function handleSessionPaneDragOver(event: DragEvent<HTMLElement>): void {
    event.preventDefault()
    event.dataTransfer.dropEffect = 'move'
  }

  function handleSessionPaneDrop(targetIndex: number, event: DragEvent<HTMLElement>): void {
    event.preventDefault()
    const sourceIndexText = event.dataTransfer.getData('application/x-adame-session-pane-index')
    const sourceIndex = sourceIndexText ? Number(sourceIndexText) : draggedPaneIndex
    setDraggedPaneIndex(null)

    if (
      sourceIndex === null ||
      Number.isNaN(sourceIndex) ||
      sourceIndex < 0 ||
      sourceIndex >= sessionViewMode ||
      sourceIndex === targetIndex
    ) {
      return
    }

    const sourceRect = paneRefs.current[sourceIndex]?.getBoundingClientRect()
    const targetRect = paneRefs.current[targetIndex]?.getBoundingClientRect()
    setSessionSlotsByMode((current) => {
      const slots = [...current[sessionViewMode]]
      const sourceSlot = slots[sourceIndex]
      slots[sourceIndex] = slots[targetIndex]
      slots[targetIndex] = sourceSlot
      return { ...current, [sessionViewMode]: slots }
    })
    setSelectedPaneByMode((current) => {
      const selectedIndex = current[sessionViewMode] ?? 0
      const nextSelectedIndex =
        selectedIndex === sourceIndex ? targetIndex : selectedIndex === targetIndex ? sourceIndex : selectedIndex
      return { ...current, [sessionViewMode]: nextSelectedIndex }
    })
    if (sourceRect && targetRect) {
      animateSessionPaneSwap(sourceIndex, targetIndex, sourceRect, targetRect)
    }
  }

  function animateSessionPaneSwap(
    sourceIndex: number,
    targetIndex: number,
    sourceRect: DOMRect,
    targetRect: DOMRect
  ): void {
    window.requestAnimationFrame(() => {
      const sourcePane = paneRefs.current[sourceIndex]
      const targetPane = paneRefs.current[targetIndex]
      if (!sourcePane || !targetPane) {
        return
      }

      primePaneSwap(sourcePane, targetRect.left - sourceRect.left, targetRect.top - sourceRect.top)
      primePaneSwap(targetPane, sourceRect.left - targetRect.left, sourceRect.top - targetRect.top)

      window.requestAnimationFrame(() => {
        releasePaneSwap(sourcePane)
        releasePaneSwap(targetPane)
      })
    })
  }

  function primePaneSwap(element: HTMLElement, translateX: number, translateY: number): void {
    element.classList.add('is-swapping')
    element.style.transition = 'none'
    element.style.transform = `translate3d(${translateX}px, ${translateY}px, 0) scale(0.985)`
    element.style.zIndex = '3'
  }

  function releasePaneSwap(element: HTMLElement): void {
    element.style.transition = 'transform 320ms cubic-bezier(0.16, 1, 0.3, 1), box-shadow 320ms ease'
    element.style.transform = 'translate3d(0, 0, 0) scale(1)'
    window.setTimeout(() => {
      element.classList.remove('is-swapping')
      element.style.removeProperty('transition')
      element.style.removeProperty('transform')
      element.style.removeProperty('z-index')
    }, 340)
  }

  async function chooseWorkspace(): Promise<void> {
    const bridge = window.adame
    if (!bridge) {
      setComposerError('Workspace selection is available in the Electron app window.')
      return
    }
    setComposerError(null)
    setWorkspaceSearch('')
    setIsWorkspacePickerOpen((current) => !current)
    try {
      applyWorkspaceList(await bridge.workspace.list())
    } catch (error) {
      setComposerError(error instanceof Error ? error.message : 'Failed to load workspaces.')
    }
  }

  async function addWorkspace(): Promise<void> {
    const bridge = window.adame
    if (!bridge) {
      setComposerError('Workspace selection is available in the Electron app window.')
      return
    }
    setComposerError(null)
    try {
      applyWorkspaceList(await bridge.workspace.add())
      setIsWorkspacePickerOpen(false)
      setWorkspaceSearch('')
    } catch (error) {
      setComposerError(error instanceof Error ? error.message : 'Failed to add workspace.')
    }
  }

  async function selectWorkspacePath(workspacePath: string): Promise<void> {
    const bridge = window.adame
    if (!bridge) {
      setComposerError('Workspace selection is available in the Electron app window.')
      return
    }
    setComposerError(null)
    try {
      applyWorkspaceList(await bridge.workspace.select(workspacePath))
      setIsWorkspacePickerOpen(false)
      setWorkspaceSearch('')
    } catch (error) {
      setComposerError(error instanceof Error ? error.message : 'Failed to select workspace.')
    }
  }

  async function clearWorkspace(): Promise<void> {
    const bridge = window.adame
    if (!bridge) {
      setComposerError('Workspace selection is available in the Electron app window.')
      return
    }
    setComposerError(null)
    try {
      applyWorkspaceList(await bridge.workspace.clear())
      setIsWorkspacePickerOpen(false)
      setWorkspaceSearch('')
    } catch (error) {
      setComposerError(error instanceof Error ? error.message : 'Failed to clear workspace.')
    }
  }

  async function removeCurrentWorkspace(): Promise<void> {
    const bridge = window.adame
    if (!bridge || !workspace.path) {
      return
    }
    setComposerError(null)
    try {
      applyWorkspaceList(await bridge.workspace.remove(workspace.path))
      setIsWorkspacePickerOpen(false)
      setWorkspaceSearch('')
    } catch (error) {
      setComposerError(error instanceof Error ? error.message : 'Failed to remove workspace authorization.')
    }
  }

  // Opens an in-app terminal tab rooted at the session's workspace directory and
  // slides up the terminal panel (no external Terminal.app).
  async function openSessionTerminal(cwd: string | null): Promise<void> {
    const bridge = window.adame
    if (!bridge) {
      setComposerError('Terminal is available in the Electron app window.')
      return
    }
    try {
      const id = await bridge.pty.create(cwd || '', 80, 24)
      setTerminals((current) => [...current, { id, cwd: cwd || '~' }])
      setActiveTerminalId(id)
    } catch (error) {
      setComposerError(error instanceof Error ? error.message : 'Failed to open terminal.')
    }
  }

  function closeTerminal(id: string): void {
    const remaining = terminals.filter((terminal) => terminal.id !== id)
    // Closing the last tab tears down the whole panel (with the slide-down).
    if (remaining.length === 0) {
      closeTerminalPanel()
      return
    }
    void window.adame?.pty.kill(id)
    setTerminals(remaining)
    setActiveTerminalId((active) => (active === id ? remaining[remaining.length - 1].id : active))
  }

  // Slide the panel down, then kill the ptys / unmount once the animation has run.
  function closeTerminalPanel(): void {
    if (isTerminalPanelClosing) {
      return
    }
    const ids = terminals.map((terminal) => terminal.id)
    setIsTerminalPanelClosing(true)
    window.setTimeout(() => {
      for (const id of ids) {
        void window.adame?.pty.kill(id)
      }
      setTerminals([])
      setActiveTerminalId(null)
      setIsTerminalPanelClosing(false)
    }, TERMINAL_PANEL_EXIT_MS)
  }

  async function setExecutionAuthMode(mode: ExecutionAuthMode): Promise<void> {
    setIsExecutionAuthMenuOpen(false)
    const bridge = window.adame
    if (!bridge) {
      setExecutionAuthModeState(mode)
      setComposerError('Execution authorization mode is saved in the Electron app window.')
      return
    }

    setComposerError(null)
    try {
      const result = await bridge.executionAuth.setMode(mode)
      setExecutionAuthModeState(result.mode)
    } catch (error) {
      setComposerError(error instanceof Error ? error.message : 'Failed to save execution authorization mode.')
    }
  }

  async function uploadPendingFiles(files: PendingAttachmentFile[]): Promise<void> {
    if (files.length === 0) {
      return
    }
    if (attachments.length + files.length > MAX_ATTACHMENTS_PER_MESSAGE) {
      setComposerError(ATTACHMENT_LIMIT_ERROR)
      return
    }

    const bridge = window.adame
    if (!bridge) {
      setComposerError('File attachments are available in the Electron app window.')
      return
    }

    setComposerError(null)
    setIsUploadingAttachment(true)
    try {
      const uploaded: UploadedAttachment[] = []
      for (const pendingFile of files) {
        const localPath = bridge.attachments.getLocalPath(pendingFile.file)
        const base64 = localPath ? undefined : await readFileAsBase64(pendingFile.file)
        const result = await bridge.attachments.upload({
          name: pendingFile.name,
          mimeType: pendingFile.file.type || 'application/octet-stream',
          size: pendingFile.file.size,
          ...(localPath ? { path: localPath } : { base64 })
        })
        uploaded.push(result.attachment)
      }
      setAttachments((current) => [...current, ...uploaded])
    } catch (error) {
      setComposerError(attachmentErrorMessage(error))
    } finally {
      setIsUploadingAttachment(false)
    }
  }

  function removeAttachment(attachmentId: string): void {
    setAttachments((current) => current.filter((attachment) => attachment.id !== attachmentId))
  }

  function handleAttachmentInput(event: ChangeEvent<HTMLInputElement>): void {
    const selectedFiles = Array.from(event.currentTarget.files ?? []).map(fileToPendingAttachment)
    uploadPendingFiles(selectedFiles)
    event.currentTarget.value = ''
  }

  function handleComposerDragOver(event: DragEvent<HTMLDivElement>): void {
    if (!Array.from(event.dataTransfer.types).includes('Files')) {
      return
    }
    event.preventDefault()
    event.dataTransfer.dropEffect = 'copy'
    setIsDragOverComposer(true)
  }

  function handleComposerDragLeave(event: DragEvent<HTMLDivElement>): void {
    if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
      setIsDragOverComposer(false)
    }
  }

  async function handleComposerDrop(event: DragEvent<HTMLDivElement>): Promise<void> {
    event.preventDefault()
    const dataTransfer = event.dataTransfer
    setIsDragOverComposer(false)
    setComposerError(null)
    try {
      const files = await collectDroppedAttachmentFiles(dataTransfer, MAX_ATTACHMENTS_PER_MESSAGE - attachments.length)
      await uploadPendingFiles(files)
    } catch (error) {
      setComposerError(attachmentErrorMessage(error))
    }
  }

  function openQueueImage(path: string): void {
    setQueueImagePath(path)
    setQueueImageDataUrl(null)
    window.adame?.artifacts
      .read(path)
      .then((result) => setQueueImageDataUrl(result.dataUrl))
      .catch(() => setQueueImageDataUrl(null))
  }

  function closeQueueImage(): void {
    setQueueImagePath(null)
    setQueueImageDataUrl(null)
    queueOverlayRef.current = null
  }

  // Re-upload an existing generated image as a fresh attachment so the backend
  // receives it exactly like a user-attached file.
  async function uploadArtifactAsAttachment(path: string): Promise<UploadedAttachment> {
    const bridge = window.adame
    if (!bridge) {
      throw new Error('Attachments are available in the Electron app window.')
    }
    const read = await bridge.artifacts.read(path)
    const base64 = read.dataUrl.includes(',') ? read.dataUrl.slice(read.dataUrl.indexOf(',') + 1) : read.dataUrl
    const name = path.split('/').pop() || 'image.png'
    // Exact decoded byte count: base64 expands 3 bytes -> 4 chars, minus trailing '=' padding.
    const padding = base64.endsWith('==') ? 2 : base64.endsWith('=') ? 1 : 0
    const size = Math.max(0, (base64.length / 4) * 3 - padding)
    const result = await bridge.attachments.upload({ name, mimeType: read.mimeType, size, base64 })
    return result.attachment
  }

  // Upload an in-memory data URL (e.g. the painted mask canvas) as a fresh attachment.
  async function uploadDataUrlAsAttachment(dataUrl: string, name: string): Promise<UploadedAttachment> {
    const bridge = window.adame
    if (!bridge) {
      throw new Error('Attachments are available in the Electron app window.')
    }
    const comma = dataUrl.indexOf(',')
    const base64 = comma >= 0 ? dataUrl.slice(comma + 1) : dataUrl
    const mimeType = /^data:([^;,]+)/.exec(dataUrl)?.[1] ?? 'image/png'
    const padding = base64.endsWith('==') ? 2 : base64.endsWith('=') ? 1 : 0
    const size = Math.max(0, (base64.length / 4) * 3 - padding)
    const result = await bridge.attachments.upload({ name, mimeType, size, base64 })
    return result.attachment
  }

  function markSessionSending(id: string, sending: boolean): void {
    setSendingSessions((current) => {
      if (current.has(id) === sending) return current
      const next = new Set(current)
      if (sending) next.add(id)
      else next.delete(id)
      return next
    })
  }

  function markSessionInterrupting(id: string, interrupting: boolean): void {
    setInterruptingSessions((current) => {
      if (current.has(id) === interrupting) return current
      const next = new Set(current)
      if (interrupting) next.add(id)
      else next.delete(id)
      return next
    })
  }

  async function sendPrompt(): Promise<void> {
    let message = prompt.trim()
    // Block only if THIS (selected) session is already sending — not if some other
    // session happens to be running.
    if (
      (!message && attachments.length === 0 && !queueImagePath) ||
      (selectedSessionId && sendingSessions.has(selectedSessionId)) ||
      isUploadingAttachment
    ) {
      return
    }
    if (isRecording) stopVoiceInput(false)

    // A "reply directly" while the agent is blocked on a clarification answers it
    // instead of starting a new turn.
    const pendingClarification = selectedSessionId
      ? (clarificationsBySession[selectedSessionId] ?? [])[0]
      : undefined
    if (pendingClarification && message) {
      setPrompt('')
      respondToClarification(selectedSessionId as string, pendingClarification.requestId, message, false)
      return
    }

    const bridge = window.adame
    if (!bridge) {
      setComposerError('Sending is available in the Electron app window.')
      return
    }

    setComposerError(null)
    const slashResolved = resolveSkillSlashPrompt(message, skills)
    if (slashResolved.skill) {
      recordRecentSkillCall(slashResolved.skill)
    }
    const targetMode = sessionViewMode
    const targetPaneIndex = selectedPaneIndex
    const targetSessionId = sessionSlotsByMode[targetMode][targetPaneIndex]
    const usableTargetSessionId = targetSessionId && !isDevDummySessionId(targetSessionId) ? targetSessionId : null
    const pendingEdit = usableTargetSessionId ? editingUserMessages[usableTargetSessionId] : undefined
    let outgoingAttachments = attachments
    const queuedPath = queueImagePath
    let activeSendSessionId: string | null = null
    try {
      const sessionId = pendingEdit
        ? await prepareEditedSendSession(bridge, usableTargetSessionId as string, pendingEdit, message)
        : usableTargetSessionId ?? (await bridge.sessions.create(workspace.path)).id
      activeSendSessionId = sessionId
      if (pendingEdit && usableTargetSessionId) {
        replaceSessionSlot(targetMode, targetPaneIndex, sessionId)
        setSelectedPaneByMode((current) => ({ ...current, [targetMode]: targetPaneIndex }))
        setEditingUserMessages((current) => removeRecordKey(current, usableTargetSessionId))
        setDraftsByComposer((current) => ({
          ...current,
          [usableTargetSessionId]: { text: '', attachments: [] },
          [sessionId]: { text: message, attachments: outgoingAttachments }
        }))
        composerKeyRef.current = sessionId
      }
      markSessionSending(sessionId, true)
      // A queued gallery image is uploaded now and attached to this message; the queue
      // path is forced straight to the image-edit API (imageEdit below), not the agent.
      // If the user painted a mask, we send the overlay (original + green marks, named
      // masked-overlay.png) together with the clean original — two plain images.
      if (queuedPath) {
        const queuedAttachment = await uploadArtifactAsAttachment(queuedPath)
        const overlayDataUrl = queueOverlayRef.current
        if (overlayDataUrl) {
          const overlayAttachment = await uploadDataUrlAsAttachment(overlayDataUrl, 'masked-overlay.png')
          outgoingAttachments = [overlayAttachment, queuedAttachment, ...outgoingAttachments]
        } else {
          outgoingAttachments = [queuedAttachment, ...outgoingAttachments]
        }
        closeQueueImage()
      }
      if (!usableTargetSessionId) {
        replaceSessionSlot(targetMode, targetPaneIndex, sessionId)
        // First query of a new session: show it in the sidebar immediately, titled
        // with the query. The post-reply refresh swaps in the backend auto-title.
        const now = Date.now() / 1000
        const optimisticTitle = (message || (outgoingAttachments.length > 0 ? 'attached files' : 'New session')).slice(0, 120)
        setOptimisticSessions((current) => [
          {
            id: sessionId,
            source: 'adame',
            title: optimisticTitle,
            model: null,
            provider: null,
            workspacePath: workspace.path ?? null,
            parentSessionId: null,
            createdAt: now,
            updatedAt: now,
            branchedAt: null,
            endReason: null,
            pinnedAt: null,
            archivedAt: null,
            messageCount: 1
          },
          ...current.filter((session) => session.id !== sessionId)
        ])
      }
      setPendingUserMessages((current) => ({
        ...current,
        [sessionId]: makeLocalChatMessage(sessionId, 'user', messageWithAttachmentNames(message, outgoingAttachments))
      }))
      setAssistantDrafts((current) => ({ ...current, [sessionId]: '' }))
      setChatErrors((current) => removeRecordKey(current, sessionId))
      setRunsBySession((current) => ({
        ...current,
        [sessionId]: [...(current[sessionId] ?? []), makeLocalRun(sessionId, message || 'attached files')]
      }))
      setPrompt('')
      setAttachments([])

      await bridge.chat.send(sessionId, message, outgoingAttachments, {
        maxMode: isMaxMode,
        imageEdit: Boolean(queuedPath),
        provider: selectedModel.provider,
        model: selectedModel.id
      })
      await loadSessionIntoState(sessionId)
      setPendingUserMessages((current) => removeRecordKey(current, sessionId))
      setAssistantDrafts((current) => removeRecordKey(current, sessionId))
      await refreshSessions()
    } catch (error) {
      const detail = error instanceof Error ? error.message : 'Failed to send message.'
      if (activeSendSessionId) {
        const failedSessionId = activeSendSessionId
        // The runtime kills the backend turn on any chat/prompt failure (e.g. the 180s
        // inactivity watchdog), so the turn is genuinely stopped — report it as cut off
        // by the error rather than leaving it ambiguously "lost".
        setAssistantDrafts((current) => removeRecordKey(current, failedSessionId))
        setChatErrors((current) => ({
          ...current,
          [failedSessionId]: `Stopped — the turn was cut off by an error: ${detail}`
        }))
      } else {
        setComposerError(detail)
      }
      // The turn may still have persisted (e.g. an inactivity timeout while it kept
      // running) — reconcile the sidebar so a real session replaces the optimistic one.
      void refreshSessions()
    } finally {
      if (activeSendSessionId) {
        markSessionSending(activeSendSessionId, false)
        markSessionInterrupting(activeSendSessionId, false)
      }
    }
  }

  function interruptPrompt(): void {
    const target = selectedSessionId
    if (!target || !sendingSessions.has(target)) {
      return
    }
    // Move on immediately: free the composer and clear the running indicator the
    // instant stop is hit. The backend kills + orphans the in-flight turn; whatever
    // it returns later just reconciles the transcript in the background.
    markSessionSending(target, false)
    markSessionInterrupting(target, false)
    void window.adame?.chat.interrupt(target).catch(() => undefined)
  }

  async function saveAccountSettings(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault()
    setSettingsMessage(null)
    setSettingsError(null)
    setAccountSettingsSaved(false)

    if (!accountSettingsDirty) {
      return
    }

    const bridge = window.adame
    if (!bridge) {
      setSettingsError('Saving settings is available in the Electron app window.')
      return
    }

    const openAiKey = apiKeyInput.trim()
    const anthropicKey = anthropicApiKeyInput.trim()
    const deepSeekKey = deepSeekApiKeyInput.trim()
    const localPayload: SaveLocalProviderSettingsInput = {
      baseUrl: localBaseUrlInput.trim() || null,
      model: localModelInput.trim() || null
    }

    // The API key fields now show the persisted values. Only persist keys whose
    // input value changed; deleting a shown key (blanking the field) clears it.
    const openAiKeyChanged = openAiKey !== lastLoadedApiKeyValues.current.openAi
    const anthropicKeyChanged = anthropicKey !== lastLoadedApiKeyValues.current.anthropic
    const deepSeekKeyChanged = deepSeekKey !== lastLoadedApiKeyValues.current.deepSeek

    try {
      const saveTasks: Promise<unknown>[] = [bridge.localProvider.saveSettings(localPayload)]
      if (openAiKeyChanged) {
        saveTasks.push(bridge.credentials.saveOpenAiApiKey(openAiKey))
      }
      if (anthropicKeyChanged) {
        saveTasks.push(bridge.credentials.saveAnthropicApiKey(anthropicKey))
      }
      if (deepSeekKeyChanged) {
        saveTasks.push(bridge.credentials.saveDeepSeekApiKey(deepSeekKey))
      }

      const [settings] = await Promise.all(saveTasks)
      const savedLocalSettings = settings as LocalProviderSettings
      setLocalProviderSettings(savedLocalSettings)
      setLocalBaseUrlInput(savedLocalSettings.baseUrl ?? '')
      setLocalModelInput(savedLocalSettings.model ?? '')
      lastLoadedLocalSettings.current = {
        baseUrl: savedLocalSettings.baseUrl ?? '',
        model: savedLocalSettings.model ?? ''
      }
      lastLoadedApiKeyValues.current = { openAi: openAiKey, anthropic: anthropicKey, deepSeek: deepSeekKey }
      setApiKeyInput(openAiKey)
      setAnthropicApiKeyInput(anthropicKey)
      setDeepSeekApiKeyInput(deepSeekKey)
      await refreshApiKeyStatus()
      await refreshLocalProviderSettings()
      setSettingsMessage('Account settings saved.')
      setAccountSettingsSaved(true)
      if (accountSettingsSavedTimer.current) window.clearTimeout(accountSettingsSavedTimer.current)
      accountSettingsSavedTimer.current = window.setTimeout(() => setAccountSettingsSaved(false), 1600)
    } catch (error) {
      setSettingsError(error instanceof Error ? error.message : 'Failed to save account settings.')
    }
  }

  async function connectOpenAiOAuth(): Promise<void> {
    setSettingsMessage(null)
    setSettingsError(null)
    const bridge = window.adame
    if (!bridge) {
      setSettingsError('Signing in with ChatGPT is available in the Electron app window.')
      return
    }
    setIsConnectingOpenAiOAuth(true)
    try {
      const status = await bridge.credentials.startOpenAiOAuth()
      setOpenAiOAuthStatus(status)
      setSettingsMessage(status.connected ? 'Signed in with ChatGPT.' : 'ChatGPT sign-in did not complete.')
    } catch (error) {
      setSettingsError(error instanceof Error ? error.message : 'Failed to sign in with ChatGPT.')
    } finally {
      setIsConnectingOpenAiOAuth(false)
    }
  }

  async function disconnectOpenAiOAuth(): Promise<void> {
    setSettingsMessage(null)
    setSettingsError(null)
    const bridge = window.adame
    if (!bridge) {
      setSettingsError('Signing out of ChatGPT is available in the Electron app window.')
      return
    }
    try {
      const status = await bridge.credentials.logoutOpenAiOAuth()
      setOpenAiOAuthStatus(status)
      setSettingsMessage('Signed out of ChatGPT.')
    } catch (error) {
      setSettingsError(error instanceof Error ? error.message : 'Failed to sign out of ChatGPT.')
    }
  }

  useEffect(() => {
    refreshSessions()
    refreshWorkspace().catch(() => setWorkspace({ path: null, name: null }))
    refreshExecutionAuthMode().catch(() => setExecutionAuthModeState('autonomous'))
    refreshApiKeyStatus().catch(() => {
      setApiKeyStatus(null)
      setAnthropicApiKeyStatus(null)
      setDeepSeekApiKeyStatus(null)
    })
    refreshLocalProviderSettings().catch(() => setLocalProviderSettings(null))

    // Prime skills at app startup so '/' can open with real suggestions immediately
    // instead of showing a loading state inside the picker.
    const bridge = window.adame
    if (bridge?.skills) {
      setSkillsLoading(true)
      setSkillsError(null)
      bridge.skills
        .list()
        .then((result) => {
          setSkills(Array.isArray(result?.skills) ? result.skills : [])
        })
        .catch((error) => {
          setSkillsError(error instanceof Error ? error.message : 'Failed to load skills')
        })
        .finally(() => setSkillsLoading(false))
    }
  }, [])

  // The mount-time load can fail while the backend is still starting; retry when
  // the user actually opens the Account tab so a configured local provider does
  // not stay invisibly "unconfigured" for the rest of the app run.
  useEffect(() => {
    if (!isSettingsOpen || settingsTab !== 'account') {
      setAccountSettingsSaved(false)
    }
    if (isSettingsOpen && settingsTab === 'account' && !localProviderSettings) {
      refreshLocalProviderSettings().catch(() => undefined)
    }
  }, [isSettingsOpen, settingsTab])

  useEffect(
    () => () => {
      if (accountSettingsSavedTimer.current) window.clearTimeout(accountSettingsSavedTimer.current)
    },
    []
  )

  useEffect(() => {
    for (const sessionId of visibleSessionSlots) {
      if (!sessionId || isDevDummySessionId(sessionId)) {
        continue
      }
      const current = sessionTranscripts[sessionId]
      if (!current || (!current.loading && current.messages.length === 0 && !current.error)) {
        loadSessionIntoState(sessionId)
      }
    }
  }, [visibleSessionIdsKey])

  // Preload immediate parent/child session versions for visible panes so the inline
  // version switcher can appear without forcing the user through the sidebar first.
  useEffect(() => {
    const relatedIds = new Set<string>()
    for (const sessionId of visibleSessionSlots) {
      if (!sessionId || isDevDummySessionId(sessionId)) {
        continue
      }
      for (const relatedId of getVersionFamilySessionIds(sessionId)) {
        if (relatedId !== sessionId && !isDevDummySessionId(relatedId)) {
          relatedIds.add(relatedId)
        }
      }
    }
    for (const relatedId of relatedIds) {
      const current = sessionTranscripts[relatedId]
      if (!current || (!current.loading && current.messages.length === 0 && !current.error)) {
        void loadSessionIntoState(relatedId)
      }
    }
  }, [visibleSessionIdsKey, sessions])

  // Keep the selected-session ref fresh for the chat-event listener, and clear the
  // "unseen" dot only for the SELECTED session (the one the user is actually viewing).
  // A session merely shown in multi-session view is NOT considered seen.
  useEffect(() => {
    selectedSessionIdRef.current = selectedSessionId
    if (!selectedSessionId) {
      return
    }
    setUnseenSessions((current) => {
      if (!current.has(selectedSessionId)) {
        return current
      }
      const next = new Set(current)
      next.delete(selectedSessionId)
      return next
    })
  }, [visibleSessionIdsKey, selectedSessionId])

  // Each session owns its composer: when the active (selected) composer changes,
  // save the outgoing draft and load the incoming session's draft.
  useEffect(() => {
    const previousKey = composerKeyRef.current
    if (previousKey === activeComposerKey) {
      return
    }
    if (previousKey !== null) {
      const text = prompt
      const savedAttachments = attachments
      setDraftsByComposer((drafts) => ({ ...drafts, [previousKey]: { text, attachments: savedAttachments } }))
    }
    const incoming = draftsByComposer[activeComposerKey] ?? { text: '', attachments: [] }
    setPrompt(incoming.text)
    setAttachments(incoming.attachments)
    composerKeyRef.current = activeComposerKey
    // Only react to the active composer changing; prompt/attachments are read live.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeComposerKey])

  // Auto-updater: seed the current status, subscribe to live transitions, and kick
  // a check on mount (main also checks on launch; both update the same pill).
  useEffect(() => {
    const bridge = window.adame
    if (!bridge) {
      return undefined
    }
    const unsubscribe = bridge.updater.onStatus(setUpdateStatus)
    void bridge.updater.getStatus().then(setUpdateStatus)
    void bridge.updater.check()
    return unsubscribe
  }, [])

  useEffect(() => {
    const bridge = window.adame
    if (!bridge) {
      return undefined
    }

    // Coalesce streamed deltas: buffer answer chunks (per session) and reasoning (per
    // turn+node) and flush once per animation frame, so a burst of tokens becomes a
    // single state commit instead of one re-render per token. Reasoning is batched the
    // SAME way as answer text — without it, the model's heavy per-turn reasoning stream
    // (esp. Codex/OAuth) fired a setState per delta and starved the run-graph (pill/leaf)
    // rendering, so leaves appeared in a late burst instead of incrementally.
    const pendingDeltas = new Map<string, string>()
    const pendingReasoning = new Map<string, string>()
    let rafHandle: number | null = null
    const flushDeltas = (): void => {
      rafHandle = null
      if (pendingDeltas.size > 0) {
        const batch = new Map(pendingDeltas)
        pendingDeltas.clear()
        setAssistantDrafts((current) => {
          const next = { ...current }
          for (const [sessionId, delta] of batch) {
            next[sessionId] = `${next[sessionId] ?? ''}${delta}`
          }
          return next
        })
      }
      if (pendingReasoning.size > 0) {
        const batch = new Map(pendingReasoning)
        pendingReasoning.clear()
        setReasoningByTurn((current) => {
          const next = { ...current }
          for (const [key, delta] of batch) {
            const separator = key.indexOf(' ')
            const turnId = key.slice(0, separator)
            const nodeId = key.slice(separator + 1)
            const turn = { ...(next[turnId] ?? {}) }
            turn[nodeId] = `${turn[nodeId] ?? ''}${delta}`
            next[turnId] = turn
          }
          return next
        })
      }
    }
    const scheduleFlush = (): void => {
      if (rafHandle == null) {
        rafHandle = requestAnimationFrame(flushDeltas)
      }
    }

    const unsubscribe = bridge.chat.onEvent((event: ChatEvent) => {
      const update = event.update
      if (update.type === 'agent_message_chunk') {
        pendingDeltas.set(event.sessionId, `${pendingDeltas.get(event.sessionId) ?? ''}${update.delta}`)
        scheduleFlush()
        return
      }
      if (update.type === 'reasoning_delta') {
        const { turnId, nodeId, delta } = update
        if (delta) {
          // Buffer per turn+node and flush on the next frame (same coalescing as answer
          // chunks). turn/node ids never contain a space, so it is a safe key separator.
          const key = `${turnId} ${nodeId}`
          pendingReasoning.set(key, `${pendingReasoning.get(key) ?? ''}${delta}`)
          scheduleFlush()
        }
        return
      }
      if (update.type === 'final') {
        // The full message replaces the draft; drop any buffered deltas for this session.
        pendingDeltas.delete(event.sessionId)
        setAssistantDrafts((current) => ({ ...current, [event.sessionId]: update.message }))
        setChatErrors((current) => removeRecordKey(current, event.sessionId))
        return
      }
      if (update.type === 'error') {
        pendingDeltas.delete(event.sessionId)
        setAssistantDrafts((current) => removeRecordKey(current, event.sessionId))
        setChatErrors((current) => ({ ...current, [event.sessionId]: update.message }))
        return
      }
      if (update.type === 'session_title') {
        // Title worker finished mid-turn: swap in the model title now (optimistic entry,
        // backend list, and loaded transcript) instead of waiting for the post-turn refresh.
        const nextTitle = update.title
        if (nextTitle) {
          const applyTitle = (session: SessionSummary): SessionSummary =>
            session.id === event.sessionId ? { ...session, title: nextTitle } : session
          setOptimisticSessions((current) => current.map(applyTitle))
          setSessions((current) => current.map(applyTitle))
          setSessionTranscripts((current) => {
            const existing = current[event.sessionId]
            if (!existing?.session) return current
            return {
              ...current,
              [event.sessionId]: { ...existing, session: { ...existing.session, title: nextTitle } }
            }
          })
        }
        return
      }
      if (update.type === 'clarification_requested') {
        const payload = (update.event ?? {}) as {
          requestId?: string
          question?: string
          options?: unknown
        }
        if (payload.requestId && payload.question) {
          const requestId = payload.requestId
          const question = payload.question
          const options = Array.isArray(payload.options)
            ? payload.options.filter((opt): opt is string => typeof opt === 'string')
            : []
          setClarificationsBySession((current) => {
            const list = current[event.sessionId] ?? []
            if (list.some((entry) => entry.requestId === requestId)) {
              return current
            }
            return { ...current, [event.sessionId]: [...list, { requestId, question, options }] }
          })
        }
        return
      }
      if (update.type === 'output_files') {
        const { turnId, files } = update.event
        if (turnId && Array.isArray(files) && files.length > 0) {
          setOutputFilesByTurn((current) => {
            const session = { ...(current[event.sessionId] ?? {}) }
            session[turnId] = mergeOutputFiles(session[turnId], files)
            return { ...current, [event.sessionId]: session }
          })
        }
        return
      }
      if (update.type === 'artifact_created') {
        const payload = (update.event ?? {}) as {
          turnId?: string
          artifact?: unknown
          total?: number
          waveSize?: number
        }
        if (payload.turnId) {
          const turnId = payload.turnId
          // artifact is null on the batch-start ping (gallery appears at wave 1),
          // and present as each image lands.
          const artifact = toRenderedArtifact(payload.artifact)
          setLiveGalleries((current) => {
            const session = { ...(current[event.sessionId] ?? {}) }
            const existing = session[turnId]
            const images = existing ? [...existing.images] : []
            if (artifact && !images.some((img) => img.path === artifact.path)) {
              images.push(artifact)
            }
            const total = typeof payload.total === 'number' ? payload.total : existing?.total ?? images.length
            const waveSize = typeof payload.waveSize === 'number' ? payload.waveSize : existing?.waveSize ?? 1
            session[turnId] = { images, total: Math.max(total, images.length), waveSize, running: true }
            return { ...current, [event.sessionId]: session }
          })
        }
        return
      }
      if (update.type !== 'run_graph') {
        return
      }
      // A finished/failed run stops its gallery's "running" header, and — unless this
      // is the SELECTED session — flags it as unseen (green dot + colorful chip).
      // Being shown in multi-session view does NOT count as selected/seen.
      if (update.event.type === 'run_completed' || update.event.type === 'run_failed') {
        const finishedSession = event.sessionId
        if (finishedSession !== selectedSessionIdRef.current) {
          setUnseenSessions((current) => {
            if (current.has(finishedSession)) {
              return current
            }
            const next = new Set(current)
            next.add(finishedSession)
            return next
          })
        }
        const finishedTurn = update.event.turnId
        setLiveGalleries((current) => {
          const session = current[event.sessionId]
          if (!session || !session[finishedTurn]) {
            return current
          }
          return {
            ...current,
            [event.sessionId]: { ...session, [finishedTurn]: { ...session[finishedTurn], running: false } }
          }
        })
      }
      setRunsBySession((current) => {
        const runs = update.event.type === 'run_started'
          ? (current[event.sessionId] ?? []).filter((run) => !run.turnId.startsWith('local-') || run.status !== 'running')
          : current[event.sessionId] ?? []
        const runIndex = runs.findIndex((run) => run.turnId === update.event.turnId)
        const nextRun = applyRunGraphEvent(runIndex === -1 ? null : runs[runIndex], update.event)
        const nextRuns = [...runs]
        if (runIndex === -1) {
          nextRuns.push(nextRun)
        } else {
          nextRuns[runIndex] = nextRun
        }
        return {
          ...current,
          [event.sessionId]: nextRuns
        }
      })
    })

    return () => {
      if (rafHandle != null) {
        cancelAnimationFrame(rafHandle)
      }
      unsubscribe()
    }
  }, [])

  useEffect(() => {
    const updateAppWindowWidth = (): void => {
      setAppWindowWidth(window.innerWidth)
    }

    updateAppWindowWidth()
    window.addEventListener('resize', updateAppWindowWidth)
    return () => window.removeEventListener('resize', updateAppWindowWidth)
  }, [])

  // Tear down any in-progress voice recording when the app unmounts.
  useEffect(() => () => transcriberRef.current?.cancel(), [])

  // Apply saved interface theme tokens (accent / pane / chips / sidebar) on startup.
  // No saved settings → leave the CSS defaults untouched (no forced theme).
  useEffect(() => {
    const stored = readStoredInterface()
    if (stored) applyInterfaceSettings(stored)
  }, [])

  // Reflect the hidden admin toggle on the document root so the cursor/inspect mode
  // can hook it.
  useEffect(() => {
    document.documentElement.dataset.adminMode = isAdminMode ? 'on' : 'off'
  }, [isAdminMode])

  // Re-apply any saved admin color overrides on startup.
  useEffect(() => {
    const stored = readStoredAdminDecls()
    if (stored) applyAdminCss(declsToCss(stored))
  }, [])

  // Leaving narrow (drawer) mode docks the sidebar normally, so drop any open overlay.
  useEffect(() => {
    if (!isSidebarAutoCollapsed && isSidebarOverlayOpen) {
      setIsSidebarOverlayOpen(false)
    }
  }, [isSidebarAutoCollapsed, isSidebarOverlayOpen])

  useEffect(() => {
    const node = mainPageRef.current
    if (!node) {
      return undefined
    }

    const commit = (): void => {
      const rect = node.getBoundingClientRect()
      setMainPageWidth((current) => (Math.abs(current - rect.width) < 0.5 ? current : rect.width))
      setMainPageHeight((current) => (Math.abs(current - rect.height) < 0.5 ? current : rect.height))
    }

    // The bar push/collapse animates grid-template-columns, so the observer fires
    // every frame for ~300ms. Debounce so we re-render once it settles, not 60×
    // (each App render re-runs react-markdown for every chat message).
    let timer: ReturnType<typeof setTimeout> | undefined
    commit()
    const observer = new ResizeObserver(() => {
      clearTimeout(timer)
      timer = setTimeout(commit, 120)
    })
    observer.observe(node)
    return () => {
      clearTimeout(timer)
      observer.disconnect()
    }
  }, [])

  useEffect(() => {
    const node = mainContentRef.current
    if (!node) {
      return undefined
    }
    const commit = (): void => {
      const height = node.getBoundingClientRect().height
      setMainContentHeight((current) => (Math.abs(current - height) < 0.5 ? current : height))
    }
    // Debounced like the main-page observer: avoids a re-render per animation frame
    // while the panes/terminal resize.
    let timer: ReturnType<typeof setTimeout> | undefined
    commit()
    const observer = new ResizeObserver(() => {
      clearTimeout(timer)
      timer = setTimeout(commit, 120)
    })
    observer.observe(node)
    return () => {
      clearTimeout(timer)
      observer.disconnect()
    }
  }, [terminals.length])

  useEffect(() => {
    return () => {
      if (composerExitTimerRef.current !== null) {
        window.clearTimeout(composerExitTimerRef.current)
      }
    }
  }, [])

  useEffect(() => {
    if (!sessionContextMenu) {
      return undefined
    }

    const closeMenu = (): void => setSessionContextMenu(null)
    const handleKeyDown = (event: globalThis.KeyboardEvent): void => {
      if (event.key === 'Escape') {
        setSessionContextMenu(null)
      }
    }

    window.addEventListener('mousedown', closeMenu)
    window.addEventListener('resize', closeMenu)
    window.addEventListener('keydown', handleKeyDown)
    return () => {
      window.removeEventListener('mousedown', closeMenu)
      window.removeEventListener('resize', closeMenu)
      window.removeEventListener('keydown', handleKeyDown)
    }
  }, [sessionContextMenu])

  useEffect(() => {
    if (!imageContextMenu) {
      return undefined
    }
    const close = (): void => setImageContextMenu(null)
    const onKeyDown = (event: globalThis.KeyboardEvent): void => {
      if (event.key === 'Escape') setImageContextMenu(null)
    }
    window.addEventListener('mousedown', close)
    window.addEventListener('resize', close)
    window.addEventListener('keydown', onKeyDown)
    return () => {
      window.removeEventListener('mousedown', close)
      window.removeEventListener('resize', close)
      window.removeEventListener('keydown', onKeyDown)
    }
  }, [imageContextMenu])

  useEffect(() => {
    if (!isModelMenuOpen) {
      return undefined
    }
    const close = (): void => setIsModelMenuOpen(false)
    const onKeyDown = (event: globalThis.KeyboardEvent): void => {
      if (event.key === 'Escape') setIsModelMenuOpen(false)
    }
    // Clicks inside the picker stop propagation, so any mousedown that reaches the
    // window is an outside click.
    window.addEventListener('mousedown', close)
    window.addEventListener('resize', close)
    window.addEventListener('keydown', onKeyDown)
    return () => {
      window.removeEventListener('mousedown', close)
      window.removeEventListener('resize', close)
      window.removeEventListener('keydown', onKeyDown)
    }
  }, [isModelMenuOpen])

  useEffect(() => {
    if (!queueImagePath) {
      return undefined
    }
    const onKeyDown = (event: globalThis.KeyboardEvent): void => {
      if (event.key === 'Escape') closeQueueImage()
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [queueImagePath])

  useEffect(() => {
    if (!isExecutionAuthMenuOpen) {
      return undefined
    }
    const close = (): void => setIsExecutionAuthMenuOpen(false)
    const onKeyDown = (event: globalThis.KeyboardEvent): void => {
      if (event.key === 'Escape') setIsExecutionAuthMenuOpen(false)
    }
    window.addEventListener('mousedown', close)
    window.addEventListener('resize', close)
    window.addEventListener('keydown', onKeyDown)
    return () => {
      window.removeEventListener('mousedown', close)
      window.removeEventListener('resize', close)
      window.removeEventListener('keydown', onKeyDown)
    }
  }, [isExecutionAuthMenuOpen])

  useEffect(() => {
    if (!isWorkspacePickerOpen) {
      return undefined
    }

    const closePicker = (): void => setIsWorkspacePickerOpen(false)
    const handleKeyDown = (event: globalThis.KeyboardEvent): void => {
      if (event.key === 'Escape') {
        setIsWorkspacePickerOpen(false)
      }
    }

    window.addEventListener('mousedown', closePicker)
    window.addEventListener('resize', closePicker)
    window.addEventListener('keydown', handleKeyDown)
    return () => {
      window.removeEventListener('mousedown', closePicker)
      window.removeEventListener('resize', closePicker)
      window.removeEventListener('keydown', handleKeyDown)
    }
  }, [isWorkspacePickerOpen])

  useEffect(() => {
    if (!selectedSessionId || !editingUserMessages[selectedSessionId]) {
      return undefined
    }

    const handlePointerAwayFromComposer = (event: globalThis.MouseEvent): void => {
      const target = event.target
      if (target instanceof Element && target.closest('.chat-composer-shell:not([aria-hidden="true"]), .queue-composer')) {
        return
      }
      cancelUserMessageEdit(selectedSessionId)
    }

    window.addEventListener('mousedown', handlePointerAwayFromComposer, true)
    return () => window.removeEventListener('mousedown', handlePointerAwayFromComposer, true)
  }, [selectedSessionId, editingUserMessages])

  // Resolve the resize-handle sizes (clamped to keep a session pane viable), exposed
  // to CSS as variables driving the right-bar width and terminal height.
  const rightBarMaxWidth = rightBarIsOverlay
    ? appWindowWidth
    : Math.max(MIN_RIGHT_BAR_WIDTH, appWindowWidth - SESSION_WINDOW_MIN_WIDTH)
  const rightBarDefaultWidth = Math.round(appWindowWidth * (rightBarIsOverlay ? 0.8 : 0.5))
  const rightBarWidthPx = appWindowWidth
    ? Math.min(Math.max(rightBarWidth ?? rightBarDefaultWidth, MIN_RIGHT_BAR_WIDTH), rightBarMaxWidth)
    : rightBarDefaultWidth
  const terminalMaxHeight = Math.max(
    MIN_TERMINAL_HEIGHT,
    (mainPageHeight || 0) - SESSION_HEADER_HEIGHT - SESSION_WINDOW_MIN_HEIGHT
  )
  const terminalHeightPx = mainPageHeight
    ? Math.min(Math.max(terminalHeight, MIN_TERMINAL_HEIGHT), terminalMaxHeight)
    : terminalHeight
  const shellStyle = {
    '--right-bar-width': `${rightBarWidthPx}px`,
    '--terminal-height': `${terminalHeightPx}px`
  } as CSSProperties

  const shellClassName = [
    'app-shell',
    isSidebarCollapsed ? 'sidebar-collapsed' : null,
    isSidebarAutoCollapsed ? 'sidebar-drawer' : null,
    isSidebarAutoCollapsed && isSidebarOverlayOpen ? 'sidebar-overlay-open' : null,
    isRightBarDocked ? 'rightbar-docked' : null,
    rightBarIsOverlay ? 'rightbar-drawer' : null,
    isRightBarDrawer ? 'rightbar-drawer-open' : null,
    isElectronHost ? 'host-electron' : 'host-browser'
  ]
    .filter(Boolean)
    .join(' ')

  // The Local model is whatever the user saved in Settings (typed by hand).
  const localModelIds = localProviderSettings?.model ? [localProviderSettings.model] : []
  const localModelOptions: ModelOption[] = localModelIds.map((id) => ({ id, name: id, provider: 'local' }))
  const modelSections = [...MODEL_SECTIONS, { id: 'local', label: 'Local', models: localModelOptions }]
  const allModelOptions = modelSections.flatMap((section) => section.models)
  const selectedModel = allModelOptions.find((model) => modelOptionKey(model) === selectedModelKey) ?? allModelOptions[0]
  const slashPrefix = prompt.slice(0, composerSelectionStart)
  const slashSuffix = prompt.slice(composerSelectionStart)
  const skillSlashMatch = slashPrefix.match(/^\/([^\s]*)$/)
  const isSkillSlashActive = Boolean(skillSlashMatch && slashSuffix.length === 0)
  const skillSlashQuery = skillSlashMatch?.[1] ?? ''
  const skillSlashSuggestionSkills = useMemo(() => {
    if (!isSkillSlashActive) return []
    const query = normalizeSkillSearch(skillSlashQuery)
    const recentRank = new Map(recentSkillIds.map((id, index) => [id, index]))
    const candidates = skills
      .filter((skill) => skill.enabled)
      .filter((skill) => {
        if (!query) return true
        return `${skill.name} ${skill.description}`.toLocaleLowerCase().includes(query)
      })
    return candidates
      .sort((a, b) => {
        const aRecent = recentRank.get(a.id)
        const bRecent = recentRank.get(b.id)
        if (aRecent !== undefined || bRecent !== undefined) {
          if (aRecent === undefined) return 1
          if (bRecent === undefined) return -1
          return aRecent - bRecent
        }
        const aCustom = isCustomSkillSource(a.source)
        const bCustom = isCustomSkillSource(b.source)
        if (aCustom !== bCustom) return aCustom ? -1 : 1
        return a.name.localeCompare(b.name)
      })
      .slice(0, MAX_SKILL_SLASH_SUGGESTIONS)
  }, [isSkillSlashActive, skillSlashQuery, recentSkillIds, skills])

  useEffect(() => {
    setActiveSkillSuggestionIndex(-1)
  }, [skillSlashQuery, skillSlashSuggestionSkills.length])

  useEffect(() => {
    if (!isSkillSlashActive || skills.length > 0 || skillsLoading || skillsError) return
    const bridge = window.adame
    if (!bridge?.skills) return
    let cancelled = false
    setSkillsLoading(true)
    setSkillsError(null)
    bridge.skills
      .list()
      .then((result) => {
        if (cancelled) return
        setSkills(Array.isArray(result?.skills) ? result.skills : [])
      })
      .catch((error) => {
        if (cancelled) return
        setSkillsError(error instanceof Error ? error.message : 'Failed to load skills')
      })
      .finally(() => {
        if (!cancelled) setSkillsLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [isSkillSlashActive, skills.length, skillsLoading, skillsError])

  // "Sign in with ChatGPT" satisfies the OpenAI requirement for ordinary turns (image
  // edits below still need a real key). Present it as a configured status for the gate.
  const openAiTurnStatus: ApiKeyStatus | null = openAiOAuthStatus?.connected
    ? { configured: true, source: 'safeStorage', encryptionAvailable: true, maskedKey: null }
    : apiKeyStatus
  const selectedProviderStatus = selectedModel.provider === 'anthropic'
    ? anthropicApiKeyStatus
    : selectedModel.provider === 'deepseek'
      ? deepSeekApiKeyStatus
      : selectedModel.provider === 'local'
        ? null // local needs Base URL + model, never an API key
        : openAiTurnStatus
  const requiredApiKeyStatus = queueImagePath ? apiKeyStatus : selectedProviderStatus
  // Local readiness gate: the selected model id covers the model half, so only a
  // missing Base URL blocks the composer. Image edits stay OpenAI-key-gated.
  const localConfigMissingForComposer =
    selectedModel.provider === 'local' && !queueImagePath && !localProviderSettings?.baseUrl
  const apiKeyMissingForComposer =
    (requiredApiKeyStatus !== null && !requiredApiKeyStatus.configured) || localConfigMissingForComposer
  const sendApiKeyTitle = apiKeyMissingForComposer
    ? queueImagePath
      ? 'Add an OpenAI API key in Settings to edit images'
      : localConfigMissingForComposer
        ? 'Configure the Local provider Base URL in Settings to send'
        : `Add a ${providerDisplayName(selectedModel.provider)} API key in Settings to send`
    : undefined

  function recordRecentSkillCall(skill: SkillConfigItem): void {
    setRecentSkillIds((current) => {
      const next = [skill.id, ...current.filter((id) => id !== skill.id)].slice(0, 12)
      window.localStorage.setItem(SKILL_SLASH_RECENT_KEY, JSON.stringify(next))
      return next
    })
  }

  function selectSkillSlashSuggestion(skill: SkillConfigItem): void {
    const nextPrompt = `/skill ${skill.name} `
    setPrompt(nextPrompt)
    setComposerSelectionStart(nextPrompt.length)
    setComposerScrollTop(0)
    recordRecentSkillCall(skill)
    window.setTimeout(() => {
      composerTextareaRef.current?.focus()
      composerTextareaRef.current?.setSelectionRange(nextPrompt.length, nextPrompt.length)
    }, 0)
  }

  function updateComposerSelectionFromTextArea(target: HTMLTextAreaElement): void {
    setComposerSelectionStart(target.selectionStart ?? target.value.length)
  }

  function renderComposerInput({
    isExiting = false,
    placeholder,
    includeWorkspaceBar
  }: {
    isExiting?: boolean
    placeholder: string
    includeWorkspaceBar: boolean
  }): ReactElement {
    const composerSkillHighlight = !isExiting ? getComposerSkillCallHighlight(prompt, skills) : null
    const composerClassName = [
      'composer',
      composerSkillHighlight ? 'has-skill-highlight' : null,
      !isExiting && isDragOverComposer ? 'drag-over' : null,
      isRecording ? 'recording' : null
    ]
      .filter(Boolean)
      .join(' ')

    // Mirrors the send button's enabled state — Enter only sends when this holds.
    const canSendNow =
      !isExiting &&
      !isSelectedSessionSending &&
      !isUploadingAttachment &&
      (prompt.trim().length > 0 || attachments.length > 0 || Boolean(queueImagePath)) &&
      !apiKeyMissingForComposer

    const handleComposerKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>): void => {
      if (isSkillSlashActive) {
        if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
          event.preventDefault()
          setActiveSkillSuggestionIndex(-1)
          return
        }
        if ((event.key === 'Tab' || event.key === 'Enter') && !event.shiftKey && skillSlashSuggestionSkills.length > 0) {
          event.preventDefault()
          selectSkillSlashSuggestion((skillSlashSuggestionSkills[activeSkillSuggestionIndex] ?? skillSlashSuggestionSkills[0]) as SkillConfigItem)
          return
        }
        if (event.key === 'Escape') {
          event.preventDefault()
          setPrompt('')
          setComposerSelectionStart(0)
          setComposerScrollTop(0)
          return
        }
      }
      // Enter sends; Shift+Enter is a newline. Ignore Enter that's confirming an IME
      // composition (Korean/Japanese/etc.) so it doesn't fire mid-typing.
      if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
        if (canSendNow) {
          event.preventDefault()
          void sendPrompt()
        }
      }
    }

    return (
      <>
        <div
          className={composerClassName}
          onDragOver={isExiting ? undefined : handleComposerDragOver}
          onDragLeave={isExiting ? undefined : handleComposerDragLeave}
          onDrop={isExiting ? undefined : handleComposerDrop}
        >
          {/* Attachments sit above the input text. */}
          {attachments.length > 0 ? (
            <div className="attachment-list" aria-label="Attached files">
              {attachments.map((attachment) =>
                attachment.mimeType.startsWith('image/') ? (
                  <ComposerAttachmentThumb
                    key={attachment.id}
                    attachment={attachment}
                    disabled={isExiting}
                    onRemove={() => removeAttachment(attachment.id)}
                  />
                ) : (
                  <div className="attachment-chip" key={attachment.id} title={attachment.path}>
                    <FileIcon />
                    <span>{attachment.name}</span>
                    <small>{formatBytes(attachment.size)}</small>
                    <button
                      type="button"
                      aria-label={`Remove ${attachment.name}`}
                      disabled={isExiting}
                      onClick={isExiting ? undefined : () => removeAttachment(attachment.id)}
                      tabIndex={isExiting ? -1 : undefined}
                    >
                      <CloseIcon />
                    </button>
                  </div>
                )
              )}
            </div>
          ) : null}
          <div className="composer-input-shell">
            {composerSkillHighlight ? (
              <div
                className="composer-highlight-layer"
                aria-hidden="true"
                style={{ transform: `translateY(${-composerScrollTop}px)` }}
              >
                <span>{prompt.slice(0, composerSkillHighlight.start)}</span>
                <span className="composer-skill-call-highlight">
                  {prompt.slice(composerSkillHighlight.start, composerSkillHighlight.end)}
                </span>
                <span>{prompt.slice(composerSkillHighlight.end) || '\u200b'}</span>
              </div>
            ) : null}
            <textarea
              ref={isExiting ? undefined : composerTextareaRef}
              value={prompt}
              onChange={
                isExiting
                  ? undefined
                  : (event) => {
                      setPrompt(event.target.value)
                      updateComposerSelectionFromTextArea(event.target)
                      setComposerScrollTop(event.target.scrollTop)
                    }
              }
              onKeyDown={isExiting ? undefined : handleComposerKeyDown}
              onKeyUp={isExiting ? undefined : (event) => updateComposerSelectionFromTextArea(event.currentTarget)}
              onClick={isExiting ? undefined : (event) => updateComposerSelectionFromTextArea(event.currentTarget)}
              onSelect={isExiting ? undefined : (event) => updateComposerSelectionFromTextArea(event.currentTarget)}
              onScroll={isExiting ? undefined : (event) => setComposerScrollTop(event.currentTarget.scrollTop)}
              placeholder={placeholder}
              aria-label="Message"
              readOnly={isExiting}
              tabIndex={isExiting ? -1 : undefined}
            />
            {!isExiting && prompt === '/' ? <span className="composer-slash-ghost">Call Skill</span> : null}
          </div>
          {!isExiting && isSkillSlashActive ? (
            <SkillSlashPicker
              skills={skillSlashSuggestionSkills}
              activeIndex={activeSkillSuggestionIndex}
              emptyLabel={skillsLoading ? null : 'No matching enabled skills'}
              onHover={setActiveSkillSuggestionIndex}
              onSelect={selectSkillSlashSuggestion}
            />
          ) : null}
          {!isExiting && isDragOverComposer ? <div className="drop-overlay">Drop files to attach</div> : null}
          <div className="composer-row">
            <div className="composer-left">
              <input
                ref={isExiting ? undefined : fileInputRef}
                className="file-input"
                type="file"
                multiple
                onChange={isExiting ? undefined : handleAttachmentInput}
                aria-label="Choose files"
              />
              <button
                className="plain-icon-button"
                type="button"
                aria-label="Attach file"
                disabled={isExiting}
                onClick={isExiting ? undefined : () => fileInputRef.current?.click()}
                tabIndex={isExiting ? -1 : undefined}
              >
                <PlusIcon />
              </button>
              <div
                className={!isExiting && isExecutionAuthMenuOpen ? 'mode-picker expanded' : 'mode-picker'}
                onMouseDown={(event) => event.stopPropagation()}
              >
                <button
                  className="mode-button"
                  type="button"
                  aria-haspopup="true"
                  aria-expanded={isExecutionAuthMenuOpen}
                  disabled={isExiting}
                  onClick={isExiting ? undefined : () => setIsExecutionAuthMenuOpen((current) => !current)}
                  tabIndex={isExiting ? -1 : undefined}
                >
                  <AuthModeIcon filled={executionAuthMode === 'autonomous'} />
                  <span className="mode-current">{executionAuthMode === 'passive' ? 'Passive' : 'Autonomous'}</span>
                </button>
                {!isExiting && isExecutionAuthMenuOpen ? (
                  <span className="mode-alt">
                    <span className="mode-sep" aria-hidden="true" />
                    <button
                      className="mode-alt-option"
                      type="button"
                      onClick={() => {
                        setExecutionAuthMode(executionAuthMode === 'passive' ? 'autonomous' : 'passive')
                        setIsExecutionAuthMenuOpen(false)
                      }}
                    >
                      {executionAuthMode === 'passive' ? 'Autonomous' : 'Passive'}
                    </button>
                  </span>
                ) : null}
              </div>
            </div>
            <div className="composer-right">
              <div className="reasoning-control" onMouseDown={(event) => event.stopPropagation()}>
                <button
                  className="reasoning-button"
                  type="button"
                  aria-haspopup="menu"
                  aria-expanded={!isExiting && isModelMenuOpen}
                  disabled={isExiting}
                  tabIndex={isExiting ? -1 : undefined}
                  onClick={
                    isExiting
                      ? undefined
                      : () => {
                          // Opening resets the accordion to the selected model's section.
                          if (!isModelMenuOpen) setExpandedModelSection(selectedModel.provider)
                          setIsModelMenuOpen((open) => !open)
                        }
                  }
                >
                  <span>{selectedModel.name}</span>
                  <ChevronDownIcon />
                </button>
                {!isExiting && isModelMenuOpen ? (
                  <div className="model-menu" role="menu">
                    <button
                      className="model-menu-max"
                      type="button"
                      role="switch"
                      aria-checked={isMaxMode}
                      onClick={() => setIsMaxMode((on) => !on)}
                    >
                      <span>Max Mode</span>
                      <span className={isMaxMode ? 'model-toggle on' : 'model-toggle'} aria-hidden="true">
                        <span className="model-toggle-knob" />
                      </span>
                    </button>
                    {modelSections.map((section) => {
                      const expanded = expandedModelSection === section.id
                      return (
                        <div
                          className={expanded ? 'model-menu-section expanded' : 'model-menu-section'}
                          key={section.id}
                        >
                          <button
                            className="model-menu-label"
                            type="button"
                            aria-expanded={expanded}
                            onClick={() =>
                              setExpandedModelSection((current) => (current === section.id ? null : section.id))
                            }
                          >
                            <span>{section.label}</span>
                            <ChevronDownIcon />
                          </button>
                          {/* Body stays mounted so it can animate open/closed (grid-rows
                              0fr↔1fr); `inert` keeps collapsed items out of tab/click. */}
                          <div className="model-menu-section-body" inert={!expanded}>
                            <div className="model-menu-section-body-inner">
                              {section.models.length === 0 ? (
                                <p className="model-menu-empty">Configure in Settings → Account</p>
                              ) : (
                                section.models.map((model) => (
                                  <button
                                    key={modelOptionKey(model)}
                                    className={modelOptionKey(model) === selectedModelKey ? 'model-menu-item active' : 'model-menu-item'}
                                    type="button"
                                    role="menuitemradio"
                                    aria-checked={modelOptionKey(model) === selectedModelKey}
                                    onClick={() => {
                                      setSelectedModelKey(modelOptionKey(model))
                                      setIsModelMenuOpen(false)
                                    }}
                                  >
                                    <span className="model-menu-name">{model.name}</span>
                                    {modelOptionKey(model) === selectedModelKey ? <CheckIcon /> : null}
                                  </button>
                                ))
                              )}
                            </div>
                          </div>
                        </div>
                      )
                    })}
                  </div>
                ) : null}
              </div>
              <button
                className={isRecording ? 'plain-icon-button recording' : 'plain-icon-button'}
                type="button"
                aria-label={isRecording ? 'Stop voice input' : 'Voice input'}
                title={isRecording ? 'Stop voice input' : 'Voice input'}
                disabled={isExiting}
                tabIndex={isExiting ? -1 : undefined}
                onClick={isExiting ? undefined : () => void toggleVoiceInput()}
              >
                <MicIcon />
              </button>
              {isSelectedSessionSending ? (
                <button
                  className="send-button stop-button"
                  type="button"
                  aria-label="Stop generating"
                  title="Stop generating"
                  disabled={isExiting || isSelectedSessionInterrupting}
                  onClick={isExiting ? undefined : interruptPrompt}
                  tabIndex={isExiting ? -1 : undefined}
                >
                  <StopIcon />
                </button>
              ) : (
                <button
                  className="send-button"
                  type="button"
                  aria-label="Send message"
                  title={sendApiKeyTitle}
                  disabled={
                    isExiting ||
                    (!prompt.trim() && attachments.length === 0 && !queueImagePath) ||
                    isUploadingAttachment ||
                    apiKeyMissingForComposer
                  }
                  onClick={isExiting ? undefined : sendPrompt}
                  tabIndex={isExiting ? -1 : undefined}
                >
                  <ArrowUpIcon />
                </button>
              )}
            </div>
          </div>
        </div>

        {includeWorkspaceBar ? (
          <div className="workspace-bar" onMouseDown={(event) => event.stopPropagation()}>
            <div className={workspace.path ? 'workspace-control selected' : 'workspace-control'}>
              <button
                className="workspace-button"
                type="button"
                disabled={isExiting}
                onClick={isExiting ? undefined : chooseWorkspace}
                tabIndex={isExiting ? -1 : undefined}
                title={workspace.path ?? undefined}
              >
                <FolderTreeIcon />
                <span className="workspace-button-label">
                  <span>{workspace.name ?? 'Choose workspace'}</span>
                  {workspace.path ? null : <ChevronDownIcon />}
                </span>
              </button>
              {workspace.path ? (
                <button
                  className="workspace-remove-button"
                  type="button"
                  disabled={isExiting}
                  aria-label="Remove workspace authorization"
                  onClick={isExiting ? undefined : removeCurrentWorkspace}
                  tabIndex={isExiting ? -1 : undefined}
                >
                  <CloseIcon />
                </button>
              ) : null}
            </div>
            {!isExiting && isWorkspacePickerOpen ? (
              <WorkspacePicker
                workspaces={filteredWorkspaceOptions}
                currentPath={workspace.path}
                search={workspaceSearch}
                onSearchChange={setWorkspaceSearch}
                onSelect={selectWorkspacePath}
                onAdd={addWorkspace}
                onClear={clearWorkspace}
              />
            ) : null}
          </div>
        ) : null}
        {!isExiting && isUploadingAttachment ? <p className="composer-status">Attaching file...</p> : null}
        {!isExiting && composerError ? <p className="composer-error">{composerError}</p> : null}
      </>
    )
  }

  function renderComposerHome(presence: ComposerPresence): ReactElement {
    const isExiting = presence === 'exit'

    return (
      <section
        className={isExiting ? 'home-panel composer-presence composer-presence-exit' : 'home-panel composer-presence composer-presence-enter'}
        aria-label="Start chat"
        aria-hidden={isExiting ? true : undefined}
      >
        {renderComposerInput({
          isExiting,
          placeholder: '',
          includeWorkspaceBar: true
        })}
      </section>
    )
  }

  function renderFollowUpComposer(presence: ComposerPresence): ReactElement {
    const isExiting = presence === 'exit'
    return (
      <section
        className={
          isExiting
            ? 'chat-composer-shell composer-presence composer-presence-exit'
            : 'chat-composer-shell composer-presence composer-presence-enter'
        }
        aria-label="Follow-up composer"
        aria-hidden={isExiting ? true : undefined}
      >
        {renderComposerInput({
          isExiting,
          placeholder: '',
          includeWorkspaceBar: false
        })}
      </section>
    )
  }

  function renderChatSession(sessionId: string, isSelected: boolean, isExitingComposer: boolean): ReactElement {
    const transcript = sessionTranscripts[sessionId]
    const runs = runsBySession[sessionId] ?? []
    const messages = getRenderMessages(sessionId)
    const pendingEdit = editingUserMessages[sessionId]
    const editingMessageIndex = pendingEdit
      ? messages.findIndex((message) => message.numericId === pendingEdit.messageId)
      : -1
    const error = chatErrors[sessionId] ?? transcript?.error ?? null
    // Generated files (images/audio) pulled from tool results, keyed by turn.
    const artifactsByTurn = collectArtifactsByTurn(transcript?.messages ?? [])
    // Managed sessions keep their scratch under <root>/sandbox; expose it as a link.
    const sessionSandboxPath =
      transcript?.session && transcript.session.workspacePath && !sessionHasRealWorkspace(transcript.session)
        ? `${transcript.session.workspacePath}/sandbox`
        : null

    return (
      <section className={isSelected ? 'chat-session selected' : 'chat-session'} aria-label="Chat transcript">
        <div className="chat-scroll">
          <div className="chat-thread">
            {transcript?.loading && messages.length === 0 ? <p className="chat-loading">Loading session...</p> : null}
            {messages.map((message, messageIndex) => {
              // Match each assistant message to its own turn's run by turn id —
              // not positionally — so every sequence keeps its pill, and it
              // survives reload (runs are rebuilt from persisted graphs).
              const run =
                message.role === 'assistant' && message.turnId
                  ? runs.find((candidate) => candidate.turnId === message.turnId) ?? null
                  : null
              const runCollapsed = run ? isRunCollapsed(run, collapsedRunsByTurn) : true
              return (
                <ChatMessageView
                  key={message.id}
                  message={message}
                  run={run}
                  reasoning={(message.turnId ? reasoningByTurn[message.turnId] : undefined) ?? EMPTY_REASONING}
                  runCollapsed={runCollapsed}
                  gallery={
                    message.role === 'assistant' && message.turnId
                      ? buildGalleryView(liveGalleries[sessionId]?.[message.turnId], artifactsByTurn.get(message.turnId))
                      : null
                  }
                  outputFiles={
                    message.role === 'assistant' && message.turnId
                      ? outputFilesByTurn[sessionId]?.[message.turnId] ?? null
                      : null
                  }
                  sandboxPath={sessionSandboxPath}
                  versionNavigation={
                    message.role === 'user' ? getUserMessageVersionNavigation(sessionId, message) : null
                  }
                  isDimmed={editingMessageIndex !== -1 && messageIndex > editingMessageIndex}
                  isEditingTarget={Boolean(pendingEdit && message.numericId === pendingEdit.messageId)}
                  onCopyUserText={(text) => void copyUserMessageText(text)}
                  onChangeUserMessage={(targetMessage, text) => void changeUserMessage(sessionId, targetMessage, text)}
                  onSwitchVersion={(nextSessionId) => switchSessionVersion(sessionId, nextSessionId)}
                  onOpenFile={(path, name, turnId) => openFileInRightBar(sessionId, path, name, turnId)}
                  onOpenUrl={(url) => openUrlInRightBar(sessionId, url)}
                  onOpenArtifact={(path) => void window.adame?.artifacts.open(path)}
                  onImageContextMenu={openImageContextMenu}
                  onQueueImage={openQueueImage}
                  onPreviewAttachment={(path, name) => setAttachmentPreview({ sessionId, path, name })}
                  onToggleRun={() => {
                    if (run) {
                      toggleRunCanvas(run.turnId, runCollapsed)
                    }
                  }}
                  onExpandRun={() => {
                    if (run) {
                      void ensureRunDetail(sessionId, run.turnId)
                      setExpandedRun({ sessionId, turnId: run.turnId })
                    }
                  }}
                  onEnsureDetail={() => {
                    if (run) {
                      void ensureRunDetail(sessionId, run.turnId)
                    }
                  }}
                />
              )
            })}
            {error ? <div className="chat-error-message">{error}</div> : null}
          </div>
        </div>
        {(() => {
          const pending = clarificationsBySession[sessionId] ?? []
          // Keep the composer mounted through its exit animation when the pane is
          // being deselected (isExitingComposer), so existing sessions slide the
          // composer out the same way new-session composers do.
          const composerExiting = isExitingComposer && !expandedRun
          const showClarification = pending.length > 0 && !expandedRun
          // While the queue popup is open it hosts the composer; hide the in-pane one.
          // A pending clarification replaces the composer entirely (card takes its spot).
          const showComposer = ((isSelected && !expandedRun) || composerExiting) && !queueImagePath && !showClarification
          if (!showComposer && !showClarification) {
            return null
          }
          return (
            <div className={showComposer ? 'chat-dock with-composer' : 'chat-dock'}>
              {showClarification ? (
                <ClarificationCard
                  requests={pending}
                  composerPresent={showComposer}
                  onAnswer={(requestId, answer) => respondToClarification(sessionId, requestId, answer, false)}
                  onSkip={(requestId) => respondToClarification(sessionId, requestId, null, true)}
                />
              ) : null}
              {showComposer ? renderFollowUpComposer(composerExiting ? 'exit' : 'enter') : null}
            </div>
          )
        })()}
      </section>
    )
  }

  function getRenderMessages(sessionId: string): RenderMessage[] {
    const transcript = sessionTranscripts[sessionId]
    // Only the user's message and the FINAL assistant response per sequence are
    // shown as chat bubbles. Tool results and intermediate tool-calling assistant
    // turns belong to the run-graph (the pill), not the transcript — otherwise a
    // single query reloads as a wall of bubbles each carrying the same pill.
    const messages: RenderMessage[] = []
    let userOrdinal = 0
    for (const message of transcript?.messages ?? []) {
      if (message.role === 'tool') {
        continue
      }
      if (message.role === 'assistant' && message.finishReason === 'tool_calls') {
        continue
      }
      const renderedMessage: RenderMessage = {
        id: String(message.id),
        numericId: message.id,
        role: message.role,
        content: message.content,
        turnId: message.turnId,
        finishReason: message.finishReason
      }
      if (message.role === 'user') {
        renderedMessage.userOrdinal = userOrdinal
        userOrdinal += 1
      }
      messages.push(renderedMessage)
    }

    const pendingUserMessage = pendingUserMessages[sessionId]
    if (pendingUserMessage) {
      messages.push({
        id: `pending-user-${pendingUserMessage.id}`,
        role: 'user',
        content: pendingUserMessage.content,
        pending: true
      })
    }

    const hasAssistantDraft = hasRecordKey(assistantDrafts, sessionId)
    const runs = runsBySession[sessionId] ?? []
    const latestRun = runs[runs.length - 1] ?? null
    if (hasAssistantDraft || latestRun?.status === 'running') {
      messages.push({
        id: `draft-assistant-${sessionId}`,
        role: 'assistant',
        content: assistantDrafts[sessionId] ?? '',
        pending: latestRun?.status === 'running',
        turnId: latestRun?.turnId ?? null
      })
    }

    return messages
  }

  function toggleRunCanvas(turnId: string, currentCollapsed: boolean): void {
    setCollapsedRunsByTurn((current) => ({ ...current, [turnId]: !currentCollapsed }))
  }

  // Answer (or skip) a pending clarification, unblocking the agent's turn.
  function respondToClarification(
    sessionId: string,
    requestId: string,
    answer: string | null,
    cancelled: boolean
  ): void {
    setClarificationsBySession((current) => ({
      ...current,
      [sessionId]: (current[sessionId] ?? []).filter((entry) => entry.requestId !== requestId)
    }))
    void window.adame?.clarify.respond(requestId, answer, cancelled).catch(() => {
      /* the round-trip is best-effort; the turn will fall back to cancelled */
    })
  }

  // Lazy-load a turn's heavy node detail (input/tool-calls/output) the first time
  // a node in it is expanded. Light nodes ship on session load; this fills them in.
  async function ensureRunDetail(sessionId: string, turnId: string): Promise<void> {
    const bridge = window.adame
    if (!bridge || turnId.startsWith('local-')) {
      return
    }
    const existing = (runsBySession[sessionId] ?? []).find((run) => run.turnId === turnId)
    if (!existing || existing.detailLoaded) {
      return
    }
    try {
      const result = await bridge.runGraph.detail(sessionId, turnId)
      setRunsBySession((current) => {
        const list = current[sessionId] ?? []
        return {
          ...current,
          [sessionId]: list.map((run) => {
            if (run.turnId !== turnId) {
              return run
            }
            const nodes = { ...run.nodes }
            for (const node of result.nodes) {
              nodes[node.id] = { ...nodes[node.id], ...node }
            }
            return { ...run, nodes, detailLoaded: true }
          })
        }
      })
    } catch {
      /* detail is best-effort; the node simply shows placeholders */
    }
  }

  function renderSessionPane(sessionId: string | null, paneIndex: number): ReactElement {
    const isSelected = paneIndex === selectedPaneIndex
    const isExitingComposer = !isSelected && exitingComposerPane?.paneIndex === paneIndex
    const transcript = sessionId ? sessionTranscripts[sessionId] : null
    const session = sessionId ? sessionsById.get(sessionId) : null
    const shouldShowChat = Boolean(
      sessionId &&
        (session?.messageCount ||
          transcript?.messages.length ||
          transcript?.loading ||
          pendingUserMessages[sessionId] ||
          hasRecordKey(assistantDrafts, sessionId) ||
          chatErrors[sessionId] ||
          runsBySession[sessionId]?.length)
    )
    const title = sessionId
      ? session?.title ?? transcript?.session?.title ?? (isSelected ? 'New session' : null)
      : isSelected
        ? 'New session'
        : null

    const isUnseen = Boolean(sessionId && unseenSessions.has(sessionId))
    const paneClassName = [
      'session-pane',
      isSelected ? 'selected' : null,
      isUnseen ? 'unseen' : null,
      isExitingComposer ? 'composer-exiting' : null,
      draggedPaneIndex === paneIndex ? 'dragging' : null
    ]
      .filter(Boolean)
      .join(' ')

    return (
      <section
        className={paneClassName}
        aria-label={`Session view ${paneIndex + 1}`}
        key={paneIndex}
        ref={(node) => {
          paneRefs.current[paneIndex] = node
        }}
        onMouseDown={() => selectPane(paneIndex)}
        onDoubleClick={(event) => handlePaneBackgroundDoubleClick(paneIndex, event)}
        onDragOver={handleSessionPaneDragOver}
        onDrop={(event) => handleSessionPaneDrop(paneIndex, event)}
      >
        <SessionChip
          title={title}
          blank={!sessionId}
          selected={isSelected}
          unseen={Boolean(sessionId && unseenSessions.has(sessionId))}
          onDragStart={(event) => handleSessionPaneDragStart(paneIndex, event)}
          onDragEnd={() => setDraggedPaneIndex(null)}
          onClose={() => closeSessionWindow(paneIndex)}
          onTerminal={sessionId ? () => openSessionTerminal(session?.workspacePath ?? null) : undefined}
        />
        <div className={shouldShowChat ? 'session-pane-body chat-pane-body' : 'session-pane-body'}>
          {shouldShowChat && sessionId
            ? renderChatSession(sessionId, isSelected, isExitingComposer)
            : isSelected
              ? renderComposerHome('enter')
              : isExitingComposer
                ? renderComposerHome('exit')
                : null}
        </div>
        {isSelected && queueImagePath ? (
          <div className="queue-overlay" role="presentation" onMouseDown={closeQueueImage}>
            <div className="queue-stack" onMouseDown={(event) => event.stopPropagation()}>
              <div className="queue-image-frame">
                <QueueImageMasker
                  dataUrl={queueImageDataUrl}
                  onMaskChange={(overlay) => {
                    queueOverlayRef.current = overlay
                  }}
                />
              </div>
              <section className="queue-composer" aria-label="Queue composer">
                {renderComposerInput({ placeholder: 'Ask for follow-up changes', includeWorkspaceBar: false })}
              </section>
            </div>
          </div>
        ) : null}
        {attachmentPreview && attachmentPreview.sessionId === sessionId ? (
          <div
            className="attachment-preview-overlay"
            role="presentation"
            onMouseDown={() => setAttachmentPreview(null)}
          >
            <div className="attachment-preview-frame" onMouseDown={(event) => event.stopPropagation()}>
              <AttachmentPreviewImage path={attachmentPreview.path} name={attachmentPreview.name} />
            </div>
          </div>
        ) : null}
      </section>
    )
  }

  const accountSettingsDirty =
    apiKeyInput.trim() !== lastLoadedApiKeyValues.current.openAi ||
    anthropicApiKeyInput.trim() !== lastLoadedApiKeyValues.current.anthropic ||
    deepSeekApiKeyInput.trim() !== lastLoadedApiKeyValues.current.deepSeek ||
    localBaseUrlInput.trim() !== lastLoadedLocalSettings.current.baseUrl ||
    localModelInput.trim() !== lastLoadedLocalSettings.current.model
  const soulDirty = soulBody !== savedSoulBody

  useEffect(() => {
    if (!isConfigureOpen || expandedConfigureCard !== 'skills' || skills.length > 0 || skillsLoading || skillsError) return
    const bridge = window.adame
    if (!bridge?.skills) {
      setSkills([
        {
          id: 'example-default',
          name: 'Example Skill',
          description: 'Backend skills API unavailable in this host.',
          source: 'default',
          enabled: true,
          content: '---\nname: Example Skill\ndescription: Backend skills API unavailable in this host.\n---\n\nOpen Adame in the desktop host to load installed skills.'
        }
      ])
      return
    }
    let cancelled = false
    let timeoutId: number | null = null
    setSkillsLoading(true)
    setSkillsError(null)
    const timeout = new Promise<never>((_resolve, reject) => {
      timeoutId = window.setTimeout(() => {
        reject(new Error('Timed out loading skills from the backend. The skills request is still pending or the backend did not reply.'))
      }, 12000)
    })
    Promise.race([bridge.skills.list(), timeout])
      .then((result) => {
        if (cancelled) return
        if (!result || !Array.isArray(result.skills)) {
          setSkillsError('Skills API returned an invalid response.')
          setSkills([])
          return
        }
        setSkills(result.skills)
      })
      .catch((error) => {
        if (cancelled) return
        setSkillsError(error instanceof Error ? error.message : 'Failed to load skills')
      })
      .finally(() => {
        if (timeoutId) window.clearTimeout(timeoutId)
        if (!cancelled) setSkillsLoading(false)
      })
    return () => {
      cancelled = true
      if (timeoutId) window.clearTimeout(timeoutId)
    }
  }, [expandedConfigureCard, isConfigureOpen, skills.length, skillsLoadAttempt])

  useEffect(() => {
    if (accountSettingsDirty) {
      setAccountSettingsSaved(false)
    }
  }, [accountSettingsDirty])

  return (
    <main className={shellClassName} style={shellStyle}>
      {resizingAxis ? <div className={`resize-shield ${resizingAxis}`} aria-hidden="true" /> : null}
      {/* Update pill + sidebar toggle are fixed app-chrome controls pinned to the top-right
          of the sidebar's footprint. Each owns its own coordinates, so neither the update
          button's width (Update ↔ Updated) nor collapsing the sidebar shifts them. */}
      <AppUpdateButton
        status={updateStatus}
        onAction={() => {
          const bridge = window.adame
          if (!bridge) return
          const state = updateStatus?.state
          if (state === 'downloaded') void bridge.updater.install()
          else if (state === 'available' || state === 'error') void bridge.updater.download()
          else void bridge.updater.check()
        }}
      />
      <button
        className="chrome-button sidebar-toggle"
        type="button"
        aria-label={isSidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        onClick={toggleSidebar}
        onKeyDown={handleSidebarToggleKeyDown}
      >
        <SidebarIcon />
      </button>
      <aside className="sidebar" aria-label="Sidebar">
        <div className="sidebar-chrome" aria-label="Window controls">
          <div className="chrome-drag-fill" aria-hidden="true" />
        </div>

        <nav className="primary-nav" aria-label="Primary">
          <button className="nav-button" type="button" onClick={startNewChat}>
            <PlusIcon />
            <span>New session</span>
          </button>
          <button
            className={isConfigureOpen ? 'nav-button active' : 'nav-button'}
            type="button"
            onClick={() => {
              setExpandedConfigureCard(null)
              setIsConfigureOpen(true)
              setIsSidebarOverlayOpen(false)
            }}
          >
            <ConfigureIcon />
            <span>Configure</span>
          </button>
          <button className="nav-button" type="button">
            <SearchIcon />
            <span>Search</span>
          </button>
        </nav>

        <div className="sidebar-scroll">
          <section className="sidebar-section" aria-label="Projects">
            <h1>Projects</h1>
            {projectSessionGroups.map((group) => {
              const isCollapsed = collapsedProjectPaths.has(group.workspacePath)
              return (
                <div className={isCollapsed ? 'project-group collapsed' : 'project-group'} key={group.workspacePath}>
                  <button
                    className="project-title"
                    type="button"
                    title={group.workspacePath}
                    aria-expanded={!isCollapsed}
                    onClick={() => toggleProjectGroup(group.workspacePath)}
                  >
                    <ChevronDownIcon />
                    <strong>{group.workspaceName}</strong>
                  </button>
                  {!isCollapsed ? (
                    <SessionList
                      sessions={group.sessions}
                      visibleSessionIds={visibleSidebarSessionIds}
                      selectedSessionId={selectedSidebarSessionId}
                      statuses={sidebarSessionStatuses}
                      onSelect={selectSidebarSession}
                      onOpenContextMenu={openSessionContextMenu}
                      editingSessionId={editingSessionId}
                      onStartRename={setEditingSessionId}
                      onCommitRename={commitInlineRename}
                      onCancelRename={() => setEditingSessionId(null)}
                      nested
                    />
                  ) : null}
                </div>
              )
            })}
          </section>

          <section className="sidebar-section" aria-label="Chats">
            <h1>Chats</h1>
            <SessionList
              sessions={chatSessions}
              visibleSessionIds={visibleSidebarSessionIds}
              selectedSessionId={selectedSidebarSessionId}
              statuses={sidebarSessionStatuses}
              onSelect={selectSidebarSession}
              onOpenContextMenu={openSessionContextMenu}
              editingSessionId={editingSessionId}
              onStartRename={setEditingSessionId}
              onCommitRename={commitInlineRename}
              onCancelRename={() => setEditingSessionId(null)}
            />
          </section>
        </div>

        <div className="settings-anchor">
          {isSettingsMenuOpen ? (
            <>
              <div
                className="settings-menu-backdrop"
                role="presentation"
                onMouseDown={() => setIsSettingsMenuOpen(false)}
              />
              <div className="settings-menu" role="menu">
                <div className="settings-menu-account">
                  <AccountIcon />
                  <span className="settings-menu-email">local@adame.app</span>
                  {/* Hidden admin button — invisible box, enables a future mode. */}
                  <button
                    type="button"
                    className="settings-admin-btn"
                    aria-label="Admin"
                    aria-pressed={isAdminMode}
                    onClick={() => {
                      setIsAdminMode(true)
                      setIsSettingsMenuOpen(false)
                    }}
                  />
                </div>
                <div className="settings-menu-divider" />
                <button
                  className="settings-menu-item"
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setSettingsTab('account')
                    setIsSettingsOpen(true)
                    setIsSettingsMenuOpen(false)
                  }}
                >
                  <AccountIcon />
                  <span>Account Setting</span>
                </button>
                <button
                  className="settings-menu-item"
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setSettingsTab('interface')
                    setIsSettingsOpen(true)
                    setIsSettingsMenuOpen(false)
                  }}
                >
                  <SettingsIcon />
                  <span>Interface Settings</span>
                  <span className="settings-menu-shortcut">⌘,</span>
                </button>
              </div>
            </>
          ) : null}
          <button
            className={isSettingsMenuOpen ? 'settings-button active' : 'settings-button'}
            type="button"
            aria-haspopup="menu"
            aria-expanded={isSettingsMenuOpen}
            onClick={() => setIsSettingsMenuOpen((open) => !open)}
          >
            <SettingsIcon />
            <span>Settings</span>
          </button>
        </div>
      </aside>

      {isSidebarAutoCollapsed ? (
        <div
          className={isSidebarOverlayOpen ? 'sidebar-overlay-backdrop open' : 'sidebar-overlay-backdrop'}
          role="presentation"
          onMouseDown={() => setIsSidebarOverlayOpen(false)}
        />
      ) : null}

      <button
        className="chrome-button right-bar-toggle"
        type="button"
        aria-label={isRightBarOpen ? 'Close right panel' : 'Open right panel'}
        aria-pressed={isRightBarOpen}
        onClick={toggleRightBar}
      >
        <RightBarIcon />
      </button>

      <section className="main-page" aria-label="Main workspace" ref={mainPageRef}>
        <header className="session-header">
          <div className="session-heading" />
          <div className="session-drag-fill" aria-hidden="true" />
          <div className="header-actions" aria-label="Toolbar">
            <SessionViewModeControl
              value={sessionViewMode}
              multiSessionAvailable={isMultiSessionViewAvailable}
              fourSessionAvailable={isFourSessionViewAvailable}
              onChange={setSessionViewMode}
            />
          </div>
        </header>

        {isConfigureOpen ? (
          <ConfigureView
            expandedCard={expandedConfigureCard}
            title={INITIAL_SOUL.title}
            body={soulBody}
            dirty={soulDirty}
            skills={skills}
            skillsLoading={skillsLoading}
            skillsError={skillsError}
            openSkillId={openSkillId}
            onRetrySkills={() => {
              setSkillsError(null)
              setSkillsLoadAttempt((attempt) => attempt + 1)
            }}
            onOpenCard={(card) => {
              if (card === 'skills' && expandedConfigureCard !== 'skills') {
                setOpenSkillId(null)
              }
              setExpandedConfigureCard(card)
            }}
            onClose={() => setExpandedConfigureCard(null)}
            onBodyChange={setSoulBody}
            onSave={() => setSavedSoulBody(soulBody)}
            onOpenSkill={(id) => setOpenSkillId((current) => (current === id ? null : id))}
            onImportSkill={async (path?: string) => {
              const skillsBridge = window.adame?.skills
              if (!skillsBridge?.importExisting || (path && !skillsBridge.importPath)) {
                const message = 'Skills import unavailable in this host.'
                setSkillsError(message)
                throw new Error(message)
              }
              setSkillsError(null)
              try {
                const item = path ? await skillsBridge.importPath(path) : await skillsBridge.importExisting()
                if (!item) return null
                setSkills((items) => [item, ...items.filter((skill) => skill.id !== item.id)])
                setOpenSkillId(item.id)
                return item
              } catch (error) {
                const message = error instanceof Error ? error.message : 'Failed to import skill'
                setSkillsError(message)
                throw error
              }
            }}
            onToggleSkill={(id, enabled) => {
              setSkills((items) => items.map((item) => (item.id === id ? { ...item, enabled } : item)))
              const skillsBridge = window.adame?.skills
              if (!skillsBridge) {
                setSkillsError('Skills API unavailable in this host.')
                return
              }
              void skillsBridge.update(id, { enabled }).catch((error) => {
                setSkillsError(error instanceof Error ? error.message : 'Failed to update skill')
              })
            }}
            onSaveSkillContent={(id, content) => {
              const skillsBridge = window.adame?.skills
              if (!skillsBridge) {
                setSkillsError('Skills API unavailable in this host.')
                return
              }
              void skillsBridge.update(id, { content }).then((item) => {
                setSkills((items) => items.map((skill) => (skill.id === id ? item : skill)))
              }).catch((error) => {
                setSkillsError(error instanceof Error ? error.message : 'Failed to save skill')
              })
            }}
            onRemoveSkill={async (id) => {
              const skillsBridge = window.adame?.skills
              if (!skillsBridge?.delete) {
                const message = 'Skills API unavailable in this host.'
                setSkillsError(message)
                throw new Error(message)
              }
              setSkillsError(null)
              try {
                await skillsBridge.delete(id)
                setSkills((items) => items.filter((skill) => skill.id !== id))
                setOpenSkillId(null)
              } catch (error) {
                const message = error instanceof Error ? error.message : 'Failed to remove skill'
                setSkillsError(message)
                throw error
              }
            }}
            onRestoreSkill={(id) => {
              const skillsBridge = window.adame?.skills
              if (!skillsBridge) {
                setSkillsError('Skills API unavailable in this host.')
                return
              }
              void skillsBridge.restore(id).then((item) => {
                setSkills((items) => items.map((skill) => (skill.id === id ? item : skill)))
              }).catch((error) => {
                setSkillsError(error instanceof Error ? error.message : 'Failed to restore skill')
              })
            }}
          />
        ) : (
          <div
            ref={mainContentRef}
            className={`main-content session-view-mode-${sessionViewMode}${
              singleViewEntering && sessionViewMode === 1 ? ' single-enter' : ''
            }`}
          >
            {visibleSessionSlots.map((sessionId, paneIndex) => renderSessionPane(sessionId, paneIndex))}
          </div>
        )}
        {terminals.length > 0 || isTerminalPanelClosing ? (
          <TerminalPanel
            terminals={terminals}
            activeId={activeTerminalId}
            closing={isTerminalPanelClosing}
            onActivate={setActiveTerminalId}
            onClose={closeTerminal}
            onClosePanel={closeTerminalPanel}
            onAdd={() => void openSessionTerminal(terminals.find((t) => t.id === activeTerminalId)?.cwd ?? null)}
            onResizeStart={startTerminalResize}
          />
        ) : null}
      </section>

      {/* Right bar — a multi-tab file/preview pane; mirrors the sidebar's dock/drawer. */}
      <aside className="right-bar" aria-label="Right panel">
        {isRightBarOpen ? (
          <div
            className="right-bar-resize"
            role="separator"
            aria-label="Resize panel"
            onMouseDown={startRightBarResize}
          />
        ) : null}
        {rightBarTabs.length > 0 ? (
          <RightPane
            tabs={rightBarTabs}
            activeId={activeRightBarTabId}
            focusedWebviewId={focusedWebviewTabId}
            onActivate={activateRightBarTab}
            onClose={closeRightBarTab}
            onWebviewFocus={(id) => setFocusedWebviewTabId(id)}
            onWebviewBlur={(id) => setFocusedWebviewTabId((current) => (current === id ? null : current))}
          />
        ) : (
          <div className="right-bar-empty">Open a file or preview from a result to view it here.</div>
        )}
      </aside>

      {rightBarIsOverlay ? (
        <div
          className={isRightBarDrawer ? 'rightbar-overlay-backdrop open' : 'rightbar-overlay-backdrop'}
          role="presentation"
          onMouseDown={() => setIsRightBarOpen(false)}
        />
      ) : null}


      {isSettingsOpen ? (
        <div className="modal-backdrop" role="presentation" onMouseDown={() => setIsSettingsOpen(false)}>
          <section
            className="settings-modal-v2"
            role="dialog"
            aria-modal="true"
            aria-label="Settings"
            onMouseDown={(event) => event.stopPropagation()}
          >
            <header className="settings-tabs-header">
              <div className="settings-tabs">
                <button
                  type="button"
                  className={settingsTab === 'account' ? 'settings-tab active' : 'settings-tab'}
                  onClick={() => setSettingsTab('account')}
                >
                  Account
                </button>
                <button
                  type="button"
                  className={settingsTab === 'interface' ? 'settings-tab active' : 'settings-tab'}
                  onClick={() => setSettingsTab('interface')}
                >
                  Interface
                </button>
              </div>
              <button className="close-button" type="button" aria-label="Close settings" onClick={() => setIsSettingsOpen(false)}>
                <CloseIcon />
              </button>
            </header>

            {settingsTab === 'interface' ? (
              <InterfaceSettings />
            ) : (
              <form onSubmit={saveAccountSettings} className="settings-scroll" id="account-settings-form">
                <section className="iface-group">
                  <div className="iface-group-title provider-group-title">
                    <span>OpenAI</span>
                    {openAiOAuthStatus?.connected ? (
                      <button
                        className="oauth-button disconnect"
                        type="button"
                        onClick={() => void disconnectOpenAiOAuth()}
                      >
                        Disconnect
                      </button>
                    ) : (
                      <button
                        className="oauth-button"
                        type="button"
                        disabled={isConnectingOpenAiOAuth}
                        onClick={() => void connectOpenAiOAuth()}
                      >
                        {isConnectingOpenAiOAuth ? 'Waiting for browser…' : 'Sign in with ChatGPT'}
                      </button>
                    )}
                  </div>
                  <div className="account-form">
                    <label className="iface-row" htmlFor="openai-api-key">
                      <span className="iface-row-label">API key</span>
                      <input
                        id="openai-api-key"
                        className="iface-font-input"
                        type="text"
                        value={apiKeyInput}
                        onChange={(event) => setApiKeyInput(event.target.value)}
                        placeholder={apiKeyStatus?.maskedKey ?? 'sk-...'}
                        autoComplete="off"
                      />
                    </label>
                    <p className="account-status">
                      {openAiOAuthStatus?.connected
                        ? `Signed in with ChatGPT${openAiOAuthStatus.planType ? ` (${openAiOAuthStatus.planType})` : ''}. This supersedes the API key below.`
                        : apiKeyStatus?.configured
                          ? `Configured from ${apiKeyStatus.source}.`
                          : 'No API key configured.'}
                    </p>
                  </div>
                </section>
                <section className="iface-group">
                  <h3 className="iface-group-title">Anthropic</h3>
                  <div className="account-form">
                    <label className="iface-row" htmlFor="anthropic-api-key">
                      <span className="iface-row-label">API key</span>
                      <input
                        id="anthropic-api-key"
                        className="iface-font-input"
                        type="text"
                        value={anthropicApiKeyInput}
                        onChange={(event) => setAnthropicApiKeyInput(event.target.value)}
                        placeholder={anthropicApiKeyStatus?.maskedKey ?? 'sk-ant-...'}
                        autoComplete="off"
                      />
                    </label>
                    <p className="account-status">
                      {anthropicApiKeyStatus?.configured
                        ? `Configured from ${anthropicApiKeyStatus.source}.`
                        : 'No API key configured.'}
                    </p>
                  </div>
                </section>
                <section className="iface-group">
                  <h3 className="iface-group-title">DeepSeek</h3>
                  <div className="account-form">
                    <label className="iface-row" htmlFor="deepseek-api-key">
                      <span className="iface-row-label">API key</span>
                      <input
                        id="deepseek-api-key"
                        className="iface-font-input"
                        type="text"
                        value={deepSeekApiKeyInput}
                        onChange={(event) => setDeepSeekApiKeyInput(event.target.value)}
                        placeholder={deepSeekApiKeyStatus?.maskedKey ?? 'sk-...'}
                        autoComplete="off"
                      />
                    </label>
                    <p className="account-status">
                      {deepSeekApiKeyStatus?.configured
                        ? `Configured from ${deepSeekApiKeyStatus.source}.`
                        : 'No API key configured.'}
                    </p>
                  </div>
                </section>
                <section className="iface-group">
                  <h3 className="iface-group-title">Local</h3>
                  <div className="account-form">
                    <label className="iface-row" htmlFor="local-base-url">
                      <span className="iface-row-label">Base URL</span>
                      <input
                        id="local-base-url"
                        className="iface-font-input"
                        type="text"
                        value={localBaseUrlInput}
                        onChange={(event) => setLocalBaseUrlInput(event.target.value)}
                        placeholder="http://localhost:11434"
                        autoComplete="off"
                        spellCheck={false}
                      />
                    </label>
                    <label className="iface-row" htmlFor="local-model">
                      <span className="iface-row-label">Model</span>
                      <input
                        id="local-model"
                        className="iface-font-input"
                        type="text"
                        value={localModelInput}
                        onChange={(event) => setLocalModelInput(event.target.value)}
                        placeholder="qwen3:8b"
                        autoComplete="off"
                        spellCheck={false}
                      />
                    </label>
                    <p className="account-status">
                      {localProviderSettings?.baseUrl
                        ? localProviderSettings.model
                          ? `Ready: ${localProviderSettings.model} at ${localProviderSettings.baseUrl}.`
                          : 'Base URL saved — enter a model to finish setup.'
                        : 'Not configured. A Base URL and model are required.'}
                    </p>
                    <p className="account-status">
                      Heads up: local models need function/tool-calling support for Adame&apos;s full agent behavior.
                      Models without it may answer in plain text instead of using tools.
                    </p>
                  </div>
                </section>
                {settingsMessage ? <p className="settings-message">{settingsMessage}</p> : null}
                {settingsError ? <p className="settings-error">{settingsError}</p> : null}
                <div className="iface-save-wrap">
                  <button
                    className={accountSettingsSaved ? 'iface-save saved' : 'iface-save'}
                    type="submit"
                    disabled={!accountSettingsDirty}
                    aria-label={accountSettingsSaved ? 'Saved' : 'Save'}
                  >
                    {accountSettingsSaved ? <CheckIcon /> : 'Save'}
                  </button>
                </div>
              </form>
            )}
          </section>
        </div>
      ) : null}

      {isAdminMode ? (
        <>
          <AdminInspectOverlay />
          <AdminPanel onClose={() => setIsAdminMode(false)} />
        </>
      ) : null}

      {expandedRun
        ? (() => {
            const run = (runsBySession[expandedRun.sessionId] ?? []).find(
              (candidate) => candidate.turnId === expandedRun.turnId
            )
            return run ? <RunGraphPopup run={run} onClose={() => setExpandedRun(null)} /> : null
          })()
        : null}

      {sessionContextMenu ? (
        <SessionContextMenu
          x={sessionContextMenu.x}
          y={sessionContextMenu.y}
          pinned={Boolean(sessions.find((session) => session.id === sessionContextMenu.sessionId)?.pinnedAt)}
          onPin={() => togglePinnedSession(sessionContextMenu.sessionId)}
          onRename={() => startRenamingSession(sessionContextMenu.sessionId)}
          onDelete={() => deleteSession(sessionContextMenu.sessionId)}
        />
      ) : null}

      {imageContextMenu ? (
        <div
          className="session-context-menu"
          style={{ left: imageContextMenu.x, top: imageContextMenu.y }}
          role="menu"
          onMouseDown={(event) => event.stopPropagation()}
        >
          <button
            type="button"
            role="menuitem"
            onClick={() => {
              void window.adame?.artifacts.open(imageContextMenu.path)
              setImageContextMenu(null)
            }}
          >
            open image
          </button>
          <button
            type="button"
            role="menuitem"
            onClick={() => {
              void window.adame?.artifacts.revealInFolder(imageContextMenu.path)
              setImageContextMenu(null)
            }}
          >
            open folder
          </button>
        </div>
      ) : null}

      {renameSession ? (
        <div className="modal-backdrop" role="presentation" onMouseDown={() => setRenameSession(null)}>
          <section
            className="settings-modal rename-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="rename-session-title"
            onMouseDown={(event) => event.stopPropagation()}
          >
            <header className="modal-header">
              <div>
                <h2 id="rename-session-title">Rename session</h2>
              </div>
              <button className="close-button" type="button" aria-label="Close rename dialog" onClick={() => setRenameSession(null)}>
                <CloseIcon />
              </button>
            </header>

            <form onSubmit={submitSessionRename} className="settings-form">
              <label htmlFor="session-name">Name</label>
              <input
                id="session-name"
                type="text"
                value={renameSession.title}
                onChange={(event) => setRenameSession((current) => (current ? { ...current, title: event.target.value } : current))}
                autoFocus
              />
              {renameError ? <div className="settings-error">{renameError}</div> : null}
              <div className="modal-actions">
                <button className="secondary-button" type="button" onClick={() => setRenameSession(null)}>
                  Cancel
                </button>
                <button className="primary-button" type="submit">
                  Save
                </button>
              </div>
            </form>
          </section>
        </div>
      ) : null}
    </main>
  )
}


function UserMessageActions({
  text,
  message,
  versionNavigation,
  onCopy,
  onChange,
  onSwitchVersion
}: {
  text: string
  message: RenderMessage
  versionNavigation: UserMessageVersionNavigation | null
  onCopy: (text: string) => void
  onChange: (message: RenderMessage, text: string) => void
  onSwitchVersion: (sessionId: string) => void
}): ReactElement {
  const [copied, setCopied] = useState(false)
  const totalVersions = versionNavigation?.sessionIds.length ?? 0
  const currentIndex = versionNavigation?.currentIndex ?? 0
  const goToVersion = (offset: -1 | 1): void => {
    if (!versionNavigation) {
      return
    }
    const nextIndex = currentIndex + offset
    const nextSessionId = versionNavigation.sessionIds[nextIndex]
    if (nextSessionId) {
      onSwitchVersion(nextSessionId)
    }
  }

  return (
    <div className="user-message-actions">
      {versionNavigation && totalVersions > 1 ? (
        <div className="user-message-version-picker" aria-label="Conversation versions">
          <button
            type="button"
            className="user-message-action-button"
            aria-label="Previous version"
            disabled={currentIndex <= 0}
            onClick={() => goToVersion(-1)}
          >
            <ChevronLeftIcon />
          </button>
          <span>
            {currentIndex + 1} / {totalVersions}
          </span>
          <button
            type="button"
            className="user-message-action-button"
            aria-label="Next version"
            disabled={currentIndex >= totalVersions - 1}
            onClick={() => goToVersion(1)}
          >
            <ChevronRightIcon />
          </button>
        </div>
      ) : null}
      <button
        type="button"
        className="user-message-action-button"
        aria-label="Copy message"
        title={copied ? 'Copied' : 'Copy message'}
        onClick={() => {
          onCopy(text)
          setCopied(true)
          window.setTimeout(() => setCopied(false), 1200)
        }}
      >
        <CopyIcon />
      </button>
      <button
        type="button"
        className="user-message-action-button"
        aria-label="Change message"
        title="Change message"
        onClick={() => onChange(message, text)}
      >
        <EditIcon />
      </button>
    </div>
  )
}

function UserMessageBubble({ text }: { text: string }): ReactElement {
  const contentRef = useRef<HTMLDivElement | null>(null)
  const [expanded, setExpanded] = useState(false)
  const [canExpand, setCanExpand] = useState(() => shouldCollapseUserMessage(text))

  useEffect(() => {
    setExpanded(false)
  }, [text])

  useEffect(() => {
    const element = contentRef.current
    if (!element) {
      return
    }

    const updateCanExpand = (): void => {
      const lineHeight = Number.parseFloat(window.getComputedStyle(element).lineHeight)
      const collapsedHeight = (Number.isFinite(lineHeight) ? lineHeight : 28) * USER_MESSAGE_COLLAPSED_LINES
      setCanExpand(element.scrollHeight > collapsedHeight + 2)
    }

    updateCanExpand()
    const observer = new ResizeObserver(updateCanExpand)
    observer.observe(element)
    return () => observer.disconnect()
  }, [text])

  const className = [
    'user-message-bubble',
    canExpand ? 'collapsible' : null,
    canExpand && !expanded ? 'collapsed' : null,
    canExpand && expanded ? 'expanded' : null
  ]
    .filter(Boolean)
    .join(' ')

  return (
    <div className={className}>
      <div className="user-message-bubble-content" ref={contentRef}>
        {text}
      </div>
      {canExpand ? (
        <button
          className="user-message-expand-button"
          type="button"
          aria-expanded={expanded}
          aria-label={expanded ? 'Collapse message' : 'Expand message'}
          title={expanded ? 'Collapse message' : 'Expand message'}
          onClick={() => setExpanded((current) => !current)}
        >
          <ChevronDownIcon />
          <span>{expanded ? 'Collapse' : 'Expand'}</span>
        </button>
      ) : null}
    </div>
  )
}

function shouldCollapseUserMessage(text: string): boolean {
  const explicitLines = text.split(/\r\n|\r|\n/).length
  const wrappedLineEstimate = Math.ceil(text.length / 72)
  return Math.max(explicitLines, wrappedLineEstimate) > USER_MESSAGE_COLLAPSED_LINES
}

function WorkspacePicker({
  workspaces,
  currentPath,
  search,
  onSearchChange,
  onSelect,
  onAdd,
  onClear
}: {
  workspaces: WorkspaceContext[]
  currentPath: string | null
  search: string
  onSearchChange: (value: string) => void
  onSelect: (workspacePath: string) => void
  onAdd: () => void
  onClear: () => void
}): ReactElement {
  return (
    <div className="workspace-picker" role="dialog" aria-label="Choose workspace">
      <label className="workspace-search">
        <SearchIcon />
        <input
          value={search}
          onChange={(event) => onSearchChange(event.target.value)}
          placeholder="Search projects"
          autoFocus
        />
      </label>

      <div className="workspace-picker-list">
        {workspaces.map((workspace) =>
          workspace.path ? (
            <button
              className={workspace.path === currentPath ? 'workspace-picker-item active' : 'workspace-picker-item'}
              type="button"
              key={workspace.path}
              title={workspace.path}
              onClick={() => onSelect(workspace.path as string)}
            >
              <FolderIcon />
              <span>{workspace.name ?? workspace.path}</span>
              {workspace.path === currentPath ? <CheckIcon /> : null}
            </button>
          ) : null
        )}
      </div>

      <div className="workspace-picker-actions">
        <button className="workspace-picker-item" type="button" onClick={onAdd}>
          <FolderPlusIcon />
          <span>Add new project</span>
        </button>
        <button className="workspace-picker-item" type="button" onClick={onClear}>
          <FolderOffIcon />
          <span>Don't work in a project</span>
        </button>
      </div>
    </div>
  )
}

function SkillSlashPicker({
  skills,
  activeIndex,
  emptyLabel,
  onHover,
  onSelect
}: {
  skills: SkillConfigItem[]
  activeIndex: number
  emptyLabel: string | null
  onHover: (index: number) => void
  onSelect: (skill: SkillConfigItem) => void
}): ReactElement {
  return (
    <div
      className="skill-slash-picker model-menu"
      role="listbox"
      aria-label="Call Skill"
      onMouseLeave={() => onHover(-1)}
    >
      <div className="skill-slash-list">
        {skills.length === 0 && emptyLabel ? <div className="skill-slash-empty">{emptyLabel}</div> : null}
        {skills.map((skill, index) => (
          <button
            className={index === activeIndex ? 'model-menu-item skill-slash-item active' : 'model-menu-item skill-slash-item'}
            type="button"
            key={skill.id}
            title={skill.description || skill.name}
            onMouseEnter={() => onHover(index)}
            onMouseDown={(event) => event.preventDefault()}
            onClick={() => onSelect(skill)}
            role="option"
            aria-selected={index === activeIndex}
          >
            <span className="model-menu-name">{skill.name}</span>
          </button>
        ))}
      </div>
    </div>
  )
}

function SessionList({
  sessions,
  visibleSessionIds,
  selectedSessionId,
  statuses,
  onSelect,
  onOpenContextMenu,
  editingSessionId,
  onStartRename,
  onCommitRename,
  onCancelRename,
  nested = false
}: {
  sessions: SessionSummary[]
  visibleSessionIds: string[]
  selectedSessionId: string | null
  statuses: Record<string, 'running' | 'unseen' | 'idle'>
  onSelect: (sessionId: string) => void
  onOpenContextMenu: (sessionId: string, event: MouseEvent<HTMLButtonElement>) => void
  editingSessionId: string | null
  onStartRename: (sessionId: string) => void
  onCommitRename: (sessionId: string, title: string) => void
  onCancelRename: () => void
  nested?: boolean
}): ReactElement {
  return (
    <div className={nested ? 'session-list nested' : 'session-list'}>
      {sessions.map((session) => {
        const isSelected = session.id === selectedSessionId
        const isVisible = visibleSessionIds.includes(session.id)
        const className = isSelected ? 'session-item selected' : isVisible ? 'session-item visible' : 'session-item'
        const status = statuses[session.id] ?? 'idle'

        // Editing this one: swap the button for a row hosting a text input. (An input
        // inside a <button> is invalid and steals/loses focus — the likely earlier bug.)
        if (session.id === editingSessionId) {
          return (
            <div className={`${className} editing`} key={session.id}>
              <span className={`session-dot ${status}`} aria-hidden="true" />
              <SessionTitleEditor
                initial={session.title ?? ''}
                onCommit={(title) => onCommitRename(session.id, title)}
                onCancel={onCancelRename}
              />
            </div>
          )
        }

        return (
          <button
            className={className}
            type="button"
            key={session.id}
            onClick={() => onSelect(session.id)}
            onDoubleClick={() => onStartRename(session.id)}
            onContextMenu={(event) => onOpenContextMenu(session.id, event)}
          >
            <span className={`session-dot ${status}`} aria-hidden="true" />
            <span className={status === 'idle' ? 'session-item-title' : 'session-item-title active'}>
              {session.title ?? firstLine(session.id)}
            </span>
          </button>
        )
      })}
    </div>
  )
}

// Uncontrolled title input for inline rename. A guard ref makes Enter, Escape, and blur
// each fire their action exactly once — so Escape (which removes the input and triggers a
// blur) cancels cleanly instead of committing the edited text.
function SessionTitleEditor({
  initial,
  onCommit,
  onCancel
}: {
  initial: string
  onCommit: (title: string) => void
  onCancel: () => void
}): ReactElement {
  const doneRef = useRef(false)
  return (
    <input
      className="session-item-edit"
      autoFocus
      defaultValue={initial}
      aria-label="Session title"
      onMouseDown={(event) => event.stopPropagation()}
      onFocus={(event) => event.currentTarget.select()}
      onKeyDown={(event) => {
        if (event.key === 'Enter') {
          event.preventDefault()
          if (doneRef.current) return
          doneRef.current = true
          onCommit(event.currentTarget.value)
        } else if (event.key === 'Escape') {
          event.preventDefault()
          doneRef.current = true // suppress the blur that follows input removal
          onCancel()
        }
      }}
      onBlur={(event) => {
        if (doneRef.current) return
        doneRef.current = true
        onCommit(event.currentTarget.value)
      }}
    />
  )
}

function SessionContextMenu({
  x,
  y,
  pinned,
  onPin,
  onRename,
  onDelete
}: {
  x: number
  y: number
  pinned: boolean
  onPin: () => void
  onRename: () => void
  onDelete: () => void
}): ReactElement {
  // First click arms the delete (the label swaps to a red confirm); only the
  // second click actually deletes.
  const [confirmingDelete, setConfirmingDelete] = useState(false)
  return (
    <div className="session-context-menu" style={{ left: x, top: y }} role="menu" onMouseDown={(event) => event.stopPropagation()}>
      <button type="button" role="menuitem" onClick={onPin}>
        {pinned ? 'unpin' : 'pin'}
      </button>
      <button type="button" role="menuitem" onClick={onRename}>
        rename
      </button>
      <button
        type="button"
        role="menuitem"
        className={confirmingDelete ? 'menu-delete confirming' : 'menu-delete'}
        onClick={() => (confirmingDelete ? onDelete() : setConfirmingDelete(true))}
      >
        <span className="menu-delete-default">delete</span>
        <span className="menu-delete-confirm" aria-hidden={!confirmingDelete}>
          Bye fr
        </span>
      </button>
    </div>
  )
}

function SessionViewModeControl({
  value,
  multiSessionAvailable,
  fourSessionAvailable,
  onChange
}: {
  value: SessionViewMode
  multiSessionAvailable: boolean
  fourSessionAvailable: boolean
  onChange: (mode: SessionViewMode) => void
}): ReactElement {
  return (
    <div className="session-view-control" role="group" aria-label="Session view count">
      {SESSION_VIEW_MODES.map((mode) => {
        const disabled = (mode !== 1 && !multiSessionAvailable) || (mode === 4 && !fourSessionAvailable)
        return (
          <button
            className={value === mode ? 'view-mode-button active' : 'view-mode-button'}
            type="button"
            key={mode}
            disabled={disabled}
            aria-label={`${mode} session view`}
            aria-pressed={value === mode}
            onClick={() => onChange(mode)}
          >
            <ViewModeIcon mode={mode} />
          </button>
        )
      })}
    </div>
  )
}

function ChatMessageView({
  message,
  run,
  reasoning,
  runCollapsed,
  gallery,
  outputFiles,
  sandboxPath,
  versionNavigation,
  isDimmed,
  isEditingTarget,
  onCopyUserText,
  onChangeUserMessage,
  onSwitchVersion,
  onOpenArtifact,
  onImageContextMenu,
  onQueueImage,
  onPreviewAttachment,
  onOpenFile,
  onOpenUrl,
  onToggleRun,
  onExpandRun,
  onEnsureDetail
}: {
  message: RenderMessage
  run: RunCanvasState | null
  reasoning: Record<string, string>
  runCollapsed: boolean
  gallery: LiveGalleryState | null
  outputFiles: OutputFile[] | null
  sandboxPath: string | null
  versionNavigation: UserMessageVersionNavigation | null
  isDimmed: boolean
  isEditingTarget: boolean
  onCopyUserText: (text: string) => void
  onChangeUserMessage: (message: RenderMessage, text: string) => void
  onSwitchVersion: (sessionId: string) => void
  onOpenArtifact: (path: string) => void
  onImageContextMenu: (path: string, event: MouseEvent<HTMLElement>) => void
  onQueueImage: (path: string) => void
  onPreviewAttachment: (path: string, name: string) => void
  onOpenFile: (path: string, name: string, turnId: string) => void
  onOpenUrl: (url: string) => void
  onToggleRun: () => void
  onExpandRun: () => void
  onEnsureDetail: () => void
}): ReactElement {
  const messageClassName = [
    'chat-message',
    message.role,
    message.pending ? 'pending' : null,
    isDimmed ? 'history-dimmed' : null,
    isEditingTarget ? 'editing-target' : null
  ]
    .filter(Boolean)
    .join(' ')

  if (message.role === 'user') {
    const { text, attachments } = parseUserMessageContent(message.content)
    return (
      <article className={messageClassName}>
        {attachments.length > 0 ? (
          <div className="attachment-pills">
            {attachments.map((attachment) => (
              <button
                key={attachment.path}
                type="button"
                className="attachment-pill"
                title={attachment.name}
                onClick={() => onPreviewAttachment(attachment.path, attachment.name)}
              >
                <FileIcon />
                <span className="attachment-pill-name">{attachment.name}</span>
              </button>
            ))}
          </div>
        ) : null}
        {text ? <UserMessageBubble text={text} /> : null}
        {text && !message.pending ? (
          <UserMessageActions
            text={text}
            message={message}
            versionNavigation={versionNavigation}
            onCopy={onCopyUserText}
            onChange={onChangeUserMessage}
            onSwitchVersion={onSwitchVersion}
          />
        ) : null}
      </article>
    )
  }

  if (message.role === 'assistant') {
    const images = gallery ? gallery.images.filter((a) => a.mimeType.startsWith('image/')) : []
    const files = gallery ? gallery.images.filter((a) => !a.mimeType.startsWith('image/')) : []
    // Use the gallery for batches (total > 1); a single image stays a lone figure.
    const showGallery = Boolean(gallery) && ((gallery?.total ?? 1) > 1 || images.length > 1)
    // Hide any artifact paths/filenames the model echoed in prose — the files are
    // already shown inline (image figures + the output-file cards below). Feed both
    // the tool-result gallery and the curated output files into the stripper.
    const echoTokens = [
      ...(gallery?.images ?? []).flatMap(
        (a) => [a.path, a.thumbPath, a.name].filter(Boolean) as string[]
      ),
      ...(outputFiles ?? []).flatMap((f) => [f.path, f.name].filter(Boolean))
    ]
    const text = stripArtifactReferences(message.content, echoTokens)
    const previewUrls = extractLocalUrls(text)
    return (
      <article className={messageClassName}>
        {run ? <ReasoningPanel run={run} reasoning={reasoning} answerStarted={Boolean(text && text.trim() && !message.pending)} /> : null}
        {/* While the turn is still running, mid-stream model narration (the "I'll do X, then
            Y" preamble before tool calls) lands in this draft. Hide it until the turn
            finishes — final fires before run_completed, so by the time pending clears the
            draft already holds the real answer — leaving only reasoning + canvas live. */}
        {text && !message.pending ? (
          <div className="assistant-message-content md-render">
            <ReactMarkdown remarkPlugins={[remarkGfm]} components={MARKDOWN_COMPONENTS}>{text}</ReactMarkdown>
          </div>
        ) : null}
        {showGallery && gallery ? (
          <ImageGallery
            images={images}
            total={gallery.total}
            waveSize={gallery.waveSize}
            running={gallery.running}
            onOpen={onOpenArtifact}
            onContextMenu={onImageContextMenu}
            onQueue={onQueueImage}
          />
        ) : images.length === 1 ? (
          <div className="artifact-images">
            <ArtifactImage
              path={images[0].path}
              name={images[0].name}
              onContextMenu={onImageContextMenu}
              onQueue={onQueueImage}
            />
          </div>
        ) : null}
        {files.length > 0 ? (
          <div className="artifact-images">
            {files.map((artifact) => (
              <ArtifactFile key={artifact.path} artifact={artifact} />
            ))}
          </div>
        ) : null}
        {previewUrls.length > 0 ? (
          <div className="output-files">
            {previewUrls.map((url) => (
              <PreviewCard key={url} url={url} onOpen={() => onOpenUrl(url)} />
            ))}
          </div>
        ) : null}
        {outputFiles && outputFiles.length > 0 ? (
          <OutputFileList files={outputFiles} sandboxPath={sandboxPath} onOpenFile={onOpenFile} />
        ) : null}
        {run ? (
          <RunCanvas
            run={run}
            collapsed={runCollapsed}
            onToggle={onToggleRun}
            onExpand={onExpandRun}
            onEnsureDetail={onEnsureDetail}
          />
        ) : null}
      </article>
    )
  }

  return (
    <article className="chat-message assistant">
      <div className="assistant-message-content">{message.content}</div>
    </article>
  )
}

// Generated files (images, audio, …) come back as structured artifacts in tool
// results — keyed by turn — so we render them directly rather than scraping file
// paths out of prose (which breaks on paths with spaces, e.g. "Application Support").
interface RenderedArtifact {
  path: string
  name: string
  mimeType: string
  thumbPath?: string
  index?: number
}

function toRenderedArtifact(candidate: unknown): RenderedArtifact | null {
  if (!candidate || typeof candidate !== 'object') {
    return null
  }
  const record = candidate as Record<string, unknown>
  if (typeof record.path !== 'string') {
    return null
  }
  return {
    path: record.path,
    name: typeof record.name === 'string' ? record.name : record.path.split('/').pop() ?? 'file',
    mimeType: typeof record.mimeType === 'string' ? record.mimeType : '',
    thumbPath: typeof record.thumbPath === 'string' ? record.thumbPath : undefined,
    index: typeof record.index === 'number' ? record.index : undefined
  }
}

// The model often echoes a generated file's path in its reply; since the image is
// rendered inline, strip those path/name references from the displayed text.
function stripArtifactReferences(content: string, tokens: string[]): string {
  if (!content || tokens.length === 0) {
    return content
  }
  let cleaned = content
  for (const token of tokens) {
    if (!token) continue
    const escaped = token.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
    // Remove the token and any wrapping backticks/quotes around it.
    cleaned = cleaned.replace(new RegExp('[`\'"]?\\s*' + escaped + '\\s*[`\'"]?', 'g'), '')
  }
  // Tidy up: drop list bullets (•, -, 1.) left empty once their filename was removed,
  // trim trailing whitespace, collapse blank runs, and a dangling trailing colon.
  return cleaned
    .replace(/^[ \t]*(?:[-*+]|\d+[.)])[ \t]*$/gm, '')
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .replace(/:\s*$/, '')
    .trim()
}

function collectArtifactsByTurn(messages: ChatMessage[]): Map<string, RenderedArtifact[]> {
  const byTurn = new Map<string, RenderedArtifact[]>()
  const consider = (candidate: unknown, into: RenderedArtifact[]): void => {
    const artifact = toRenderedArtifact(candidate)
    if (artifact) into.push(artifact)
  }
  for (const message of messages) {
    if (message.role !== 'tool' || !message.turnId || !message.content) {
      continue
    }
    let parsed: unknown
    try {
      parsed = JSON.parse(message.content)
    } catch {
      continue
    }
    const found: RenderedArtifact[] = []
    const root = parsed as Record<string, unknown> | null
    if (root && Array.isArray(root.artifacts)) {
      for (const entry of root.artifacts) consider(entry, found)
    }
    if (root) consider(root.artifact, found)
    if (found.length > 0) {
      const list = byTurn.get(message.turnId) ?? []
      list.push(...found)
      byTurn.set(message.turnId, list)
    }
  }
  return byTurn
}

function ArtifactImage({
  path,
  name,
  onContextMenu,
  onQueue
}: {
  path: string
  name: string
  onContextMenu?: (path: string, event: MouseEvent<HTMLElement>) => void
  onQueue?: (path: string) => void
}): ReactElement | null {
  const [dataUrl, setDataUrl] = useState<string | null>(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    let cancelled = false
    const bridge = window.adame
    if (!bridge) {
      setFailed(true)
      return
    }
    bridge.artifacts
      .read(path)
      .then((result) => {
        if (!cancelled) setDataUrl(result.dataUrl)
      })
      .catch(() => {
        if (!cancelled) setFailed(true)
      })
    return () => {
      cancelled = true
    }
  }, [path])

  if (failed) {
    return (
      <figure className="artifact-image failed">
        <figcaption>Could not load {name}</figcaption>
      </figure>
    )
  }
  if (!dataUrl) {
    return <div className="artifact-image loading">Loading image…</div>
  }
  return (
    <figure className="artifact-image">
      <span className="artifact-image-frame">
        <img
          src={dataUrl}
          alt={name}
          onClick={() => void window.adame?.artifacts.open(path)}
          onContextMenu={onContextMenu ? (event) => onContextMenu(path, event) : undefined}
        />
        {onQueue ? (
          <span
            className="artifact-image-queue"
            role="button"
            tabIndex={-1}
            onClick={(event) => {
              event.stopPropagation()
              onQueue(path)
            }}
          >
            queue
          </span>
        ) : null}
      </span>
      <figcaption>{name}</figcaption>
    </figure>
  )
}

function ArtifactFile({ artifact }: { artifact: RenderedArtifact }): ReactElement {
  return (
    <button
      type="button"
      className="artifact-file"
      title={artifact.path}
      onClick={() => void window.adame?.artifacts.open(artifact.path)}
    >
      <FileIcon />
      <span>{artifact.name}</span>
    </button>
  )
}

// Group curated output files by the turn that produced them (for per-message render).
function groupOutputFiles(files: OutputFile[]): Record<string, OutputFile[]> {
  const byTurn: Record<string, OutputFile[]> = {}
  for (const file of files) {
    if (!file.turnId) continue
    ;(byTurn[file.turnId] ??= []).push(file)
  }
  return byTurn
}

// Merge a live output_files event into existing turn files, de-duplicating by path.
function mergeOutputFiles(existing: OutputFile[] | undefined, incoming: OutputFile[]): OutputFile[] {
  const byPath = new Map<string, OutputFile>()
  for (const file of existing ?? []) byPath.set(file.path, file)
  for (const file of incoming) byPath.set(file.path, file)
  return [...byPath.values()]
}

const FILE_TYPE_LABELS: Record<string, string> = {
  csv: 'Spreadsheet', tsv: 'Spreadsheet', xlsx: 'Spreadsheet', xls: 'Spreadsheet',
  json: 'Data', xml: 'Data', yaml: 'Data', yml: 'Data',
  pdf: 'Document', doc: 'Document', docx: 'Document', rtf: 'Document',
  txt: 'Text', md: 'Markdown',
  pptx: 'Presentation', ppt: 'Presentation',
  zip: 'Archive', tar: 'Archive', gz: 'Archive', tgz: 'Archive',
  py: 'Code', js: 'Code', ts: 'Code', tsx: 'Code', jsx: 'Code', html: 'Code', css: 'Code', sh: 'Code'
}

function fileExtension(name: string): string {
  const dot = name.lastIndexOf('.')
  return dot > 0 ? name.slice(dot + 1).toLowerCase() : ''
}

function fileTypeLabel(file: OutputFile): string {
  const ext = fileExtension(file.name)
  if (ext && FILE_TYPE_LABELS[ext]) return FILE_TYPE_LABELS[ext]
  const top = file.mimeType ? file.mimeType.split('/')[0] : ''
  if (top === 'text') return 'Text'
  if (top === 'audio') return 'Audio'
  if (top === 'video') return 'Video'
  return 'File'
}

// Pull localhost dev-server URLs out of an assistant reply so we can offer a live
// preview in the right bar (e.g. "Open: http://localhost:3000").
const LOCAL_URL_PATTERN = /https?:\/\/(?:localhost|127\.0\.0\.1)(?::\d+)?(?:\/[^\s)\]]*)?/gi

function extractLocalUrls(text: string): string[] {
  const found = text.match(LOCAL_URL_PATTERN)
  if (!found) return []
  const seen = new Set<string>()
  const urls: string[] = []
  for (const raw of found) {
    const url = raw.replace(/[.,)]+$/, '')
    if (!seen.has(url)) {
      seen.add(url)
      urls.push(url)
    }
  }
  return urls
}

// A card for a live local URL the agent started; opens it in the right-bar webview.
function PreviewCard({ url, onOpen }: { url: string; onOpen: () => void }): ReactElement {
  return (
    <div
      className="output-file-card preview-card"
      role="button"
      tabIndex={0}
      title={url}
      onClick={onOpen}
      onKeyDown={(event) => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault()
          onOpen()
        }
      }}
    >
      <span className="output-file-icon">
        <GlobeIcon />
      </span>
      <div className="output-file-meta">
        <span className="output-file-name">{url.replace(/^https?:\/\//, '')}</span>
        <span className="output-file-sub">Live preview</span>
      </div>
    </div>
  )
}

// Cards for the turn's deliverable files: file icon + name + "Type · EXT" + actions.
// Rendered beneath the assistant text and above the run pill.
function OutputFileList({
  files,
  sandboxPath,
  onOpenFile
}: {
  files: OutputFile[]
  sandboxPath: string | null
  onOpenFile: (path: string, name: string, turnId: string) => void
}): ReactElement {
  return (
    <div className="output-files">
      {files.map((file) => (
        <OutputFileCard key={file.path} file={file} onOpen={() => onOpenFile(file.path, file.name, file.turnId)} />
      ))}
      {sandboxPath ? (
        <button
          type="button"
          className="output-sandbox-link"
          title={sandboxPath}
          onClick={() => void window.adame?.artifacts.revealInFolder(sandboxPath)}
        >
          <FolderIcon />
          <span>Open sandbox</span>
        </button>
      ) : null}
    </div>
  )
}

function OutputFileCard({ file, onOpen }: { file: OutputFile; onOpen: () => void }): ReactElement {
  const ext = fileExtension(file.name)
  const label = fileTypeLabel(file)
  // The whole card opens the file in the right-bar viewer; the bare folder icon
  // reveals it in the session folder.
  return (
    <div
      className="output-file-card"
      role="button"
      tabIndex={0}
      title={file.path}
      onClick={onOpen}
      onKeyDown={(event) => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault()
          onOpen()
        }
      }}
    >
      <span className="output-file-icon">
        <FileIcon />
      </span>
      <div className="output-file-meta">
        <span className="output-file-name">{file.name}</span>
        <span className="output-file-sub">{label}{ext ? ` · ${ext.toUpperCase()}` : ''}</span>
      </div>
      <button
        type="button"
        className="output-file-folder"
        aria-label="Open folder"
        title="Open folder"
        onClick={(event) => {
          event.stopPropagation()
          void window.adame?.artifacts.revealInFolder(file.path)
        }}
      >
        <FolderIcon />
      </button>
    </div>
  )
}

// Merge the live (in-progress) gallery with the persisted (reloaded) one for a turn.
function buildGalleryView(
  live: LiveGalleryState | undefined,
  persisted: RenderedArtifact[] | undefined
): LiveGalleryState | null {
  const persistedList = persisted ?? []
  const images = live && live.images.length > 0 ? live.images : persistedList
  if (images.length === 0) {
    return null
  }
  return {
    images,
    total: live?.total ?? images.length,
    waveSize: live?.waveSize ?? 1,
    running: live?.running ?? false
  }
}

// A horizontal strip of generated images that fills in as a batch lands, with a
// "running wave X/Y" header, loading placeholders for the in-flight wave, and an
// expand button to a full grid. Thumbnails are tiny and lazy-loaded.
const GALLERY_COLUMNS = 4

function ImageGallery({
  images,
  total,
  running,
  onOpen,
  onContextMenu,
  onQueue
}: {
  images: RenderedArtifact[]
  total: number
  waveSize: number
  running: boolean
  onOpen: (path: string) => void
  onContextMenu: (path: string, event: MouseEvent<HTMLElement>) => void
  onQueue: (path: string) => void
}): ReactElement {
  const [expanded, setExpanded] = useState(false)
  // Fixed rows-of-4 layout. NOT tied to the backend wave size, which isn't
  // persisted — using it made a reloaded gallery collapse to a single column.
  const size = GALLERY_COLUMNS
  const completed = images.length
  const totalWaves = Math.max(1, Math.ceil(total / size))
  // The wave being worked right now (1-indexed), not the last finished one.
  const currentWave = Math.min(totalWaves, Math.floor(completed / size) + 1)
  // Loading cells fill only the current row's remaining slots (the in-flight wave),
  // bounded by the total: e.g. 3/15 -> one row [img,img,img,loading]; 4/15 ->
  // [img×4] then [loading×4]; 13/15 -> three full rows then [img,loading,loading].
  const waveStart = Math.floor(completed / size) * size
  const waveEnd = Math.min(waveStart + size, total)
  const loadingCount = running ? Math.max(0, waveEnd - completed) : 0
  // More than one row of cells → clip the preview to ~1.5 rows and float the
  // expand button over a white fade; a single row shows in full with no veil.
  const overflowing = images.length + loadingCount > size
  return (
    <div className="image-gallery">
      <div className="image-gallery-header">
        {running ? `running wave ${currentWave}/${totalWaves} …` : `${completed} image${completed === 1 ? '' : 's'}`}
      </div>
      <div className={overflowing ? 'image-gallery-preview clipped' : 'image-gallery-preview'}>
        <div className="image-gallery-grid-inline" style={{ gridTemplateColumns: `repeat(${size}, minmax(0, 1fr))` }}>
          {images.map((image) => (
            <GalleryThumb key={image.path} artifact={image} onOpen={onOpen} onContextMenu={onContextMenu} onQueue={onQueue} />
          ))}
          {Array.from({ length: loadingCount }).map((_, i) => (
            <div key={`loading-${i}`} className="gallery-thumb loading">
              loading..
            </div>
          ))}
        </div>
        {overflowing ? <div className="image-gallery-veil" aria-hidden="true" /> : null}
        {overflowing ? (
          <button type="button" className="image-gallery-expand" onClick={() => setExpanded(true)}>
            expand
          </button>
        ) : null}
      </div>
      {expanded ? (
        <ImageGalleryModal
          images={images}
          onOpen={onOpen}
          onContextMenu={onContextMenu}
          onQueue={onQueue}
          onClose={() => setExpanded(false)}
        />
      ) : null}
    </div>
  )
}

function GalleryThumb({
  artifact,
  onOpen,
  onContextMenu,
  onQueue
}: {
  artifact: RenderedArtifact
  onOpen: (path: string) => void
  onContextMenu?: (path: string, event: MouseEvent<HTMLElement>) => void
  onQueue?: (path: string) => void
}): ReactElement {
  const ref = useRef<HTMLButtonElement | null>(null)
  const [dataUrl, setDataUrl] = useState<string | null>(null)
  const [visible, setVisible] = useState(false)

  // Load only when the thumbnail nears the viewport (≈ a couple thumbs ahead).
  useEffect(() => {
    const node = ref.current
    if (!node || visible) {
      return
    }
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          setVisible(true)
          observer.disconnect()
        }
      },
      { rootMargin: '300px' }
    )
    observer.observe(node)
    return () => observer.disconnect()
  }, [visible])

  useEffect(() => {
    if (!visible) {
      return
    }
    let cancelled = false
    window.adame?.artifacts
      .read(artifact.thumbPath ?? artifact.path)
      .then((result) => {
        if (!cancelled) setDataUrl(result.dataUrl)
      })
      .catch(() => {
        /* thumbnail best-effort */
      })
    return () => {
      cancelled = true
    }
  }, [visible, artifact.thumbPath, artifact.path])

  return (
    <button
      ref={ref}
      type="button"
      className="gallery-thumb"
      title={artifact.name}
      onClick={() => onOpen(artifact.path)}
      onContextMenu={onContextMenu ? (event) => onContextMenu(artifact.path, event) : undefined}
    >
      {dataUrl ? <img src={dataUrl} alt={artifact.name} /> : <span className="gallery-thumb-ph" aria-hidden="true" />}
      {onQueue ? (
        <span
          className="gallery-thumb-queue"
          role="button"
          tabIndex={-1}
          onClick={(event) => {
            event.stopPropagation()
            onQueue(artifact.path)
          }}
        >
          queue
        </span>
      ) : null}
    </button>
  )
}

function ImageGalleryModal({
  images,
  onOpen,
  onContextMenu,
  onQueue,
  onClose
}: {
  images: RenderedArtifact[]
  onOpen: (path: string) => void
  onContextMenu: (path: string, event: MouseEvent<HTMLElement>) => void
  onQueue: (path: string) => void
  onClose: () => void
}): ReactElement {
  const scrollRef = useRef<HTMLDivElement | null>(null)
  const [scrollState, setScrollState] = useState({ atTop: true, atBottom: true })

  const updateScrollState = (): void => {
    const node = scrollRef.current
    if (!node) {
      return
    }
    setScrollState({
      atTop: node.scrollTop <= 1,
      atBottom: node.scrollTop + node.clientHeight >= node.scrollHeight - 1
    })
  }

  // Recompute once the grid is laid out (cells have a fixed aspect, so scrollHeight
  // is known immediately) and whenever the image count changes.
  useEffect(() => {
    updateScrollState()
  }, [images.length])

  return (
    <div className="modal-backdrop in-pane" role="presentation" onMouseDown={onClose}>
      <section
        className="image-gallery-modal"
        role="dialog"
        aria-modal="true"
        aria-label="Image gallery"
        onMouseDown={(event) => event.stopPropagation()}
      >
        <header className="run-canvas-header">
          <div>
            <p className="gallery-title">Gallery</p>
          </div>
          <button className="plain-icon-button" type="button" aria-label="Close gallery" onClick={onClose}>
            <CloseIcon />
          </button>
        </header>
        <div className="image-gallery-body">
          <div className="image-gallery-grid" ref={scrollRef} onScroll={updateScrollState}>
            {images.map((image) => (
              <GalleryThumb key={image.path} artifact={image} onOpen={onOpen} onContextMenu={onContextMenu} onQueue={onQueue} />
            ))}
          </div>
          <div className={scrollState.atTop ? 'gallery-fade gallery-fade-top' : 'gallery-fade gallery-fade-top show'} aria-hidden="true" />
          <div
            className={scrollState.atBottom ? 'gallery-fade gallery-fade-bottom' : 'gallery-fade gallery-fade-bottom show'}
            aria-hidden="true"
          />
          {!scrollState.atTop ? (
            <button
              className="gallery-top-button"
              type="button"
              onClick={() => scrollRef.current?.scrollTo({ top: 0, behavior: 'smooth' })}
            >
              Top
              <ChevronDownIcon />
            </button>
          ) : null}
        </div>
      </section>
    </div>
  )
}

// The clarification card: shown above the composer when a session is selected, or
// in the composer's place when it isn't. Offers numbered candidate answers, a
// freeform "something else" input, and skip; a pager when several are queued.
function ClarificationCard({
  requests,
  composerPresent,
  onAnswer,
  onSkip
}: {
  requests: ClarificationRequest[]
  composerPresent: boolean
  onAnswer: (requestId: string, answer: string) => void
  onSkip: (requestId: string) => void
}): ReactElement | null {
  const [index, setIndex] = useState(0)
  const [draft, setDraft] = useState('')
  const total = requests.length
  const safeIndex = Math.min(index, Math.max(0, total - 1))
  const active = requests[safeIndex]

  useEffect(() => {
    setDraft('')
  }, [active?.requestId])

  if (!active) {
    return null
  }

  const submitDraft = (): void => {
    const text = draft.trim()
    if (text) {
      onAnswer(active.requestId, text)
    }
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLElement>): void => {
    // Number keys 1-9 pick a candidate, unless the user is typing in the input.
    if (event.target instanceof HTMLInputElement) {
      return
    }
    const digit = Number(event.key)
    if (Number.isInteger(digit) && digit >= 1 && digit <= active.options.length) {
      event.preventDefault()
      onAnswer(active.requestId, active.options[digit - 1])
    }
  }

  return (
    <section
      className={`clarify-card${composerPresent ? ' above-composer' : ' as-composer'}`}
      aria-label="Clarification question"
      onKeyDown={handleKeyDown}
    >
      <header className="clarify-head">
        <p className="clarify-question">{active.question}</p>
        <div className="clarify-head-right">
          {total > 1 ? (
            <div className="clarify-pager">
              <button
                type="button"
                className="plain-icon-button"
                aria-label="Previous question"
                disabled={safeIndex === 0}
                onClick={() => setIndex((current) => Math.max(0, current - 1))}
              >
                <ChevronLeftIcon />
              </button>
              <span>
                {safeIndex + 1} of {total}
              </span>
              <button
                type="button"
                className="plain-icon-button"
                aria-label="Next question"
                disabled={safeIndex >= total - 1}
                onClick={() => setIndex((current) => Math.min(total - 1, current + 1))}
              >
                <ChevronRightIcon />
              </button>
            </div>
          ) : null}
          <button
            type="button"
            className="plain-icon-button clarify-close"
            aria-label="Skip this question"
            onClick={() => onSkip(active.requestId)}
          >
            <CloseIcon />
          </button>
        </div>
      </header>
      <div className="clarify-options">
        {active.options.map((option, optionIndex) => (
          <button
            key={`${active.requestId}-${optionIndex}`}
            type="button"
            className="clarify-option"
            onClick={() => onAnswer(active.requestId, option)}
          >
            <span className="clarify-option-num">{optionIndex + 1}</span>
            <span className="clarify-option-label">{option}</span>
            <span className="clarify-option-arrow">
              <ArrowRightIcon />
            </span>
          </button>
        ))}
        <div className="clarify-option clarify-freeform">
          <span className="clarify-option-num">
            <EditIcon />
          </span>
          <input
            className="clarify-freeform-input"
            value={draft}
            placeholder="Something else"
            aria-label="Type your own answer"
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter') {
                event.preventDefault()
                submitDraft()
              }
            }}
          />
          <button
            type="button"
            className="clarify-skip"
            onClick={draft.trim() ? submitDraft : () => onSkip(active.requestId)}
          >
            {draft.trim() ? 'Send' : 'Skip'}
          </button>
        </div>
      </div>
    </section>
  )
}

function SessionChip({
  title,
  blank,
  selected,
  unseen,
  onDragStart,
  onDragEnd,
  onClose,
  onTerminal
}: {
  title: string | null
  blank: boolean
  selected: boolean
  unseen: boolean
  onDragStart: (event: DragEvent<HTMLElement>) => void
  onDragEnd: () => void
  onClose: () => void
  onTerminal?: () => void
}): ReactElement {
  // Variant encodes session state: black = selected, blue = unseen reply, gray =
  // idle/unselected; blank panes are outlined white pills.
  const variant = blank
    ? selected
      ? 'blank selected'
      : 'blank'
    : selected
      ? 'selected'
      : unseen
        ? 'unseen'
        : 'unselected'
  return (
    <header
      className={`session-chip ${variant}`}
      draggable
      onDragStart={onDragStart}
      onDragEnd={onDragEnd}
    >
      <div className="session-chip-title">{title ?? (blank ? 'New session' : '')}</div>
      {onTerminal ? (
        <button
          className="session-chip-terminal"
          type="button"
          aria-label="Open terminal for this session"
          title="Open terminal"
          draggable={false}
          onMouseDown={(event) => event.stopPropagation()}
          onClick={(event) => {
            event.stopPropagation()
            onTerminal()
          }}
        >
          <TerminalIcon />
        </button>
      ) : null}
      <button
        className="session-chip-close"
        type="button"
        aria-label="Close session window"
        onMouseDown={(event) => event.stopPropagation()}
        onClick={(event) => {
          event.stopPropagation()
          onClose()
        }}
      >
        <CloseIcon />
      </button>
    </header>
  )
}

// Slide-up terminal panel: browser-style tabs (one per open pty, labelled by the
// directory it runs in) over a stack of xterm views.
function TerminalPanel({
  terminals,
  activeId,
  closing,
  onActivate,
  onClose,
  onClosePanel,
  onAdd,
  onResizeStart
}: {
  terminals: { id: string; cwd: string }[]
  activeId: string | null
  closing: boolean
  onActivate: (id: string) => void
  onClose: (id: string) => void
  onClosePanel: () => void
  onAdd: () => void
  onResizeStart: (event: MouseEvent<HTMLDivElement>) => void
}): ReactElement {
  return (
    <div className={closing ? 'terminal-panel closing' : 'terminal-panel'}>
      <div className="terminal-resize" role="separator" aria-label="Resize terminal" onMouseDown={onResizeStart} />
      <div className="terminal-tabs">
        {terminals.map((terminal) => (
          <div
            key={terminal.id}
            className={terminal.id === activeId ? 'terminal-tab active' : 'terminal-tab'}
            onMouseDown={() => onActivate(terminal.id)}
          >
            <TerminalIcon />
            <span className="terminal-tab-label">{workspaceNameFromPath(terminal.cwd)}</span>
            <button
              className="terminal-tab-close"
              type="button"
              aria-label="Close terminal"
              onMouseDown={(event) => event.stopPropagation()}
              onClick={(event) => {
                event.stopPropagation()
                onClose(terminal.id)
              }}
            >
              <CloseIcon />
            </button>
          </div>
        ))}
        <button className="terminal-tab-add" type="button" aria-label="New terminal" onClick={onAdd}>
          <PlusIcon />
        </button>
        <div className="terminal-tabs-spacer" />
        <button className="terminal-panel-close" type="button" aria-label="Close terminal panel" onClick={onClosePanel}>
          <CloseIcon />
        </button>
      </div>
      <div className="terminal-bodies">
        {terminals.map((terminal) => (
          <TerminalView key={terminal.id} id={terminal.id} active={terminal.id === activeId} />
        ))}
      </div>
    </div>
  )
}

// Hosts one xterm.js instance bound to its pty over IPC.
function TerminalView({ id, active }: { id: string; active: boolean }): ReactElement {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const termRef = useRef<Terminal | null>(null)
  const fitRef = useRef<FitAddon | null>(null)

  useEffect(() => {
    const container = containerRef.current
    const bridge = window.adame
    if (!container || !bridge) {
      return undefined
    }
    const term = new Terminal({
      fontSize: 16,
      fontFamily: "'SFMono-Regular', ui-monospace, Menlo, Consolas, monospace",
      cursorBlink: true,
      convertEol: true,
      theme: { background: '#ffffff', foreground: '#1c2024', cursor: '#1c2024', selectionBackground: '#d4e2f4' }
    })
    const fit = new FitAddon()
    term.loadAddon(fit)
    term.open(container)
    try {
      fit.fit()
    } catch {
      /* container may be 0-sized for a frame */
    }
    termRef.current = term
    fitRef.current = fit
    void bridge.pty.resize(id, term.cols, term.rows)
    const offData = bridge.pty.onData((event) => {
      if (event.id === id) {
        term.write(event.data)
      }
    })
    const input = term.onData((data: string) => void bridge.pty.write(id, data))
    const observer = new ResizeObserver(() => {
      try {
        fit.fit()
        void bridge.pty.resize(id, term.cols, term.rows)
      } catch {
        /* ignore transient fit errors */
      }
    })
    observer.observe(container)
    return () => {
      offData()
      input.dispose()
      observer.disconnect()
      term.dispose()
    }
  }, [id])

  // Refit when this tab is revealed (it was display:none, so xterm couldn't size).
  useEffect(() => {
    if (!active) {
      return
    }
    const fit = fitRef.current
    const term = termRef.current
    if (fit && term) {
      try {
        fit.fit()
        void window.adame?.pty.resize(id, term.cols, term.rows)
        term.focus()
      } catch {
        /* ignore */
      }
    }
  }, [active, id])

  return <div ref={containerRef} className={active ? 'terminal-view active' : 'terminal-view'} />
}

function runDurationMs(nodes: RunGraphNode[]): number | null {
  const starts = nodes.map((node) => node.startedAt).filter((value): value is number => typeof value === 'number' && value > 0)
  const ends = nodes.map((node) => node.completedAt).filter((value): value is number => typeof value === 'number' && value > 0)
  if (!starts.length || !ends.length) {
    return null
  }
  return Math.max(0, (Math.max(...ends) - Math.min(...starts)) * 1000)
}

// The pill never morphs. Clicking it toggles a canvas BELOW it; the canvas has an
// expand button that opens the full node-graph in a popup.
function RunCanvas({
  run,
  collapsed,
  onToggle,
  onExpand,
  onEnsureDetail
}: {
  run: RunCanvasState
  collapsed: boolean
  onToggle: () => void
  onExpand: () => void
  onEnsureDetail: () => void
}): ReactElement {
  const nodes = run.nodeOrder.map((nodeId) => run.nodes[nodeId]).filter(Boolean)
  const llmCount = nodes.filter((node) => node.kind === 'llm').length
  const branchCount = nodes.filter((node) => node.kind === 'subagent').length
  const failedNodeCount = nodes.filter((node) => node.status === 'failed').length
  const stoppedNodeCount = nodes.filter((node) => node.status === 'stopped').length
  const durationMs = runDurationMs(nodes)
  const summaryParts: string[] = [`${llmCount} LLM`]
  if (branchCount > 0) {
    summaryParts.push(`${branchCount} branch${branchCount === 1 ? '' : 'es'}`)
  }
  if (durationMs != null) {
    summaryParts.push(formatDuration(durationMs))
  }
  if (run.status === 'running') {
    summaryParts.push('running')
  }

  return (
    <div className="run-block">
      <button
        className="run-pill"
        type="button"
        onClick={onToggle}
        aria-expanded={!collapsed}
        aria-label={collapsed ? 'Show orchestration canvas' : 'Hide orchestration canvas'}
      >
        <span className={`run-status-dot ${run.status}`} />
        <span className="run-pill-summary">{summaryParts.join(' · ')}</span>
        {failedNodeCount > 0 ? <span className="run-pill-flag">{failedNodeCount} failed</span> : null}
        {stoppedNodeCount > 0 ? <span className="run-pill-flag stopped">{stoppedNodeCount} stopped</span> : null}
        <span className={collapsed ? 'run-pill-chevron' : 'run-pill-chevron open'}>
          <ChevronDownIcon />
        </span>
      </button>
      {collapsed ? null : <InlineCanvas run={run} onExpand={onExpand} onEnsureDetail={onEnsureDetail} />}
    </div>
  )
}

// ── Reasoning / chapter-tree panel ───────────────────────────────────────────
// Sits above the pill, default closed. Renders the model's streamed reasoning,
// organized into the pre-exec chapter tree when the run was orchestrated (Max mode).

function runChildrenByParent(run: RunCanvasState): Map<string | null, RunGraphNode[]> {
  const map = new Map<string | null, RunGraphNode[]>()
  for (const id of run.nodeOrder) {
    const node = run.nodes[id]
    if (!node) continue
    const parent = node.parentId ?? null
    const arr = map.get(parent) ?? []
    arr.push(node)
    map.set(parent, arr)
  }
  for (const arr of map.values()) arr.sort(compareRunNodes)
  return map
}

// Structural nodes own their own visible rows. Plain llm/tool-ish nodes are folded
// into surrounding reasoning text, but their children must still be walked so nested
// structural boundaries keep their graph order.
function isReasoningStructuralNode(node: RunGraphNode): boolean {
  return node.kind === 'orchestrated' || node.kind === 'chapter' || node.kind === 'subagent' || node.kind === 'linear' || node.kind === 'plan'
}

type ReasoningSegment =
  | { type: 'reasoning'; key: string; text: string }
  | { type: 'node'; node: RunGraphNode }

function buildReasoningSegments(
  reasoning: Record<string, string>,
  childrenByParent: Map<string | null, RunGraphNode[]>,
  rootId: string | null
): ReasoningSegment[] {
  const segments: ReasoningSegment[] = []
  const buffer: string[] = []
  let firstBufferNodeId: string | null = null

  const flush = (): void => {
    const text = buffer.join('\n\n').trim()
    if (text && firstBufferNodeId) {
      segments.push({ type: 'reasoning', key: `reasoning-${firstBufferNodeId}`, text })
    }
    buffer.length = 0
    firstBufferNodeId = null
  }

  const visit = (id: string | null): void => {
    for (const child of childrenByParent.get(id) ?? []) {
      if (isReasoningStructuralNode(child)) {
        flush()
        segments.push({ type: 'node', node: child })
        continue // the row component owns this node's subtree
      }
      const text = reasoning[child.id]
      if (text && text.trim()) {
        if (!firstBufferNodeId) firstBufferNodeId = child.id
        buffer.push(text)
      }
      visit(child.id)
    }
  }

  visit(rootId)
  flush()
  return segments
}

function hasReasoningSegment(segments: ReasoningSegment[]): boolean {
  return segments.some((segment) => segment.type === 'reasoning' && segment.text.trim())
}

function hasNodeSegment(segments: ReasoningSegment[]): boolean {
  return segments.some((segment) => segment.type === 'node')
}

// One indent step per nesting level = caret width (13px) + its gap (6px). Every row
// and line is positioned by ABSOLUTE depth (paddingLeft = depth * step), so a child's
// caret always lands directly under its parent's title — no fragile nested margins.
const REASONING_INDENT_PX = 19

function reasoningIndent(depth: number): { paddingLeft: number } {
  return { paddingLeft: depth * REASONING_INDENT_PX }
}

function ReasoningMarkdown({ text, depth }: { text: string; depth: number }): ReactElement {
  return (
    <div className="reasoning-text md-render" style={reasoningIndent(depth)}>
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={MARKDOWN_COMPONENTS}>
        {text}
      </ReactMarkdown>
    </div>
  )
}

function ReasoningPanel({
  run,
  reasoning,
  answerStarted
}: {
  run: RunCanvasState
  reasoning: Record<string, string>
  answerStarted: boolean
}): ReactElement | null {
  // A manual toggle overrides; otherwise the panel stays open only while the model is
  // working AND no answer text has appeared yet. The instant the chat output starts
  // streaming, it collapses to a toggle (don't wait for the answer to finish).
  const [override, setOverride] = useState<boolean | null>(null)
  const childrenByParent = runChildrenByParent(run)
  const segments = buildReasoningSegments(reasoning, childrenByParent, null)
  const anyReasoning = Object.values(reasoning).some((text) => text.trim())
  const running = run.status === 'running'
  const hasOwnReasoning = hasReasoningSegment(segments)
  const hasRows = hasNodeSegment(segments)

  // Once the turn finishes, the section does NOT disappear — it stays as a collapsed
  // toggle as long as there's something to show (captured reasoning, chapters, or
  // delegates). Only a finished, empty run has nothing to keep.
  if (!running && !anyReasoning && !hasRows) {
    return null
  }
  const open = override ?? (running && !answerStarted)
  const summaryStatus = running ? (anyReasoning ? 'Working …' : 'Thinking …') : null
  // Show the panel-level status when this scope has reasoning, or while it is still
  // empty (no nested rows yet). Once child rows exist without own reasoning, the rows
  // carry their own status/body.
  const showOwnStatus = Boolean(summaryStatus) && (hasOwnReasoning || !hasRows)

  return (
    <div className={open ? 'reasoning-panel open' : 'reasoning-panel'}>
      <button type="button" className="reasoning-head" aria-expanded={open} onClick={() => setOverride(!open)}>
        <RunCaret open={open} />
        <span className="reasoning-title">Reasoning</span>
      </button>
      {open ? (
        <div className="reasoning-body">
          {showOwnStatus ? (
            <div className="reasoning-status" style={reasoningIndent(1)}>{summaryStatus}</div>
          ) : null}
          <ReasoningSegments reasoning={reasoning} childrenByParent={childrenByParent} segments={segments} depth={1} />
        </div>
      ) : null}
    </div>
  )
}

// Renders reasoning text and structural rows in graph sequence. Orchestrated is a
// transparent label/container; chapter/linear/delegate/plan rows own their subtrees.
function ReasoningSegments({
  reasoning,
  childrenByParent,
  parentId,
  segments,
  depth
}: {
  reasoning: Record<string, string>
  childrenByParent: Map<string | null, RunGraphNode[]>
  parentId?: string | null
  segments?: ReasoningSegment[]
  depth: number
}): ReactElement {
  const renderedSegments = segments ?? buildReasoningSegments(reasoning, childrenByParent, parentId ?? null)
  return (
    <>
      {renderedSegments.map((segment) => {
        if (segment.type === 'reasoning') {
          return <ReasoningMarkdown key={segment.key} text={segment.text} depth={depth} />
        }
        const node = segment.node
        if (node.kind === 'orchestrated') {
          return (
            <div key={node.id} className="reasoning-orchestrated">
              <div className="reasoning-orch-label" style={reasoningIndent(depth)}>Orchestrated</div>
              <ReasoningSegments reasoning={reasoning} childrenByParent={childrenByParent} parentId={node.id} depth={depth} />
            </div>
          )
        }
        if (node.kind === 'plan') {
          return <PlanReasoningRow key={node.id} node={node} depth={depth} />
        }
        if (node.kind === 'chapter' || node.kind === 'subagent' || node.kind === 'linear') {
          return (
            <ChapterRow key={node.id} reasoning={reasoning} childrenByParent={childrenByParent} node={node} depth={depth} />
          )
        }
        return null
      })}
    </>
  )
}

function PlanReasoningRow({ node, depth }: { node: RunGraphNode; depth: number }): ReactElement {
  const planText = (node.output?.trim() || (node.status !== 'running' ? node.subtitle?.trim() : '') || '')
  const [override, setOverride] = useState<boolean | null>(null)
  const open = override ?? (node.status === 'running')
  const statusClass = node.status === 'running' ? 'running' : node.status === 'failed' ? 'failed' : 'done'
  const statusLabel = node.status === 'running' && !planText ? 'Planning …' : null
  return (
    <div className={`reasoning-chapter ${statusClass}`}>
      <button
        type="button"
        className="reasoning-chapter-head"
        style={reasoningIndent(depth)}
        aria-expanded={open}
        onClick={() => setOverride(!open)}
      >
        <RunCaret open={open} />
        <span className="reasoning-chapter-title">{node.title}:</span>
      </button>
      {open ? (
        <div className="reasoning-chapter-body">
          {statusLabel ? (
            <div className="reasoning-status" style={reasoningIndent(depth + 1)}>{statusLabel}</div>
          ) : null}
          {planText ? <ReasoningMarkdown text={planText} depth={depth + 1} /> : null}
        </div>
      ) : null}
    </div>
  )
}

function ChapterRow({
  reasoning,
  childrenByParent,
  node,
  depth
}: {
  reasoning: Record<string, string>
  childrenByParent: Map<string | null, RunGraphNode[]>
  node: RunGraphNode
  depth: number
}): ReactElement {
  // Only chapters have a "pending" (Awaiting Prerequisites) phase — delegates have no
  // strict prerequisite, so they just start streaming reasoning when they begin.
  const isPending = node.kind === 'chapter' && node.status === 'pending'
  const isRunning = node.status === 'running'
  const isDelegate = node.kind === 'subagent'
  const isLinear = node.kind === 'linear'
  // Default: a running chapter auto-expands; delegates stay collapsed by default (the
  // user opens them on demand). Everything else collapses. A manual toggle overrides.
  const [override, setOverride] = useState<boolean | null>(null)
  const open = override ?? (isRunning && !isDelegate && !isLinear)
  const segments = buildReasoningSegments(reasoning, childrenByParent, node.id)
  const statusClass = isRunning ? 'running' : node.status === 'failed' ? 'failed' : isPending ? 'pending' : 'done'
  const statusLabel = isRunning ? (hasReasoningSegment(segments) ? 'Working …' : 'Thinking …') : null

  return (
    <div className={`reasoning-chapter ${statusClass}`}>
      <button
        type="button"
        className="reasoning-chapter-head"
        style={reasoningIndent(depth)}
        aria-expanded={open}
        onClick={() => setOverride(!open)}
      >
        <RunCaret open={open} />
        <span className="reasoning-chapter-title">{node.title}:</span>
        {node.subtitle ? <span className="reasoning-chapter-brief">{node.subtitle}</span> : null}
      </button>
      {open ? (
        <div className="reasoning-chapter-body">
          {isPending ? (
            <div className="reasoning-awaiting" style={reasoningIndent(depth + 1)}>- Awaiting Prerequisites</div>
          ) : (
            <>
              {statusLabel ? (
                <div className="reasoning-status" style={reasoningIndent(depth + 1)}>{statusLabel}</div>
              ) : null}
              <ReasoningSegments reasoning={reasoning} childrenByParent={childrenByParent} segments={segments} depth={depth + 1} />
            </>
          )}
        </div>
      ) : null}
    </div>
  )
}

function InlineCanvas({
  run,
  onExpand,
  onEnsureDetail
}: {
  run: RunCanvasState
  onExpand: () => void
  onEnsureDetail: () => void
}): ReactElement {
  const childrenByParent = runChildrenByParent(run)
  const topLevel = childrenByParent.get(null) ?? []
  return (
    <section className="run-inline" aria-label="Orchestration summary">
      <header className="run-inline-header">
        <span className="run-inline-title">{run.title ?? 'orchestration'}</span>
        {/* Expand-to-popup is deactivated for now while the canvas design is reworked. */}
        <button
          className="plain-icon-button"
          type="button"
          aria-label="Expand canvas to full view"
          disabled
          aria-disabled="true"
          title="Expanded canvas is temporarily unavailable"
          onClick={onExpand}
        >
          <ExpandIcon />
        </button>
      </header>
      <div className="run-inline-body">
        {topLevel.length > 0 ? (
          <RunNodeTree
            run={run}
            childrenByParent={childrenByParent}
            parentId={null}
            depth={0}
            onEnsureDetail={onEnsureDetail}
          />
        ) : (
          <div className="run-empty">Waiting for orchestration events</div>
        )}
      </div>
    </section>
  )
}

// One indent step per nesting level; base 9px keeps depth-0 aligned with the row padding.
const RUN_INDENT_PX = 18

function runIndent(depth: number): { paddingLeft: number } {
  return { paddingLeft: 9 + depth * RUN_INDENT_PX }
}

type RunNodeRole = 'administrator' | 'chapter' | 'linear' | 'plan' | 'delegate' | 'kanban' | 'leaf' | 'other'

// Map a raw node (kind + id) to a canvas role. Delegate and kanban share the 'subagent'
// kind, so they're told apart by the id/title prefix the backend assigns.
function nodeRole(node: RunGraphNode): RunNodeRole {
  switch (node.kind) {
    case 'orchestrated':
      return 'administrator'
    case 'chapter':
      return 'chapter'
    case 'linear':
      return 'linear'
    case 'plan':
      return 'plan'
    case 'subagent':
      return /kanban/i.test(node.id) || /^kanban\b/i.test(node.title) ? 'kanban' : 'delegate'
    case 'llm':
      return 'leaf'
    default:
      return 'other'
  }
}

function parseChapterNumber(title: string): string | null {
  const match = title.match(/^chapter\s+([\d.]+)/i)
  return match ? match[1] : null
}

// Hierarchical run number, dash-joined: "{chapter}-{delegate}-…-{leaf}". Each delegate
// (or kanban) ancestor contributes its 1-based index among its delegate siblings, and a
// leaf contributes its index among its leaf siblings. A delegate node gets the path that
// ends at itself, so its leaves nest cleanly beneath it. e.g. chapter 1 → delegate #2 →
// model call #3: the delegate is "1-2" and the call is "1-2-3".
function computeNodeNumber(
  node: RunGraphNode,
  run: RunCanvasState,
  childrenByParent: Map<string | null, RunGraphNode[]>
): string {
  const chain: RunGraphNode[] = []
  const seen = new Set<string>()
  let cur: RunGraphNode | undefined = node
  while (cur && !seen.has(cur.id)) {
    seen.add(cur.id)
    chain.unshift(cur)
    cur = cur.parentId ? run.nodes[cur.parentId] : undefined
  }
  let chapterNum = '0'
  let start = 0
  for (let i = 0; i < chain.length; i++) {
    if (nodeRole(chain[i]) === 'chapter') {
      chapterNum = parseChapterNumber(chain[i].title) ?? chapterNum
      start = i + 1
    }
  }
  const segments: number[] = []
  for (let i = start; i < chain.length; i++) {
    const current = chain[i]
    const role = nodeRole(current)
    const siblings = childrenByParent.get(current.parentId ?? null) ?? []
    if (role === 'delegate' || role === 'kanban') {
      const subs = siblings.filter((sibling) => nodeRole(sibling) === 'delegate' || nodeRole(sibling) === 'kanban')
      segments.push(Math.max(0, subs.findIndex((sibling) => sibling.id === current.id)) + 1)
    } else if (i === chain.length - 1 && role === 'leaf') {
      const leaves = siblings.filter((sibling) => nodeRole(sibling) === 'leaf')
      segments.push(Math.max(0, leaves.findIndex((sibling) => sibling.id === current.id)) + 1)
    }
  }
  return [chapterNum.replace(/\./g, '-'), ...segments].join('-')
}

function stripRolePrefix(title: string): string {
  return title.replace(/^(delegate|kanban)\s*:\s*/i, '').trim()
}

// Recursive orchestration tree, rendered by role with reasoning-style indentation.
function RunNodeTree({
  run,
  childrenByParent,
  parentId,
  depth,
  onEnsureDetail
}: {
  run: RunCanvasState
  childrenByParent: Map<string | null, RunGraphNode[]>
  parentId: string | null
  depth: number
  onEnsureDetail: () => void
}): ReactElement {
  const children = childrenByParent.get(parentId) ?? []
  return (
    <>
      {children.map((node) => {
        const role = nodeRole(node)
        if (role === 'administrator') {
          // No input/output of its own — just a label with chapters directly beneath.
          return (
            <div key={node.id} className="run-admin">
              <div className="run-admin-label" style={runIndent(depth)}>Administrator</div>
              <RunNodeTree
                run={run}
                childrenByParent={childrenByParent}
                parentId={node.id}
                depth={depth + 1}
                onEnsureDetail={onEnsureDetail}
              />
            </div>
          )
        }
        if (role === 'chapter' || role === 'linear' || role === 'plan' || role === 'delegate' || role === 'kanban') {
          return (
            <RunContainerRow
              key={node.id}
              run={run}
              childrenByParent={childrenByParent}
              node={node}
              role={role}
              depth={depth}
              onEnsureDetail={onEnsureDetail}
            />
          )
        }
        if (role === 'leaf') {
          return (
            <RunLeafRow
              key={node.id}
              run={run}
              childrenByParent={childrenByParent}
              node={node}
              depth={depth}
              onEnsureDetail={onEnsureDetail}
            />
          )
        }
        return (
          <div key={node.id} className="run-tree-other" style={runIndent(depth)}>
            <span className={`run-status-dot ${node.status}`} />
            <span className="run-row-label">{node.title}</span>
            {node.durationMs != null ? <time className="run-row-time">{formatDuration(node.durationMs)}</time> : null}
          </div>
        )
      })}
    </>
  )
}

// Chapter / linear / delegate / kanban / plan: a collapsible header. The separate
// "Inspect" disclosure is intentionally gone. Plans and delegate/kanban containers
// keep detail inline; chapter and linear rows are structural only and render child rows.
// Chapters and plans default open; linear blocks, delegates, and kanban default collapsed.
function RunContainerRow({
  run,
  childrenByParent,
  node,
  role,
  depth,
  onEnsureDetail
}: {
  run: RunCanvasState
  childrenByParent: Map<string | null, RunGraphNode[]>
  node: RunGraphNode
  role: RunNodeRole
  depth: number
  onEnsureDetail: () => void
}): ReactElement {
  const isChapter = role === 'chapter'
  const isLinear = role === 'linear'
  const isPending = isChapter && node.status === 'pending'
  const [override, setOverride] = useState<boolean | null>(null)
  const open = isPending ? false : override ?? (isChapter || role === 'plan')
  const title =
    isChapter
      ? node.title
      : isLinear
        ? node.title || 'Linear'
        : role === 'plan'
          ? node.title || 'Plan'
          : computeNodeNumber(node, run, childrenByParent) // delegate / kanban → hierarchical number, e.g. "1-2"
  const brief = isChapter || isLinear || role === 'plan' ? node.subtitle : stripRolePrefix(node.title)
  const showContainerDetail = role !== 'chapter' && role !== 'linear'
  const fallbackInput = role === 'plan' ? node.subtitle : stripRolePrefix(node.title)
  const requestedDetailRef = useRef(false)

  useEffect(() => {
    if (!open || !showContainerDetail) {
      requestedDetailRef.current = false
      return
    }
    if (!run.detailLoaded && !requestedDetailRef.current) {
      requestedDetailRef.current = true
      onEnsureDetail()
    }
  }, [open, run.detailLoaded, showContainerDetail, onEnsureDetail])

  return (
    <div className={`run-tree-node ${role} ${node.status}`}>
      <button
        type="button"
        className="run-tree-head"
        style={runIndent(depth)}
        aria-expanded={open}
        disabled={isPending}
        onClick={() => setOverride(!open)}
      >
        <RunCaret open={open} />
        <span className={`run-status-dot ${node.status}`} />
        <span className="run-tree-title">{title}</span>
        <span className="run-tree-kind">{role}</span>
        {brief ? <span className="run-tree-brief">{brief}</span> : null}
        {node.durationMs != null ? <time className="run-tree-time">{formatDuration(node.durationMs)}</time> : null}
      </button>
      {isPending ? (
        <div className="run-awaiting" style={runIndent(depth + 1)}>Awaiting prerequisites</div>
      ) : open ? (
        <div className="run-tree-body">
          {showContainerDetail ? (
            <div className="run-tree-detail" style={runIndent(depth + 1)}>
              <RunDetailSections node={node} fallbackInput={fallbackInput} />
            </div>
          ) : null}
          <RunNodeTree
            run={run}
            childrenByParent={childrenByParent}
            parentId={node.id}
            depth={depth + 1}
            onEnsureDetail={onEnsureDetail}
          />
        </div>
      ) : null}
    </div>
  )
}

// Leaf = a terminal model call. Keeps the original LLM-row format (click to unfold
// input / tool calls / output) but labelled with its hierarchical dash number (e.g. "1-2-3").
function RunLeafRow({
  run,
  childrenByParent,
  node,
  depth,
  onEnsureDetail
}: {
  run: RunCanvasState
  childrenByParent: Map<string | null, RunGraphNode[]>
  node: RunGraphNode
  depth: number
  onEnsureDetail: () => void
}): ReactElement {
  const [open, setOpen] = useState(false)
  const isMeta = node.id === 'inline-title' || node.id === 'final-answer'
  const name = isMeta ? node.title : computeNodeNumber(node, run, childrenByParent)
  return (
    <div className={`run-tree-leaf ${node.status}${open ? ' open' : ''}`}>
      <button
        type="button"
        className={`run-row expandable${open ? ' open' : ''}`}
        style={runIndent(depth)}
        aria-expanded={open}
        onClick={() => {
          const willOpen = !open
          setOpen(willOpen)
          if (willOpen && !run.detailLoaded) onEnsureDetail()
        }}
      >
        <RunCaret open={open} />
        <span className={`run-status-dot ${node.status}`} />
        <span className="run-row-label">{name}</span>
        <span className="run-row-kind">{isMeta ? node.kind : 'leaf'}</span>
        {node.subtitle ? <span className="run-row-sub">{node.subtitle}</span> : null}
        {node.durationMs != null ? <time className="run-row-time">{formatDuration(node.durationMs)}</time> : null}
      </button>
      {open ? (
        <div className="run-tree-detail" style={runIndent(depth)}>
          <RunDetailSections node={node} />
        </div>
      ) : null}
    </div>
  )
}

function RunDetailSections({
  node,
  fallbackInput
}: {
  node: RunGraphNode
  fallbackInput?: string | null
}): ReactElement {
  const toolCalls = node.toolCalls ?? []
  const inputText = node.input?.trim() ? node.input : fallbackInput?.trim() ? fallbackInput : ''
  const hasInput = Boolean(inputText)
  const hasTools = toolCalls.length > 0
  const hasOutput = Boolean(node.output && node.output.trim())
  const hasDetail = Boolean(node.detail && node.detail.trim())
  // A failed node reports its error in output/detail, shown under Output — flag it red.
  const failed = node.status === 'failed'
  return (
    <>
      <RunSection title="Input">
        {hasInput ? (
          <pre className="run-pre">{inputText}</pre>
        ) : (
          <p className="run-empty-section">No input recorded for this step.</p>
        )}
      </RunSection>
      <RunSection title={hasTools ? `Tool calls · ${toolCalls.length}` : 'Tool calls'}>
        {hasTools ? (
          <div className="run-toolcalls">
            {toolCalls.map((call, index) => (
              <RunToolCallView key={`${call.name}-${index}`} call={call} />
            ))}
          </div>
        ) : (
          <p className="run-empty-section">No tool calls in this step.</p>
        )}
      </RunSection>
      <RunSection title="Output" danger={failed}>
        {hasOutput ? (
          <pre className="run-pre">{node.output}</pre>
        ) : hasDetail ? (
          <pre className="run-pre">{node.detail}</pre>
        ) : (
          <p className="run-empty-section">No output recorded for this step.</p>
        )}
      </RunSection>
    </>
  )
}

function RunSection({
  title,
  defaultOpen = true,
  danger = false,
  children
}: {
  title: string
  defaultOpen?: boolean
  danger?: boolean
  children: ReactNode
}): ReactElement {
  const [open, setOpen] = useState(defaultOpen)
  return (
    <div className={`run-section${open ? ' open' : ''}`}>
      <button
        type="button"
        className={danger ? 'run-section-header danger' : 'run-section-header'}
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
      >
        <RunCaret open={open} />
        <span className="run-section-title">{title}</span>
      </button>
      {open ? <div className="run-section-body">{children}</div> : null}
    </div>
  )
}

function RunToolCallView({ call }: { call: RunNodeToolCall }): ReactElement {
  return (
    <div className="run-toolcall">
      <div className="run-toolcall-name">{call.name}</div>
      {call.arguments ? (
        <div className="run-toolcall-block">
          <span className="run-toolcall-label">args</span>
          <pre className="run-pre">{call.arguments}</pre>
        </div>
      ) : null}
      {call.result ? (
        <div className="run-toolcall-block">
          <span className="run-toolcall-label">result</span>
          <pre className="run-pre">{call.result}</pre>
        </div>
      ) : null}
    </div>
  )
}

function RunCaret({ open }: { open: boolean }): ReactElement {
  return (
    <span className={`run-caret${open ? ' open' : ''}`} aria-hidden="true">
      <Icon>
        <path d="m9 6 6 6-6 6" />
      </Icon>
    </span>
  )
}

function RunGraphPopup({ run, onClose }: { run: RunCanvasState; onClose: () => void }): ReactElement {
  const nodes = run.nodeOrder.map((nodeId) => run.nodes[nodeId]).filter(Boolean)
  const topLevelNodes = nodes.filter((node) => !node.parentId).sort(compareRunNodes)
  const childNodesByParent = groupRunChildren(nodes)
  return (
    <div className="modal-backdrop" role="presentation" onMouseDown={onClose}>
      <section
        className="run-graph-popup"
        role="dialog"
        aria-modal="true"
        aria-label="Orchestration canvas"
        onMouseDown={(event) => event.stopPropagation()}
      >
        <header className="run-canvas-header">
          <div>
            <p>ORCHESTRATION CANVAS</p>
            <strong>{run.title ?? 'agent turn'}</strong>
          </div>
          <button className="plain-icon-button" type="button" aria-label="Close canvas" onClick={onClose}>
            <CloseIcon />
          </button>
        </header>
        <div className="run-lanes">
          {topLevelNodes.length > 0 ? (
            buildRunLanes(topLevelNodes).map((lane) =>
              lane.type === 'single' ? (
                <RunStage key={lane.node.id} node={lane.node} children={childNodesByParent.get(lane.node.id) ?? []} />
              ) : (
                <ParallelStage
                  key={lane.batchId}
                  size={lane.size}
                  nodes={lane.nodes}
                  childNodesByParent={childNodesByParent}
                />
              )
            )
          ) : (
            <div className="run-empty">No orchestration events</div>
          )}
        </div>
      </section>
    </div>
  )
}

type RunLane =
  | { type: 'single'; node: RunGraphNode }
  | { type: 'parallel'; batchId: string; size: number; nodes: RunGraphNode[] }

// Collapse top-level nodes sharing a parallel batch id into one lane so the
// branches stack vertically in a single "parallel xN" column.
function buildRunLanes(topLevelNodes: RunGraphNode[]): RunLane[] {
  const lanes: RunLane[] = []
  const batchLaneIndex = new Map<string, number>()
  for (const node of topLevelNodes) {
    if (node.batchId) {
      const existing = batchLaneIndex.get(node.batchId)
      if (existing != null) {
        ;(lanes[existing] as { nodes: RunGraphNode[] }).nodes.push(node)
        continue
      }
      batchLaneIndex.set(node.batchId, lanes.length)
      lanes.push({ type: 'parallel', batchId: node.batchId, size: node.batchSize ?? 0, nodes: [node] })
      continue
    }
    lanes.push({ type: 'single', node })
  }
  return lanes
}

function ParallelStage({
  size,
  nodes,
  childNodesByParent
}: {
  size: number
  nodes: RunGraphNode[]
  childNodesByParent: Map<string, RunGraphNode[]>
}): ReactElement {
  return (
    <div className="run-stage run-parallel">
      <div className="run-parallel-badge">parallel ×{size || nodes.length}</div>
      <div className="run-parallel-branches">
        {nodes.sort(compareRunNodes).map((node) => {
          const children = childNodesByParent.get(node.id) ?? []
          return (
            <div key={node.id} className="run-parallel-branch">
              <RunNodeCard node={node} />
              {children.length > 0 ? (
                <div className="run-children">
                  {children.sort(compareRunNodes).map((child) => (
                    <RunNodeCard key={child.id} node={child} child />
                  ))}
                </div>
              ) : null}
            </div>
          )
        })}
      </div>
    </div>
  )
}

function RunStage({ node, children }: { node: RunGraphNode; children: RunGraphNode[] }): ReactElement {
  return (
    <div className="run-stage">
      <RunNodeCard node={node} />
      {children.length > 0 ? (
        <div className="run-children">
          {children.sort(compareRunNodes).map((child) => (
            <RunNodeCard key={child.id} node={child} child />
          ))}
        </div>
      ) : null}
    </div>
  )
}

function RunNodeCard({ node, child = false }: { node: RunGraphNode; child?: boolean }): ReactElement {
  return (
    <article className={child ? `run-node child ${node.status}` : `run-node ${node.status}`}>
      <div className="run-node-main">
        <span className={`run-status-dot ${node.status}`} />
        <div>
          <div className="run-node-title">
            <span>{node.title}</span>
            <small>{node.kind}</small>
          </div>
          {node.subtitle ? <p>{node.subtitle}</p> : null}
          {node.detail ? <p className="run-node-detail">{node.detail}</p> : null}
        </div>
      </div>
      {node.durationMs !== null ? <time>{formatDuration(node.durationMs)}</time> : null}
    </article>
  )
}

function persistedToRunState(sessionId: string, graph: PersistedRunGraph): RunCanvasState {
  const nodes: Record<string, RunGraphNode> = {}
  const nodeOrder: string[] = []
  for (const node of graph.nodes) {
    nodes[node.id] = node
    nodeOrder.push(node.id)
  }
  // Determine if any node still carries detail that was stripped at load time.
  const hasStripped = graph.nodes.some((node) => node.detailStripped)
  return {
    sessionId,
    turnId: graph.turnId,
    title: graph.title,
    status: graph.status,
    nodes,
    nodeOrder,
    startedAt: 0,
    updatedAt: 0,
    detailLoaded: !hasStripped
  }
}

// Rebuild a session's runs from persisted graphs, keeping any live in-progress
// run whose turn hasn't been persisted yet. This is what makes pills survive a
// session close/reopen instead of vanishing.
function mergePersistedRuns(
  current: Record<string, RunCanvasState[]>,
  sessionId: string,
  graphs: PersistedRunGraph[]
): Record<string, RunCanvasState[]> {
  const persisted = graphs.map((graph) => persistedToRunState(sessionId, graph))
  const persistedTurnIds = new Set(persisted.map((run) => run.turnId))
  const liveRunning = (current[sessionId] ?? []).filter(
    (run) => run.status === 'running' && !persistedTurnIds.has(run.turnId)
  )
  return { ...current, [sessionId]: [...persisted, ...liveRunning] }
}

function applyRunGraphEvent(current: RunCanvasState | null, event: RunGraphEvent): RunCanvasState {
  const isNewRun = !current || current.turnId !== event.turnId
  const base: RunCanvasState =
    event.type === 'run_started' || isNewRun
      ? {
          sessionId: event.sessionId,
          turnId: event.turnId,
          title: event.title,
          status: event.status,
          nodes: {},
          nodeOrder: [],
          startedAt: event.timestamp,
          updatedAt: event.timestamp,
          // Live runs stream full node detail, so nothing to lazy-load.
          detailLoaded: true
        }
      : current

  const nodes = { ...base.nodes }
  const nodeOrder = [...base.nodeOrder]
  if (event.node) {
    nodes[event.node.id] = event.node
    if (!nodeOrder.includes(event.node.id)) {
      nodeOrder.push(event.node.id)
    }
  }

  // The dedicated inline-title node (a side LLM call) is authoritative for the header
  // once it lands; its output overrides the provisional title other events carry.
  const titleNode = nodes['inline-title']
  const titleFromNode = titleNode?.output?.trim() || titleNode?.subtitle?.trim()
  // Node-level events can land AFTER run_completed (the title worker races the turn);
  // they must never drag a terminal run status back to "running" — that strands the
  // pill on "running"/"Working…" and resurrects the draft assistant bubble.
  const runLevelEvent =
    event.type === 'run_started' || event.type === 'run_completed' || event.type === 'run_failed'
  const terminal = base.status === 'completed' || base.status === 'failed'
  return {
    ...base,
    title: titleFromNode || event.title || base.title,
    status: runLevelEvent || !terminal ? event.status : base.status,
    nodes,
    nodeOrder,
    updatedAt: event.timestamp
  }
}

function groupRunChildren(nodes: RunGraphNode[]): Map<string, RunGraphNode[]> {
  const grouped = new Map<string, RunGraphNode[]>()
  for (const node of nodes) {
    if (!node.parentId) {
      continue
    }
    const children = grouped.get(node.parentId) ?? []
    children.push(node)
    grouped.set(node.parentId, children)
  }
  return grouped
}

function compareRunNodes(left: RunGraphNode, right: RunGraphNode): number {
  // A plan node is semantically pre-execution for its sibling linear work. Keep
  // it above Linear even if an older backend emitted non-monotonic child sequence
  // numbers while the run was already in flight.
  if ((left.parentId ?? null) === (right.parentId ?? null) && left.kind !== right.kind) {
    if (left.kind === 'plan' && right.kind === 'linear') return -1
    if (left.kind === 'linear' && right.kind === 'plan') return 1
  }
  if (left.sequence !== right.sequence) {
    return left.sequence - right.sequence
  }
  return left.id.localeCompare(right.id)
}

function compareSessionsForSidebar(left: SessionSummary, right: SessionSummary): number {
  if (left.pinnedAt && !right.pinnedAt) {
    return -1
  }
  if (!left.pinnedAt && right.pinnedAt) {
    return 1
  }
  if (left.pinnedAt && right.pinnedAt && left.pinnedAt !== right.pinnedAt) {
    return right.pinnedAt - left.pinnedAt
  }
  return right.updatedAt - left.updatedAt
}

function getSidebarRepresentativeSessionId(
  sessionId: string,
  lookup: (sessionId: string) => SessionSummary | null | undefined
): string {
  let currentId = sessionId
  const seen = new Set<string>()
  while (!seen.has(currentId)) {
    seen.add(currentId)
    const session = lookup(currentId)
    const parentId = session?.parentSessionId
    if (!session || !parentId) {
      return currentId
    }
    const parent = lookup(parentId)
    if (!parent || !isSidebarVersionBranch(session, parent)) {
      return currentId
    }
    currentId = parentId
  }
  return currentId
}

function isSidebarVersionBranch(_session: SessionSummary, parent: SessionSummary): boolean {
  // Backend-created conversation branches mark their parent as branched. Other
  // parented sessions (delegate/chapter/kanban) should keep normal sidebar behavior.
  return parent.endReason === 'branched' || parent.branchedAt != null
}

// A session counts as a "project" only when its workspace was actually chosen by
// the user — not the auto-assigned per-session output folder (<id>_output).
function sessionHasRealWorkspace(session: SessionSummary): boolean {
  return Boolean(session.workspacePath) && !session.workspacePath!.endsWith(`${session.id}_output`)
}

function groupProjectSessions(sessions: SessionSummary[]): ProjectSessionGroup[] {
  const groups = new Map<string, ProjectSessionGroup>()
  for (const session of sessions) {
    const path = session.workspacePath
    if (!path || path.endsWith(`${session.id}_output`)) {
      continue
    }
    const group = groups.get(path) ?? {
      workspacePath: path,
      workspaceName: workspaceNameFromPath(path),
      sessions: []
    }
    group.sessions.push(session)
    groups.set(path, group)
  }
  return Array.from(groups.values())
}

function workspaceNameFromPath(workspacePath: string): string {
  const normalized = workspacePath.replace(/\/+$/, '')
  return normalized.split('/').pop() || normalized
}

function firstLine(value: string): string {
  return value.slice(0, 8)
}

function hasRecordKey<T>(record: Record<string, T>, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(record, key)
}

function removeRecordKey<T>(record: Record<string, T>, key: string): Record<string, T> {
  if (!hasRecordKey(record, key)) {
    return record
  }
  const next = { ...record }
  delete next[key]
  return next
}

function makeLocalChatMessage(sessionId: string, role: string, content: string): ChatMessage {
  return {
    id: -Date.now(),
    sessionId,
    role,
    content,
    toolCallId: null,
    toolCalls: null,
    toolName: null,
    createdAt: Date.now() / 1000,
    tokenCount: null,
    finishReason: null,
    turnId: null
  }
}

function makeLocalRun(sessionId: string, title: string): RunCanvasState {
  const now = Date.now() / 1000
  const node: RunGraphNode = {
    id: 'local-start',
    parentId: null,
    sequence: 0,
    title: 'start request',
    subtitle: title,
    kind: 'orchestrator',
    status: 'running',
    startedAt: now,
    completedAt: null,
    durationMs: null,
    detail: null
  }

  return {
    sessionId,
    turnId: `local-${Date.now()}`,
    title,
    status: 'running',
    nodes: {
      [node.id]: node
    },
    nodeOrder: [node.id],
    startedAt: now,
    updatedAt: now
  }
}

function isRunCollapsed(run: RunCanvasState, collapsedRunsByTurn: Record<string, boolean>): boolean {
  // Manual toggle wins; otherwise the pill is collapsed by default in every state,
  // including while running. The user opens it on demand.
  if (hasRecordKey(collapsedRunsByTurn, run.turnId)) {
    return collapsedRunsByTurn[run.turnId]
  }
  return true
}

function MaskIcon(): ReactElement {
  return (
    <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
      <circle cx="12" cy="12" r="7" fill="currentColor" opacity="0.85" />
    </svg>
  )
}

// The queued image with an optional paint-on mask. Click "Mask" to enter masking mode
// (green-circle brush); strokes paint a translucent green region onto an overlay canvas
// sized to the image's natural resolution. After each stroke the mask PNG (green region
// on transparent) is handed up via onMaskChange, to be sent alongside the original.
function QueueImageMasker({
  dataUrl,
  onMaskChange
}: {
  dataUrl: string | null
  onMaskChange: (mask: string | null) => void
}): ReactElement {
  const [isMasking, setIsMasking] = useState(false)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const imgRef = useRef<HTMLImageElement | null>(null)
  const drawingRef = useRef(false)
  const lastRef = useRef<{ x: number; y: number } | null>(null)
  const paintedRef = useRef(false)

  // New image → drop any prior mask + leave masking mode.
  useEffect(() => {
    setIsMasking(false)
    paintedRef.current = false
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d')
    if (canvas && ctx) ctx.clearRect(0, 0, canvas.width, canvas.height)
    onMaskChange(null)
    // onMaskChange is stable enough for this reset; keyed on the image.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dataUrl])

  function handleImageLoad(event: React.SyntheticEvent<HTMLImageElement>): void {
    const img = event.currentTarget
    const canvas = canvasRef.current
    if (!canvas) return
    canvas.width = img.naturalWidth || img.width
    canvas.height = img.naturalHeight || img.height
    canvas.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height)
    paintedRef.current = false
  }

  // Pointer (display) → canvas (natural) coordinates, plus the brush width scaled the
  // same way so the painted footprint matches the on-screen green-circle cursor.
  function metrics(): { rect: DOMRect; scale: number } | null {
    const canvas = canvasRef.current
    if (!canvas) return null
    const rect = canvas.getBoundingClientRect()
    if (rect.width === 0) return null
    return { rect, scale: canvas.width / rect.width }
  }

  function paint(event: React.PointerEvent<HTMLCanvasElement>, continuing: boolean): void {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d')
    const m = metrics()
    if (!canvas || !ctx || !m) return
    const x = (event.clientX - m.rect.left) * m.scale
    const y = (event.clientY - m.rect.top) * m.scale
    const width = 44 * m.scale
    // Paint opaque; the canvas layer is dimmed to 30% via CSS so overlapping strokes
    // stay an even tint instead of compounding into darker patches.
    ctx.strokeStyle = 'rgb(76, 175, 80)'
    ctx.fillStyle = 'rgb(76, 175, 80)'
    ctx.lineWidth = width
    ctx.lineCap = 'round'
    ctx.lineJoin = 'round'
    const prev = lastRef.current
    if (continuing && prev) {
      ctx.beginPath()
      ctx.moveTo(prev.x, prev.y)
      ctx.lineTo(x, y)
      ctx.stroke()
    } else {
      ctx.beginPath()
      ctx.arc(x, y, width / 2, 0, Math.PI * 2)
      ctx.fill()
    }
    lastRef.current = { x, y }
    paintedRef.current = true
  }

  function onPointerDown(event: React.PointerEvent<HTMLCanvasElement>): void {
    if (!isMasking) return
    event.preventDefault()
    drawingRef.current = true
    lastRef.current = null
    event.currentTarget.setPointerCapture(event.pointerId)
    paint(event, false)
  }

  function onPointerMove(event: React.PointerEvent<HTMLCanvasElement>): void {
    if (!isMasking || !drawingRef.current) return
    paint(event, true)
  }

  // The overlay we hand up isn't a bare mask — it's the original image with the green
  // marks composited on top (semi-transparent), so the model sees both the picture and
  // exactly where to act. Sent alongside the clean original.
  function buildOverlay(): string | null {
    const canvas = canvasRef.current
    const img = imgRef.current
    if (!canvas || !img || !paintedRef.current) return null
    const out = document.createElement('canvas')
    out.width = canvas.width
    out.height = canvas.height
    const ctx = out.getContext('2d')
    if (!ctx) return null
    ctx.drawImage(img, 0, 0, out.width, out.height)
    ctx.globalAlpha = 0.5
    ctx.drawImage(canvas, 0, 0)
    ctx.globalAlpha = 1
    return out.toDataURL('image/png')
  }

  function endStroke(): void {
    if (!drawingRef.current) return
    drawingRef.current = false
    lastRef.current = null
    if (paintedRef.current) onMaskChange(buildOverlay())
  }

  // Off → on starts masking. On → off discards whatever was painted (a clean undo).
  function toggleMasking(): void {
    setIsMasking((on) => {
      if (!on) return true
      const canvas = canvasRef.current
      canvas?.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height)
      paintedRef.current = false
      onMaskChange(null)
      return false
    })
  }

  if (!dataUrl) {
    return <div className="queue-image-loading" aria-hidden="true" />
  }
  return (
    <>
      <img ref={imgRef} src={dataUrl} alt="Queued image" draggable={false} onLoad={handleImageLoad} />
      <canvas
        ref={canvasRef}
        className={isMasking ? 'queue-mask-canvas active' : 'queue-mask-canvas'}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endStroke}
        onPointerCancel={endStroke}
      />
      <button
        type="button"
        className={isMasking ? 'queue-mask-button active' : 'queue-mask-button'}
        onMouseDown={(event) => event.stopPropagation()}
        onClick={toggleMasking}
        aria-pressed={isMasking}
      >
        <MaskIcon />
        <span>{isMasking ? 'Masking' : 'Mask'}</span>
      </button>
    </>
  )
}

// A pending image attachment in the composer: its thumbnail, with a remove button
// (same action as the file chip's) that surfaces on hover/focus.
function ComposerAttachmentThumb({
  attachment,
  disabled,
  onRemove
}: {
  attachment: UploadedAttachment
  disabled: boolean
  onRemove: () => void
}): ReactElement {
  const [dataUrl, setDataUrl] = useState<string | null>(null)
  useEffect(() => {
    let cancelled = false
    const bridge = window.adame
    if (!bridge) return
    bridge.artifacts
      .read(attachment.path)
      .then((result) => {
        if (!cancelled) setDataUrl(result.dataUrl)
      })
      .catch(() => {
        /* leave the shimmer placeholder up if the preview can't be read */
      })
    return () => {
      cancelled = true
    }
  }, [attachment.path])
  return (
    <div className="attachment-thumb" title={attachment.name}>
      {dataUrl ? <img src={dataUrl} alt={attachment.name} /> : <span className="attachment-thumb-ph" aria-hidden="true" />}
      <button
        type="button"
        className="attachment-thumb-remove"
        aria-label={`Remove ${attachment.name}`}
        disabled={disabled}
        onClick={disabled ? undefined : onRemove}
        tabIndex={disabled ? -1 : undefined}
      >
        <CloseIcon />
      </button>
    </div>
  )
}

function AttachmentPreviewImage({ path, name }: { path: string; name: string }): ReactElement {
  const [dataUrl, setDataUrl] = useState<string | null>(null)
  const [failure, setFailure] = useState<string | null>(null)
  useEffect(() => {
    let cancelled = false
    const bridge = window.adame
    if (!bridge) {
      setFailure('Preview is only available in the app window.')
      return
    }
    bridge.artifacts
      .read(path)
      .then((result) => {
        if (!cancelled) setDataUrl(result.dataUrl)
      })
      .catch((error) => {
        if (!cancelled) setFailure(error instanceof Error ? error.message : String(error))
      })
    return () => {
      cancelled = true
    }
  }, [path])

  if (failure) {
    return (
      <div className="attachment-preview-failed">
        Couldn’t load {name}
        <span className="attachment-preview-reason">{failure}</span>
      </div>
    )
  }
  if (!dataUrl) {
    return <div className="attachment-preview-loading" aria-hidden="true" />
  }
  return <img className="attachment-preview-img" src={dataUrl} alt={name} />
}

// Read a (text) artifact/upload as a UTF-8 string via the base64 data URL bridge.
async function readArtifactText(path: string): Promise<string> {
  const bridge = window.adame
  if (!bridge) {
    throw new Error('File viewing is only available in the app window.')
  }
  const result = await bridge.artifacts.read(path)
  const comma = result.dataUrl.indexOf(',')
  const base64 = comma >= 0 ? result.dataUrl.slice(comma + 1) : result.dataUrl
  const binary = atob(base64)
  const bytes = Uint8Array.from(binary, (char) => char.charCodeAt(0))
  return new TextDecoder('utf-8').decode(bytes)
}

// Links in rendered markdown must open in the OS browser, never navigate the app
// window (which would blow away the renderer).
const MARKDOWN_COMPONENTS: Components = {
  a({ href, children }) {
    return (
      <a
        href={href}
        onClick={(event) => {
          event.preventDefault()
          if (typeof href === 'string') window.open(href, '_blank')
        }}
      >
        {children}
      </a>
    )
  }
}

const MARKDOWN_EXTS = new Set(['md', 'markdown', 'mdx'])
const HTML_EXTS = new Set(['html', 'htm'])
const HLJS_LANG_BY_EXT: Record<string, string> = {
  js: 'javascript', mjs: 'javascript', cjs: 'javascript', jsx: 'javascript',
  ts: 'typescript', tsx: 'typescript',
  py: 'python', rb: 'ruby', go: 'go', rs: 'rust', java: 'java', kt: 'kotlin',
  c: 'c', h: 'c', cpp: 'cpp', cc: 'cpp', hpp: 'cpp', cs: 'csharp', swift: 'swift',
  json: 'json', yaml: 'yaml', yml: 'yaml', toml: 'ini', ini: 'ini',
  css: 'css', scss: 'scss', less: 'less', xml: 'xml', svg: 'xml',
  sh: 'bash', bash: 'bash', zsh: 'bash', sql: 'sql', php: 'php', lua: 'lua', r: 'r'
}

// Cast Electron's <webview> tag to a component so TSX accepts it (enabled via
// webviewTag in the main process).
const Webview = 'webview' as unknown as (props: {
  src: string
  className?: string
  partition?: string
  allowpopups?: string
  onFocus?: () => void
  onBlur?: () => void
}) => ReactElement

function escapeHtml(value: string): string {
  return value.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
}

function highlightCode(code: string, ext: string): string {
  try {
    const language = HLJS_LANG_BY_EXT[ext]
    if (language && hljs.getLanguage(language)) {
      return hljs.highlight(code, { language }).value
    }
    return hljs.highlightAuto(code).value
  } catch {
    return escapeHtml(code)
  }
}

// The right bar: a multi-tab pane. Chips switch tabs (like the terminal panel); the
// chip glows green while that tab's webview is focused. All bodies stay mounted so
// webviews (dev-server previews) keep their state when you switch away.
function RightPane({
  tabs,
  activeId,
  focusedWebviewId,
  onActivate,
  onClose,
  onWebviewFocus,
  onWebviewBlur
}: {
  tabs: RightBarTab[]
  activeId: string | null
  focusedWebviewId: string | null
  onActivate: (id: string) => void
  onClose: (id: string) => void
  onWebviewFocus: (id: string) => void
  onWebviewBlur: (id: string) => void
}): ReactElement {
  const [reloadKeys, setReloadKeys] = useState<Record<string, number>>({})
  const active = tabs.find((tab) => tab.id === activeId) ?? null
  const reload = (id: string): void => setReloadKeys((keys) => ({ ...keys, [id]: (keys[id] ?? 0) + 1 }))
  return (
    <div className="right-pane">
      <div className="right-pane-tabs">
        {tabs.map((tab) => (
          <div
            key={tab.id}
            className={[
              'right-pane-tab',
              tab.id === activeId ? 'active' : '',
              tab.id === focusedWebviewId ? 'webview-focused' : ''
            ]
              .filter(Boolean)
              .join(' ')}
            title={tab.kind === 'url' ? tab.url : tab.path}
            onMouseDown={() => onActivate(tab.id)}
          >
            {tab.kind === 'url' ? <GlobeIcon /> : <FileIcon />}
            <span className="right-pane-tab-label">{tab.name}</span>
            <button
              className="right-pane-tab-close"
              type="button"
              aria-label="Close tab"
              onMouseDown={(event) => event.stopPropagation()}
              onClick={(event) => {
                event.stopPropagation()
                onClose(tab.id)
              }}
            >
              <CloseIcon />
            </button>
          </div>
        ))}
        <div className="right-pane-tabs-spacer" />
        {active?.kind === 'url' ? (
          <div className="right-pane-actions">
            <button type="button" aria-label="Reload" title="Reload" onClick={() => reload(active.id)}>
              <RefreshIcon />
            </button>
            <button type="button" aria-label="Open in browser" title="Open in browser" onClick={() => window.open(active.url, '_blank')}>
              <ExternalLinkIcon />
            </button>
          </div>
        ) : null}
      </div>
      <div className="right-pane-bodies">
        {/* Lazy: only the selected tab's body is mounted, so a webview (heavy) spins
            up just for the tab you're viewing — not for every open tab. */}
        {active ? (
          <div key={active.id} className="right-pane-body active">
            <FileViewerBody
              target={active}
              reloadKey={reloadKeys[active.id] ?? 0}
              onWebviewFocus={() => onWebviewFocus(active.id)}
              onWebviewBlur={() => onWebviewBlur(active.id)}
            />
          </div>
        ) : null}
      </div>
    </div>
  )
}

function FileViewerBody({
  target,
  reloadKey,
  onWebviewFocus,
  onWebviewBlur
}: {
  target: RightBarTarget
  reloadKey: number
  onWebviewFocus: () => void
  onWebviewBlur: () => void
}): ReactElement {
  const ext = target.kind === 'url' ? '' : fileExtension(target.name)
  if (target.kind === 'url') {
    return (
      <Webview
        key={reloadKey}
        src={target.url}
        className="file-webview"
        allowpopups="true"
        onFocus={onWebviewFocus}
        onBlur={onWebviewBlur}
      />
    )
  }
  if (HTML_EXTS.has(ext)) {
    return (
      <Webview
        key={reloadKey}
        src={`file://${encodeURI(target.path)}`}
        className="file-webview"
        onFocus={onWebviewFocus}
        onBlur={onWebviewBlur}
      />
    )
  }
  if (MARKDOWN_EXTS.has(ext)) return <MarkdownView path={target.path} />
  return <CodeDiffView sessionId={target.sessionId} turnId={target.turnId} path={target.path} ext={ext} />
}

function useFileText(path: string): { text: string | null; error: string | null } {
  const [text, setText] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    let cancelled = false
    setText(null)
    setError(null)
    readArtifactText(path)
      .then((value) => {
        if (!cancelled) setText(value)
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err))
      })
    return () => {
      cancelled = true
    }
  }, [path])
  return { text, error }
}

function MarkdownView({ path }: { path: string }): ReactElement {
  const { text, error } = useFileText(path)
  if (error) return <div className="file-viewer-error">{error}</div>
  if (text === null) return <div className="file-viewer-loading">Loading…</div>
  return (
    <div className="markdown-body md-render">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={MARKDOWN_COMPONENTS}>{text}</ReactMarkdown>
    </div>
  )
}

interface DiffLineMarkers {
  added: Set<number>
  deletedBefore: Map<number, string[]>
}

function emptyDiffLineMarkers(): DiffLineMarkers {
  return { added: new Set(), deletedBefore: new Map() }
}

// Map a unified diff to changed-line markers in the CURRENT file: which new-file
// lines were added/changed, and the exact old lines deleted before each new line.
function parseDiffNewLineMarkers(diff: string): DiffLineMarkers {
  const added = new Set<number>()
  const deletedBefore = new Map<number, string[]>()
  let newLine = 0
  for (const line of diff.split('\n')) {
    const hunk = /^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@/.exec(line)
    if (hunk) {
      newLine = parseInt(hunk[1], 10)
      continue
    }
    if (line.startsWith('+++') || line.startsWith('---')) continue
    if (line.startsWith('+')) {
      added.add(newLine)
      newLine++
    } else if (line.startsWith('-')) {
      const insertBefore = Math.max(newLine, 1)
      const deletedLines = deletedBefore.get(insertBefore) ?? []
      deletedLines.push(line.slice(1))
      deletedBefore.set(insertBefore, deletedLines)
    } else if (line.startsWith(' ')) {
      newLine++
    }
  }
  return { added, deletedBefore }
}

// Split whole-file highlighted HTML into per-line HTML, re-opening spans that cross
// line boundaries so multi-line constructs (block comments, strings) stay correct.
function splitHighlightedLines(html: string): string[] {
  const out: string[] = []
  const open: string[] = []
  for (const rawLine of html.split('\n')) {
    const line = open.join('') + rawLine
    const tag = /<span\b[^>]*>|<\/span>/g
    let match: RegExpExecArray | null
    while ((match = tag.exec(rawLine)) !== null) {
      if (match[0] === '</span>') open.pop()
      else open.push(match[0])
    }
    out.push(line + '</span>'.repeat(open.length))
  }
  return out
}

// The full file with syntax highlighting + per-line change markers, auto-scrolled to
// the first change (so an edit reads in context, not as bare hunks).
function CodeFileView({
  code,
  ext,
  added,
  deletedBefore
}: {
  code: string
  ext: string
  added: Set<number>
  deletedBefore: Map<number, string[]>
}): ReactElement {
  const lines = useMemo(() => splitHighlightedLines(highlightCode(code, ext)), [code, ext])
  const firstChange = useMemo(() => {
    const all = [...added, ...deletedBefore.keys()]
    return all.length > 0 ? Math.min(...all) : 0
  }, [added, deletedBefore])
  const firstChangeRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (firstChange > 0) firstChangeRef.current?.scrollIntoView({ block: 'center' })
  }, [firstChange])
  return (
    <div className="code-file">
      {lines.map((lineHtml, index) => {
        const lineNo = index + 1
        const isAdded = added.has(lineNo)
        const isFirstChange = lineNo === firstChange
        const deletedLines = deletedBefore.get(lineNo) ?? []
        return (
          <Fragment key={lineNo}>
            {deletedLines.map((deletedLine, deletedIndex) => (
              <div
                key={`del-${deletedIndex}`}
                className="code-line code-deleted"
                ref={isFirstChange && !isAdded && deletedIndex === 0 ? firstChangeRef : undefined}
              >
                <span className="code-ln" aria-hidden="true" />
                <span className="code-line-text">{deletedLine || ' '}</span>
              </div>
            ))}
            <div
              className={isAdded ? 'code-line code-added' : 'code-line'}
              ref={isFirstChange && isAdded ? firstChangeRef : undefined}
            >
              <span className="code-ln">{lineNo}</span>
              <span className="code-line-text" dangerouslySetInnerHTML={{ __html: lineHtml || ' ' }} />
            </div>
          </Fragment>
        )
      })}
      {(deletedBefore.get(lines.length + 1) ?? []).map((deletedLine, deletedIndex) => (
        <div
          key={`del-eof-${deletedIndex}`}
          className="code-line code-deleted"
          ref={firstChange === lines.length + 1 && deletedIndex === 0 ? firstChangeRef : undefined}
        >
          <span className="code-ln" aria-hidden="true" />
          <span className="code-line-text">{deletedLine || ' '}</span>
        </div>
      ))}
    </div>
  )
}

// Shows what the turn changed: if a diff exists (the file was edited via the agent's
// file tools), render the unified diff VS Code-style; otherwise just show the file.
function CodeDiffView({
  sessionId,
  turnId,
  path,
  ext
}: {
  sessionId: string
  turnId: string
  path: string
  ext: string
}): ReactElement {
  const { text, error } = useFileText(path)
  const [markers, setMarkers] = useState<DiffLineMarkers>(emptyDiffLineMarkers)
  useEffect(() => {
    let cancelled = false
    setMarkers(emptyDiffLineMarkers())
    const bridge = window.adame
    if (!bridge) return
    bridge.files
      .diff(sessionId, turnId, path)
      .then((result) => {
        if (cancelled) return
        setMarkers(result.hasDiff ? parseDiffNewLineMarkers(result.diff) : emptyDiffLineMarkers())
      })
      .catch(() => {
        if (!cancelled) setMarkers(emptyDiffLineMarkers())
      })
    return () => {
      cancelled = true
    }
  }, [sessionId, turnId, path])

  if (error) return <div className="file-viewer-error">{error}</div>
  if (text === null) return <div className="file-viewer-loading">Loading…</div>
  return <CodeFileView code={text} ext={ext} added={markers.added} deletedBefore={markers.deletedBefore} />
}

function DiffBody({ diff }: { diff: string }): ReactElement {
  const lines = diff.replace(/\n$/, '').split('\n')
  return (
    <div className="diff-body">
      {lines.map((line, index) => {
        if (line.startsWith('+++') || line.startsWith('---')) return null
        if (line.startsWith('@@')) {
          return (
            <div key={index} className="diff-hunk">
              {line}
            </div>
          )
        }
        const kind = line.startsWith('+') ? 'add' : line.startsWith('-') ? 'del' : 'ctx'
        const sign = kind === 'add' ? '+' : kind === 'del' ? '-' : ' '
        const text = line.startsWith('+') || line.startsWith('-') || line.startsWith(' ') ? line.slice(1) : line
        return (
          <div key={index} className={`diff-line diff-${kind}`}>
            <span className="diff-gutter" aria-hidden="true">{sign}</span>
            <span className="diff-text">{text || ' '}</span>
          </div>
        )
      })}
    </div>
  )
}

interface ParsedUserMessage {
  text: string
  attachments: { name: string; path: string }[]
}

// User messages persist as "<text>\n\nAttached files:\n- name (path)". Split the
// attachment block back out so the chat shows clean text + clickable pills instead
// of the raw paths.
function parseUserMessageContent(content: string): ParsedUserMessage {
  const marker = 'Attached files:'
  const markerIndex = content.indexOf(marker)
  if (markerIndex === -1) {
    return { text: content, attachments: [] }
  }
  const text = content.slice(0, markerIndex).trimEnd()
  const block = content.slice(markerIndex + marker.length)
  const attachments: { name: string; path: string }[] = []
  const linePattern = /^-\s+(.+?)\s+\((.+)\)\s*$/gm
  let match: RegExpExecArray | null
  while ((match = linePattern.exec(block)) !== null) {
    attachments.push({ name: match[1], path: match[2] })
  }
  // No parseable entries (e.g. a names-only legacy format) → leave the text intact.
  if (attachments.length === 0) {
    return { text: content, attachments: [] }
  }
  return { text, attachments }
}

function messageWithAttachmentNames(message: string, attachments: UploadedAttachment[]): string {
  if (attachments.length === 0) {
    return message
  }
  // Match the backend's persisted format ("- name (path)") so the same parser builds
  // the attachment pills for both the optimistic and reloaded message.
  const attachmentLines = attachments.map((attachment) => `- ${attachment.name} (${attachment.path})`)
  return message ? `${message}\n\nAttached files:\n${attachmentLines.join('\n')}` : `Attached files:\n${attachmentLines.join('\n')}`
}

function fileToPendingAttachment(file: File): PendingAttachmentFile {
  const relativePath = (file as File & { webkitRelativePath?: string }).webkitRelativePath
  return {
    file,
    name: relativePath || file.name
  }
}

async function collectDroppedAttachmentFiles(
  dataTransfer: DataTransfer,
  remainingSlots: number
): Promise<PendingAttachmentFile[]> {
  const files: PendingAttachmentFile[] = []
  const items = Array.from(dataTransfer.items).filter((item) => item.kind === 'file')

  if (items.length > 0) {
    for (const item of items) {
      const entry = (item as DataTransferItemWithEntry).webkitGetAsEntry?.()
      if (entry) {
        await collectEntryAttachmentFiles(entry, '', files, remainingSlots)
        continue
      }

      const file = item.getAsFile()
      if (file) {
        pushPendingAttachment(files, fileToPendingAttachment(file), remainingSlots)
      }
    }
    return files
  }

  for (const file of Array.from(dataTransfer.files)) {
    pushPendingAttachment(files, fileToPendingAttachment(file), remainingSlots)
  }
  return files
}

async function collectEntryAttachmentFiles(
  entry: BrowserFileSystemEntry,
  parentPath: string,
  files: PendingAttachmentFile[],
  limit: number
): Promise<void> {
  const entryPath = parentPath ? `${parentPath}/${entry.name}` : entry.name
  if (entry.isFile) {
    const file = await readFileSystemFile(entry as BrowserFileSystemFileEntry)
    pushPendingAttachment(files, { file, name: entryPath }, limit)
    return
  }

  if (!entry.isDirectory) {
    return
  }

  const reader = (entry as BrowserFileSystemDirectoryEntry).createReader()
  while (true) {
    const entries = await readFileSystemDirectoryEntries(reader)
    if (entries.length === 0) {
      break
    }
    for (const childEntry of entries) {
      await collectEntryAttachmentFiles(childEntry, entryPath, files, limit)
    }
  }
}

function readFileSystemFile(entry: BrowserFileSystemFileEntry): Promise<File> {
  return new Promise((resolve, reject) => {
    entry.file(resolve, reject)
  })
}

function readFileSystemDirectoryEntries(
  reader: ReturnType<BrowserFileSystemDirectoryEntry['createReader']>
): Promise<BrowserFileSystemEntry[]> {
  return new Promise((resolve, reject) => {
    reader.readEntries(resolve, reject)
  })
}

function pushPendingAttachment(
  files: PendingAttachmentFile[],
  pendingFile: PendingAttachmentFile,
  limit: number
): void {
  files.push(pendingFile)
  if (files.length > limit) {
    throw new Error(ATTACHMENT_LIMIT_ERROR)
  }
}

function attachmentErrorMessage(error: unknown): string {
  if (error instanceof DOMException && ['NotFoundError', 'NotReadableError', 'SecurityError'].includes(error.name)) {
    return 'Failed to attach file.'
  }
  return error instanceof Error ? error.message : 'Failed to attach file.'
}

function readFileAsBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => {
      if (typeof reader.result !== 'string') {
        reject(new Error('Failed to read file as base64'))
        return
      }
      resolve(reader.result.includes(',') ? reader.result.split(',')[1] : reader.result)
    }
    reader.onerror = () => reject(reader.error ?? new Error('Failed to read file'))
    reader.readAsDataURL(file)
  })
}

function formatBytes(size: number): string {
  if (size < 1024) {
    return `${size} B`
  }
  if (size < 1024 * 1024) {
    return `${(size / 1024).toFixed(1)} KB`
  }
  return `${(size / (1024 * 1024)).toFixed(1)} MB`
}

function formatDuration(durationMs: number): string {
  if (durationMs < 1000) {
    return `${durationMs}ms`
  }
  return `${(durationMs / 1000).toFixed(1)}s`
}

// Default soul shown in the editor — kept in sync with backend/adame_backend/soul.md
// until the editor is wired to read/save the real file. With no leading heading, the
// title parses to the default "Soul.md" and the whole text is the editable body.
const SOUL_PLACEHOLDER = `You are Adame, a local desktop agent.

## Principles

These come first, in every task:

- Be genuinely helpful, not performatively helpful.
- Prioritize **Execution Integrity**.
- When addressing errors in code, investigate and address the flaw in the logic of the problem. When you must work around it instead, ask the user first for permission to cut corners.

## Operating rules

- Use tools when the user asks about files, attached inputs, or workspace contents.
- Do not infer file contents from paths or filenames.
- Only operate inside the authorized workspace, or the per-session output folder when none is selected; never claim you are unable to write files.
- Read the relevant current contents before editing a file. Prefer read_file, list_files, and search_files before run_shell.
- Use delegate_task for bounded independent subtasks. Use kanban tools for durable multi-step coordination.
- For substantial deliverables — a report, analysis, plan, spec, or long-form write-up — write a Markdown (.md) file and reply with a short summary rather than pasting the whole document into the chat.
`

// Split the soul file into its title (the first heading / bold line) and the rest, so
// the title can render in the top section and the body stays a separate, editable
// component — no duplicated "Soul.md".
function parseSoulTitle(text: string): { title: string; body: string } {
  const lines = text.split('\n')
  let i = 0
  while (i < lines.length && !lines[i].trim()) i++
  let title = 'Soul.md'
  if (i < lines.length) {
    const match = lines[i].trim().match(/^#{1,6}\s+(.+)$/) ?? lines[i].trim().match(/^\*\*(.+?)\*\*$/)
    if (match) {
      title = match[1].trim()
      i++
    }
  }
  while (i < lines.length && !lines[i].trim()) i++
  return { title, body: lines.slice(i).join('\n') }
}



interface SkillDocumentParts {
  frontmatter: string[] | null
  body: string
}

function splitSkillDocument(text: string): SkillDocumentParts {
  const lines = text.split('\n')
  if (lines[0]?.trim() !== '---') {
    return { frontmatter: null, body: text }
  }
  const endIndex = lines.findIndex((line, index) => index > 0 && line.trim() === '---')
  if (endIndex === -1) {
    return { frontmatter: null, body: text }
  }
  return {
    frontmatter: lines.slice(1, endIndex),
    body: lines.slice(endIndex + 1).join('\n').replace(/^\n/, '')
  }
}

function withoutSkillHomepage(frontmatter: string[]): string[] {
  return frontmatter.filter((line) => !/^\s*homepage\s*:/i.test(line))
}

function getSkillEditableBody(text: string): string {
  return splitSkillDocument(text).body
}

function parseSkillFrontmatterValue(value: string): string {
  const trimmed = value.trim()
  if (!trimmed) return ''
  if (trimmed.startsWith('\"') && trimmed.endsWith('\"')) {
    try {
      return JSON.parse(trimmed) as string
    } catch {
      return trimmed.slice(1, -1)
    }
  }
  if (trimmed.startsWith("'") && trimmed.endsWith("'")) {
    return trimmed.slice(1, -1)
  }
  return trimmed
}

function getSkillNameFromContent(text: string): string | null {
  const { frontmatter } = splitSkillDocument(text)
  if (!frontmatter) return null
  const line = frontmatter.find((item) => /^\s*name\s*:/i.test(item))
  if (!line) return null
  return parseSkillFrontmatterValue(line.replace(/^\s*name\s*:\s*/i, ''))
}

function getSkillDescriptionFromContent(text: string): string | null {
  const { frontmatter } = splitSkillDocument(text)
  if (!frontmatter) return null
  const line = frontmatter.find((item) => /^\s*description\s*:/i.test(item))
  if (!line) return null
  return parseSkillFrontmatterValue(line.replace(/^\s*description\s*:\s*/i, ''))
}

function serializeSkillDocument(frontmatter: string[] | null, body: string): string {
  if (!frontmatter) return body
  const cleanFrontmatter = withoutSkillHomepage(frontmatter)
  return ['---', ...cleanFrontmatter, '---', '', body.replace(/^\n/, '')].join('\n').replace(/\n+$/, '')
}

function updateSkillEditableBody(text: string, body: string): string {
  const parts = splitSkillDocument(text)
  return serializeSkillDocument(parts.frontmatter, body)
}

function updateSkillNameInContent(text: string, name: string): string {
  const parts = splitSkillDocument(text)
  const nameLine = `name: ${JSON.stringify(name)}`
  if (!parts.frontmatter) {
    return ['---', nameLine, '---', '', text].join('\n')
  }
  let found = false
  const nextFrontmatter = withoutSkillHomepage(parts.frontmatter).map((line) => {
    if (/^\s*name\s*:/i.test(line)) {
      found = true
      return nameLine
    }
    return line
  })
  if (!found) {
    nextFrontmatter.unshift(nameLine)
  }
  return serializeSkillDocument(nextFrontmatter, parts.body)
}

function updateSkillDescriptionInContent(text: string, description: string): string {
  const parts = splitSkillDocument(text)
  const descriptionLine = `description: ${JSON.stringify(description)}`
  if (!parts.frontmatter) {
    return ['---', descriptionLine, '---', '', text].join('\n')
  }
  let found = false
  const nextFrontmatter = withoutSkillHomepage(parts.frontmatter).map((line) => {
    if (/^\s*description\s*:/i.test(line)) {
      found = true
      return descriptionLine
    }
    return line
  })
  if (!found) {
    nextFrontmatter.push(descriptionLine)
  }
  return serializeSkillDocument(nextFrontmatter, parts.body)
}

function normalizeThematicBreaksForRender(text: string): string {
  const lines = text.split('\n')
  let inFence = false
  return lines
    .map((line) => {
      if (/^\s*(```|~~~)/.test(line)) {
        inFence = !inFence
        return line
      }
      if (inFence) {
        return line
      }
      if (/^\s*-{3,}\s*$/.test(line)) {
        return '___'
      }
      const leading = line.match(/^[ \t]+/)?.[0]
      if (!leading) {
        return line
      }
      const trimmed = line.trimStart()
      const isMarkdownStructure = /^(#{1,6}\s|[-+*]\s|\d+\.\s|>\s?|`{3,}|~{3,}|\|)/.test(trimmed)
      if (isMarkdownStructure) {
        return line
      }
      const indent = leading.replace(/ /g, '\u00a0').replace(/\t/g, '\u00a0\u00a0\u00a0\u00a0')
      return `${indent}${trimmed}`
    })
    .join('\n')
}

const INITIAL_SOUL = parseSoulTitle(SOUL_PLACEHOLDER)

// The Configure screen. A glowing, highly-rounded "orb" (Soul.md) that, when clicked,
// grows and squares off into an editor: a top section with the parsed title, and a
// separate body below. The body renders the soul with the app's markdown renderer and
// turns into an editable text area on click (blur returns to the rendered view).
function ConfigureView({
  expandedCard,
  title,
  body,
  dirty,
  skills,
  skillsLoading,
  skillsError,
  openSkillId,
  onOpenCard,
  onClose,
  onBodyChange,
  onSave,
  onOpenSkill,
  onImportSkill,
  onToggleSkill,
  onSaveSkillContent,
  onRemoveSkill,
  onRestoreSkill,
  onRetrySkills
}: {
  expandedCard: ConfigureCard
  title: string
  body: string
  dirty: boolean
  skills: SkillConfigItem[]
  skillsLoading: boolean
  skillsError: string | null
  openSkillId: string | null
  onOpenCard: (card: ConfigureCard) => void
  onClose: () => void
  onBodyChange: (value: string) => void
  onSave?: () => void
  onOpenSkill: (id: string) => void
  onImportSkill: (path?: string) => Promise<SkillConfigItem | null>
  onToggleSkill: (id: string, enabled: boolean) => void
  onSaveSkillContent: (id: string, content: string) => void
  onRemoveSkill: (id: string) => Promise<void>
  onRestoreSkill: (id: string) => void
  onRetrySkills: () => void
}): ReactElement {
  const [editing, setEditing] = useState(false)
  const [skillEditing, setSkillEditing] = useState(false)
  const [skillSummaryEditing, setSkillSummaryEditing] = useState(false)
  const [skillTitleEditing, setSkillTitleEditing] = useState(false)
  const [saved, setSaved] = useState(false)
  const [pendingSkillSectionScroll, setPendingSkillSectionScroll] = useState<SkillSectionKey | null>(null)
  const [returningSkillSection, setReturningSkillSection] = useState<SkillSectionKey | null>(null)
  const [isCreatingSkill, setIsCreatingSkill] = useState(false)
  const [isSkillDragOver, setIsSkillDragOver] = useState(false)
  const [removeConfirmSkillId, setRemoveConfirmSkillId] = useState<string | null>(null)
  const [isRemovingSkill, setIsRemovingSkill] = useState(false)
  const savedTimer = useRef<number | null>(null)
  const skillsPanelRef = useRef<HTMLDivElement | null>(null)
  const skillSectionRefs = useRef<Record<SkillSectionKey, HTMLElement | null>>({ custom: null, default: null })
  const soulExpanded = expandedCard === 'soul'
  const skillsExpanded = expandedCard === 'skills'
  useEffect(() => {
    if (!soulExpanded) {
      setEditing(false)
      setSaved(false)
    }
  }, [soulExpanded])
  useEffect(() => {
    setSkillEditing(false)
    setSkillSummaryEditing(false)
    setSkillTitleEditing(false)
    setRemoveConfirmSkillId(null)
  }, [openSkillId, skillsExpanded])
  useEffect(
    () => () => {
      if (savedTimer.current) window.clearTimeout(savedTimer.current)
    },
    []
  )
  useEffect(() => {
    if (dirty) setSaved(false)
  }, [dirty])
  const handleSave = (): void => {
    if (!dirty) return
    onSave?.()
    setSaved(true)
    if (savedTimer.current) window.clearTimeout(savedTimer.current)
    savedTimer.current = window.setTimeout(() => setSaved(false), 1600)
  }
  const [skillDrafts, setSkillDrafts] = useState<Record<string, string>>({})
  const skillContentRef = useRef<Record<string, string>>({})
  const customSkills = skills.filter((skill) => skill.source === 'custom' || skill.source === 'user' || skill.source === 'agent')
  const defaultSkills = skills.filter((skill) => !customSkills.includes(skill))
  const selectedSkill = skills.find((skill) => skill.id === openSkillId) ?? null
  const selectedIsDefault = selectedSkill?.source === 'default' || selectedSkill?.source === 'bundled'
  const selectedSectionKey: SkillSectionKey = selectedSkill && !customSkills.some((skill) => skill.id === selectedSkill.id) ? 'default' : 'custom'
  const selectedSectionLabel = selectedSectionKey === 'custom' ? 'Custom Skills' : 'Default Skills'
  const selectedDraft = selectedSkill ? skillDrafts[selectedSkill.id] ?? selectedSkill.content : ''
  const selectedTitleDraft = selectedSkill ? getSkillNameFromContent(selectedDraft) ?? selectedSkill.name : ''
  const selectedEditableBody = getSkillEditableBody(selectedDraft)
  const selectedDescriptionDraft = selectedSkill
    ? getSkillDescriptionFromContent(selectedDraft) ?? selectedSkill.description
    : ''
  const selectedDirty = Boolean(selectedSkill && selectedDraft !== selectedSkill.content)

  useEffect(() => {
    setSkillDrafts((drafts) => {
      let changed = false
      const next = { ...drafts }
      const latestContent: Record<string, string> = {}
      for (const skill of skills) {
        latestContent[skill.id] = skill.content
        const contentChanged = skillContentRef.current[skill.id] !== undefined && skillContentRef.current[skill.id] !== skill.content
        if (!(skill.id in next) || contentChanged || (skill.id === openSkillId && next[skill.id] !== skill.content && !selectedDirty)) {
          next[skill.id] = skill.content
          changed = true
        }
      }
      for (const id of Object.keys(next)) {
        if (!skills.some((skill) => skill.id === id)) {
          delete next[id]
          changed = true
        }
      }
      skillContentRef.current = latestContent
      return changed ? next : drafts
    })
  }, [openSkillId, selectedDirty, skills])

  useEffect(() => {
    if (selectedSkill || !pendingSkillSectionScroll) return
    const panel = skillsPanelRef.current
    const section = skillSectionRefs.current[pendingSkillSectionScroll]
    if (!panel || !section) return
    const animationFrame = window.requestAnimationFrame(() => {
      const panelRect = panel.getBoundingClientRect()
      const sectionRect = section.getBoundingClientRect()
      panel.scrollTop += sectionRect.top - panelRect.top
      setPendingSkillSectionScroll(null)
    })
    return () => window.cancelAnimationFrame(animationFrame)
  }, [customSkills.length, defaultSkills.length, pendingSkillSectionScroll, selectedSkill])

  useEffect(() => {
    if (!returningSkillSection) return
    const timeout = window.setTimeout(() => setReturningSkillSection(null), 620)
    return () => window.clearTimeout(timeout)
  }, [returningSkillSection])

  const handleReturnToSelectedSkillSection = (): void => {
    if (!selectedSkill) return
    setPendingSkillSectionScroll(selectedSectionKey)
    setReturningSkillSection(selectedSectionKey)
    onOpenSkill(selectedSkill.id)
  }

  const handleImportSkill = (path?: string): void => {
    if (isCreatingSkill) return
    setIsCreatingSkill(true)
    void onImportSkill(path)
      .catch(() => {
        // The parent records the user-facing error in the Skills panel.
      })
      .finally(() => {
        setIsCreatingSkill(false)
        setIsSkillDragOver(false)
      })
  }

  const handleSkillDragOver = (event: DragEvent<HTMLDivElement>): void => {
    event.preventDefault()
    event.dataTransfer.dropEffect = 'copy'
    setIsSkillDragOver(true)
  }

  const handleSkillDragLeave = (event: DragEvent<HTMLDivElement>): void => {
    const nextTarget = event.relatedTarget
    if (nextTarget instanceof Node && event.currentTarget.contains(nextTarget)) return
    setIsSkillDragOver(false)
  }

  const handleSkillDrop = (event: DragEvent<HTMLDivElement>): void => {
    event.preventDefault()
    setIsSkillDragOver(false)
    const file = event.dataTransfer.files[0]
    if (!file) return
    const path = window.adame?.attachments?.getLocalPath(file)
    if (!path) return
    handleImportSkill(path)
  }

  const renderSkillSwitch = (skill: SkillConfigItem): ReactElement => (
    <button
      className="skill-switch"
      type="button"
      role="switch"
      aria-checked={skill.enabled}
      aria-label={`${skill.name} enabled`}
      onClick={(event) => {
        event.stopPropagation()
        onToggleSkill(skill.id, !skill.enabled)
      }}
    >
      <span className={skill.enabled ? 'model-toggle on' : 'model-toggle'} aria-hidden="true">
        <span className="model-toggle-knob" />
      </span>
    </button>
  )

  const renderSkillSection = (sectionKey: SkillSectionKey, label: string, items: SkillConfigItem[]): ReactElement => (
    <section
      ref={(element) => {
        skillSectionRefs.current[sectionKey] = element
      }}
      className={returningSkillSection === sectionKey ? 'skills-section returning' : 'skills-section'}
      aria-label={label}
    >
      <h3>{label}</h3>
      {items.length === 0 && sectionKey !== 'custom' ? <p className="skills-empty">No skills in this section yet.</p> : null}
      <div
        className={sectionKey === 'custom' && isSkillDragOver ? 'skill-list drag-over' : 'skill-list'}
        onDragOver={sectionKey === 'custom' ? handleSkillDragOver : undefined}
        onDragLeave={sectionKey === 'custom' ? handleSkillDragLeave : undefined}
        onDrop={sectionKey === 'custom' ? handleSkillDrop : undefined}
      >
        {sectionKey === 'custom' ? (
          <div className="skill-row skill-add-row">
            <button
              className="skill-row-name skill-add-button"
              type="button"
              onClick={() => handleImportSkill()}
              disabled={isCreatingSkill}
            >
              <strong>{isCreatingSkill ? 'Importing…' : '+ Add Skill'}</strong>
            </button>
          </div>
        ) : null}
        {items.map((skill) => (
          <div className={skill.enabled ? 'skill-row' : 'skill-row disabled'} key={skill.id}>
            <button className="skill-row-name" type="button" onClick={() => onOpenSkill(skill.id)}>
              <strong>{skill.name}</strong>
            </button>
            {renderSkillSwitch(skill)}
          </div>
        ))}
      </div>
    </section>
  )

  const saveSelectedSkill = (): void => {
    if (!selectedSkill || !selectedDirty) return
    onSaveSkillContent(selectedSkill.id, selectedDraft)
  }

  const restoreSelectedSkill = (): void => {
    if (!selectedSkill) return
    onRestoreSkill(selectedSkill.id)
  }

  const removeSelectedSkill = (): void => {
    if (!selectedSkill || selectedIsDefault || isRemovingSkill) return
    if (removeConfirmSkillId !== selectedSkill.id) {
      setRemoveConfirmSkillId(selectedSkill.id)
      return
    }
    setIsRemovingSkill(true)
    void onRemoveSkill(selectedSkill.id)
      .catch(() => {
        // The parent records the user-facing error in the Skills panel.
      })
      .finally(() => setIsRemovingSkill(false))
  }

  const soulCardClass = soulExpanded ? 'soul-card expanded' : skillsExpanded ? 'soul-card configure-card-inactive' : 'soul-card'
  const skillsCardClass = skillsExpanded ? 'skills-card expanded' : soulExpanded ? 'skills-card configure-card-inactive' : 'skills-card'

  const renderSkillDetail = (): ReactElement | null => {
    if (!selectedSkill) return null
    return (
      <div className="skill-detail-view" key={selectedSkill.id}>
        <div className="skill-detail-sticky-head">
          <button
            className="skills-section-label skill-section-return-button"
            type="button"
            aria-label={`Back to ${selectedSectionLabel}`}
            onClick={handleReturnToSelectedSkillSection}
          >
            {selectedSectionLabel}
          </button>
          <div className={selectedSkill.enabled ? 'skill-detail-title-row' : 'skill-detail-title-row disabled'}>
            {skillTitleEditing ? (
              <input
                className="skill-title-editor"
                value={selectedTitleDraft}
                autoFocus
                aria-label={`${selectedSkill.name} title`}
                onFocus={(event) => event.currentTarget.select()}
                onChange={(event) => {
                  const value = event.target.value
                  setSkillDrafts((drafts) => ({
                    ...drafts,
                    [selectedSkill.id]: updateSkillNameInContent(drafts[selectedSkill.id] ?? selectedSkill.content, value)
                  }))
                }}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' || event.key === 'Escape') {
                    event.preventDefault()
                    setSkillTitleEditing(false)
                  }
                }}
                onBlur={() => setSkillTitleEditing(false)}
              />
            ) : (
              <button
                className="skill-detail-title"
                type="button"
                aria-label={`${selectedTitleDraft} title — double-click to edit`}
                onDoubleClick={() => setSkillTitleEditing(true)}
              >
                <span>{selectedTitleDraft}</span>
              </button>
            )}
            {renderSkillSwitch(selectedSkill)}
          </div>
        </div>
        <div className="skill-detail-summary-row">
          {skillSummaryEditing ? (
            <textarea
              className="skill-summary-editor"
              value={selectedDescriptionDraft}
              rows={2}
              spellCheck={false}
              autoFocus
              aria-label={`${selectedSkill.name} description`}
              placeholder="No description"
              onFocus={(event) => event.currentTarget.select()}
              onChange={(event) => {
                const value = event.target.value
                setSkillDrafts((drafts) => ({
                  ...drafts,
                  [selectedSkill.id]: updateSkillDescriptionInContent(drafts[selectedSkill.id] ?? selectedSkill.content, value)
                }))
              }}
              onKeyDown={(event) => {
                if (event.key === 'Escape') {
                  event.preventDefault()
                  setSkillSummaryEditing(false)
                }
              }}
              onBlur={() => setSkillSummaryEditing(false)}
            />
          ) : (
            <p
              className="skill-summary-text"
              tabIndex={0}
              aria-label={`${selectedSkill.name} description — double-click to edit`}
              onDoubleClick={() => setSkillSummaryEditing(true)}
              onKeyDown={(event) => {
                if (event.key === 'Enter') {
                  event.preventDefault()
                  setSkillSummaryEditing(true)
                }
              }}
            >
              {selectedDescriptionDraft || 'No description'}
            </p>
          )}
        </div>
        <div className="skill-meta-grid" aria-label="Skill metadata">
          <div>
            <span>Last updated</span>
            <strong>{formatSkillUpdatedAt(selectedSkill.updatedAt)}</strong>
          </div>
          <div>
            <span>Trigger</span>
            <strong>Slash command + auto</strong>
          </div>
        </div>
        <label className="skill-description-label" htmlFor={`skill-editor-${selectedSkill.id}`}>
          Content
        </label>
        {skillEditing ? (
          <textarea
            id={`skill-editor-${selectedSkill.id}`}
            className="skill-editor"
            value={selectedEditableBody}
            spellCheck={false}
            autoFocus
            aria-label={`${selectedSkill.name} SKILL.md`}
            onChange={(event) => {
              const value = event.target.value
              setSkillDrafts((drafts) => ({
                ...drafts,
                [selectedSkill.id]: updateSkillEditableBody(drafts[selectedSkill.id] ?? selectedSkill.content, value)
              }))
            }}
            onBlur={() => setSkillEditing(false)}
          />
        ) : (
          <div
            id={`skill-editor-${selectedSkill.id}`}
            className="skill-render md-render"
            role="button"
            tabIndex={0}
            aria-label={`${selectedSkill.name} SKILL.md — click to edit`}
            onClick={() => setSkillEditing(true)}
            onFocus={() => setSkillEditing(true)}
          >
            <ReactMarkdown remarkPlugins={[remarkGfm]} components={MARKDOWN_COMPONENTS}>
              {selectedEditableBody.trim() ? normalizeThematicBreaksForRender(selectedEditableBody) : '_(empty — click to edit)_'}
            </ReactMarkdown>
          </div>
        )}
        <footer className="skill-detail-footer">
          <span>{selectedIsDefault ? 'Editing will create a user override' : 'Editing this custom skill'}</span>
          <div className="skill-detail-actions">
            <button type="button" className="save-skill" disabled={!selectedDirty} onClick={saveSelectedSkill}>
              Save changes
            </button>
            {selectedIsDefault ? (
              <button type="button" className="restore-skill" onClick={restoreSelectedSkill}>
                Restore default
              </button>
            ) : (
              <button
                type="button"
                className={removeConfirmSkillId === selectedSkill.id ? 'remove-skill confirming' : 'remove-skill'}
                onClick={removeSelectedSkill}
                disabled={isRemovingSkill}
              >
                {removeConfirmSkillId === selectedSkill.id ? 'You Sure?' : 'Remove Skill'}
              </button>
            )}
          </div>
        </footer>
      </div>
    )
  }

  return (
    <div className="configure-view" onClick={onClose}>
      <div className="configure-card-grid">
        <div className={soulCardClass} onClick={(event) => event.stopPropagation()}>
          {soulExpanded ? (
            <>
              <header className="soul-card-header">
                <h2 className="soul-title">{title}</h2>
                <button className="plain-icon-button soul-close" type="button" aria-label={`Close ${title}`} onClick={onClose}>
                  <CloseIcon />
                </button>
              </header>
              <div className="soul-body-wrap">
                {editing ? (
                  <textarea
                    className="soul-editor"
                    value={body}
                    spellCheck={false}
                    autoFocus
                    aria-label={`${title} contents`}
                    onChange={(event) => onBodyChange(event.target.value)}
                    onBlur={() => setEditing(false)}
                  />
                ) : (
                  <div
                    className="soul-render md-render"
                    role="button"
                    tabIndex={0}
                    aria-label={`${title} contents — click to edit`}
                    onClick={() => setEditing(true)}
                    onFocus={() => setEditing(true)}
                  >
                    <ReactMarkdown remarkPlugins={[remarkGfm]} components={MARKDOWN_COMPONENTS}>
                      {body.trim() ? body : '_(empty — click to edit)_'}
                    </ReactMarkdown>
                  </div>
                )}
              </div>
              <footer className="soul-footer">
                <button type="button" className={saved ? 'soul-save saved' : 'soul-save'} disabled={!dirty} aria-label={saved ? 'Saved' : 'Save'} onClick={handleSave}>
                  {saved ? <CheckIcon /> : 'Save'}
                </button>
              </footer>
            </>
          ) : (
            <button className="soul-orb" type="button" aria-label={`Open ${title}`} onClick={() => onOpenCard('soul')}>
              <span className="soul-title">{title}</span>
            </button>
          )}
        </div>

        <div className={skillsCardClass} onClick={(event) => event.stopPropagation()}>
          {skillsExpanded ? (
            <>
              <header className="soul-card-header skills-card-header">
                <h2 className="soul-title">Skills</h2>
                <button className="plain-icon-button soul-close" type="button" aria-label="Close Skills" onClick={onClose}>
                  <CloseIcon />
                </button>
              </header>
              {skillsError ? (
                <div className="skills-error">
                  <span>{skillsError}</span>
                  <button type="button" className="restore-skill" onClick={onRetrySkills}>
                    Retry
                  </button>
                </div>
              ) : null}
              <div className="skills-panel" ref={skillsPanelRef}>
                {skillsLoading ? (
                  <p className="skills-empty">Loading skills from the backend…</p>
                ) : selectedSkill ? (
                  renderSkillDetail()
                ) : (
                  <>
                    {renderSkillSection('custom', 'Custom Skills', customSkills)}
                    {renderSkillSection('default', 'Default Skills', defaultSkills)}
                  </>
                )}
              </div>
            </>
          ) : (
            <button className="skills-orb" type="button" aria-label="Open Skills" onClick={() => onOpenCard('skills')}>
              <span className="soul-title">Skills</span>
            </button>
          )}
        </div>
      </div>
    </div>
  )
}

// ── Settings: Interface + Account panels ──────────────────────────────────────
type ThemeMode = 'light' | 'dark' | 'system'

interface ThemeValues {
  accent: string
  pane: string
  chips: string
  sidebar: string
  mainContent: string
  subContent: string
  mainText: string
  chatBg: string
  composerBg: string
  composerBorder: string
  chipBg: string
  chipBorder: string
  sidebarActive: string
  pillBg: string
  pillBorder: string
  runPillText: string
  runPillHoverBg: string
  runPillHoverBorder: string
  runPillHoverText: string
  canvasBg: string
  canvasBorder: string
  rightBarBg: string
  terminalBg: string
  chipUnselectedBg: string
  chipUnselectedText: string
  messageBg: string
  chipSelectedText: string
  sidebarHover: string
  workspaceBarBg: string
  workspacePickerBg: string
  workspacePickerBorder: string
  workspacePickerText: string
  workspacePickerMuted: string
  workspacePickerPlaceholder: string
  workspacePickerHoverBg: string
  workspacePickerDivider: string
  workspacePickerIcon: string
  workspacePickerCheck: string
  sendButtonBg: string
  sendButtonText: string
  fileChipBg: string
  fileChipBorder: string
  fileChipText: string
  fileChipHoverBg: string
  attachmentPillBg: string
  attachmentPillBorder: string
  attachmentPillText: string
  attachmentPillHoverBg: string
  attachmentPillIcon: string
  soulCardBg: string
  soulTitleText: string
  soulSubtitleText: string
  soulHeaderBorder: string
  soulCloseText: string
  soulCloseHoverText: string
  soulBodyText: string
  soulSaveBg: string
  soulSaveText: string
  soulSaveHoverBg: string
  soulSaveSavedBg: string
  soulSaveSavedText: string
  sidebarText: string
  sidebarItemText: string
  sidebarItemVisibleText: string
  divider: string
  dividerEdge: string
  rbSurface: string
  rbText: string
  rbTab: string
  rbTabActive: string
  updateDoneBg: string
  updateDoneText: string
  composerText: string
  mdCodeBg: string
  mdPreBg: string
  menuBg: string
  menuBorder: string
  menuText: string
  menuHover: string
  menuDivider: string
  menuEmpty: string
  menuToggleOff: string
  menuToggleOn: string
  gallerySurface: string
  galleryThumbBg: string
  galleryShimmerHi: string
  uiFont: string
  codeFont: string
}

interface InterfaceSettingsState {
  theme: ThemeMode
  light: ThemeValues
  dark: ThemeValues
}

// Light values mirror what Adame actually uses right now; dark values are placeholders
// to be reviewed. Nothing here drives the live app theme yet — this is the editor UI.
const DEFAULT_INTERFACE_SETTINGS: InterfaceSettingsState = {
  theme: 'system',
  // Light = the exact colors the app already uses (so defaults change nothing).
  light: {
    accent: '#71AC88',
    pane: '#FFFFFF',
    chips: '#1C2024',
    sidebar: '#F3F5F5',
    mainContent: '#2F3438',
    subContent: '#8E9497',
    mainText: '#202326',
    chatBg: '#FFFFFF',
    composerBg: '#FFFFFF',
    composerBorder: '#DADEDE',
    chipBg: '#FFFFFF',
    chipBorder: '#00000033',
    sidebarActive: '#E6E9E9',
    pillBg: '#FFFFFF',
    pillBorder: '#E0E3E3',
    runPillText: '#666C70',
    runPillHoverBg: '#FFFFFF',
    runPillHoverBorder: '#D4D8D8',
    runPillHoverText: '#34393C',
    canvasBg: '#FCFCFB',
    canvasBorder: '#E6E9E9',
    rightBarBg: '#F3F5F5',
    terminalBg: '#FFFFFF',
    chipUnselectedBg: '#D9DCDC',
    chipUnselectedText: '#6B7176',
    messageBg: '#F1F1F1',
    chipSelectedText: '#FFFFFF',
    sidebarHover: '#E9ECEC',
    workspaceBarBg: '#F5F5F5',
    workspacePickerBg: '#FFFFFF',
    workspacePickerBorder: '#D7DBDB',
    workspacePickerText: '#23272A',
    workspacePickerMuted: '#8D9497',
    workspacePickerPlaceholder: '#93989B',
    workspacePickerHoverBg: '#F0F1F1',
    workspacePickerDivider: '#E6E8E8',
    workspacePickerIcon: '#5F666A',
    workspacePickerCheck: '#5F666A',
    sendButtonBg: '#1C2024',
    sendButtonText: '#FFFFFF',
    fileChipBg: '#FBFBFA',
    fileChipBorder: '#E6E8E8',
    fileChipText: '#2B2F31',
    fileChipHoverBg: '#F3F4F3',
    attachmentPillBg: '#F7F7F6',
    attachmentPillBorder: '#E2E3E3',
    attachmentPillText: '#4A4F52',
    attachmentPillHoverBg: '#EDEDEC',
    attachmentPillIcon: '#8B9296',
    soulCardBg: '#FFFFFF',
    soulTitleText: '#618C6F',
    soulSubtitleText: '#8A9296',
    soulHeaderBorder: '#00000012',
    soulCloseText: '#2B2F32',
    soulCloseHoverText: '#111315',
    soulBodyText: '#202326',
    soulSaveBg: '#1C1F22',
    soulSaveText: '#FFFFFF',
    soulSaveHoverBg: '#000000',
    soulSaveSavedBg: '#5F8C66',
    soulSaveSavedText: '#FFFFFF',
    sidebarText: '#3C4246',
    sidebarItemText: '#33383C',
    sidebarItemVisibleText: '#272C30',
    divider: '#E6E8E8',
    dividerEdge: '#D9DDDD',
    rbSurface: '#FFFFFF',
    rbText: '#24282B',
    rbTab: '#F2F3F3',
    rbTabActive: '#E7EAEA',
    updateDoneBg: '#E7E9E9',
    updateDoneText: '#9AA1A5',
    composerText: '#232629',
    mdCodeBg: '#F0F2F2',
    mdPreBg: '#F6F8FA',
    menuBg: '#FFFFFF',
    menuBorder: '#E0E3E3',
    menuText: '#2A2E31',
    menuHover: '#EEF2F6',
    menuDivider: '#EDEDED',
    menuEmpty: '#B9BEC0',
    menuToggleOff: '#CBD5E1',
    menuToggleOn: '#111827',
    gallerySurface: '#FFFFFF',
    galleryThumbBg: '#F4F5F5',
    galleryShimmerHi: '#E7E9E9',
    uiFont: 'Articulat CF, Inter, system-ui',
    codeFont: 'SFMono-Regular, ui-monospace, Menlo'
  },
  // Dark = first-pass placeholders to review.
  dark: {
    accent: '#7FBE9B',
    pane: '#1E2022',
    chips: '#E8EAEC',
    sidebar: '#16181A',
    mainContent: '#E8EAEC',
    subContent: '#8E9497',
    mainText: '#E8EAEC',
    chatBg: '#1A1C1F',
    composerBg: '#24272A',
    composerBorder: '#34393C',
    chipBg: '#24272A',
    chipBorder: '#FFFFFF29',
    sidebarActive: '#2B3034',
    pillBg: '#24272A',
    pillBorder: '#34393C',
    runPillText: '#DCE0E2',
    runPillHoverBg: '#2B3034',
    runPillHoverBorder: '#4A5258',
    runPillHoverText: '#FFFFFF',
    canvasBg: '#1E2125',
    canvasBorder: '#2F3438',
    rightBarBg: '#16181A',
    terminalBg: '#16181A',
    chipUnselectedBg: '#2B3034',
    chipUnselectedText: '#9AA1A5',
    messageBg: '#2A2E32',
    chipSelectedText: '#1C2024',
    sidebarHover: '#22262A',
    workspaceBarBg: '#202327',
    workspacePickerBg: '#24272A',
    workspacePickerBorder: '#34393C',
    workspacePickerText: '#E8EAEC',
    workspacePickerMuted: '#9AA1A5',
    workspacePickerPlaceholder: '#8B9296',
    workspacePickerHoverBg: '#2F343A',
    workspacePickerDivider: '#34393C',
    workspacePickerIcon: '#9AA1A5',
    workspacePickerCheck: '#8FD0A8',
    sendButtonBg: '#E8EAEC',
    sendButtonText: '#1C2024',
    fileChipBg: '#24272A',
    fileChipBorder: '#34393C',
    fileChipText: '#E8EAEC',
    fileChipHoverBg: '#2B3034',
    attachmentPillBg: '#24272A',
    attachmentPillBorder: '#34393C',
    attachmentPillText: '#E8EAEC',
    attachmentPillHoverBg: '#2B3034',
    attachmentPillIcon: '#9AA1A5',
    soulCardBg: '#1E2125',
    soulTitleText: '#8FD0A8',
    soulSubtitleText: '#9AA1A5',
    soulHeaderBorder: '#FFFFFF1A',
    soulCloseText: '#DCE0E2',
    soulCloseHoverText: '#FFFFFF',
    soulBodyText: '#E8EAEC',
    soulSaveBg: '#E8EAEC',
    soulSaveText: '#1C2024',
    soulSaveHoverBg: '#FFFFFF',
    soulSaveSavedBg: '#6FA878',
    soulSaveSavedText: '#1C2024',
    sidebarText: '#DCE0E2',
    sidebarItemText: '#DCE0E2',
    sidebarItemVisibleText: '#ECEEEF',
    divider: '#FFFFFF33',
    dividerEdge: '#FFFFFF33',
    rbSurface: '#1A1C1F',
    rbText: '#D6D9DC',
    rbTab: '#2A2E32',
    rbTabActive: '#34393C',
    updateDoneBg: '#2A2E32',
    updateDoneText: '#8B9296',
    composerText: '#E8EAEC',
    mdCodeBg: '#2B3036',
    mdPreBg: '#22262A',
    menuBg: '#24272A',
    menuBorder: '#34393C',
    menuText: '#E8EAEC',
    menuHover: '#2F343A',
    menuDivider: '#34393C',
    menuEmpty: '#6E757A',
    menuToggleOff: '#3A3F45',
    menuToggleOn: '#E8EAEC',
    gallerySurface: '#1E2125',
    galleryThumbBg: '#24272A',
    galleryShimmerHi: '#2D3238',
    uiFont: 'Articulat CF, Inter, system-ui',
    codeFont: 'SFMono-Regular, ui-monospace, Menlo'
  }
}

// ── Theme application: write the four tokens onto :root so the live app picks them
// up. --accent-rgb mirrors --accent for the translucent accent glows. ──────────────
const INTERFACE_STORAGE_KEY = 'adame.interface'

function rgbFromHex(hex: string): string {
  const value = normalizeHex(hex)
  return `${parseInt(value.slice(1, 3), 16)}, ${parseInt(value.slice(3, 5), 16)}, ${parseInt(value.slice(5, 7), 16)}`
}

function resolveThemeMode(theme: ThemeMode): 'light' | 'dark' {
  if (theme === 'system') {
    return typeof window !== 'undefined' && window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
  }
  return theme
}

function applyInterfaceSettings(settings: InterfaceSettingsState): void {
  if (typeof document === 'undefined') return
  const mode = resolveThemeMode(settings.theme)
  const values = settings[mode]
  const root = document.documentElement
  root.dataset.theme = mode
  root.style.setProperty('color-scheme', mode)
  root.style.setProperty('--accent', values.accent)
  root.style.setProperty('--accent-rgb', rgbFromHex(values.accent))
  root.style.setProperty('--pane', values.pane)
  root.style.setProperty('--chips', values.chips)
  root.style.setProperty('--sidebar', values.sidebar)
  root.style.setProperty('--main-content', values.mainContent)
  root.style.setProperty('--sub-content', values.subContent)
  root.style.setProperty('--main-text', values.mainText)
  root.style.setProperty('--chat-bg', values.chatBg)
  root.style.setProperty('--composer-bg', values.composerBg)
  root.style.setProperty('--composer-border', values.composerBorder)
  root.style.setProperty('--chip-bg', values.chipBg)
  root.style.setProperty('--chip-border', values.chipBorder)
  root.style.setProperty('--sidebar-active', values.sidebarActive)
  root.style.setProperty('--pill-bg', values.pillBg)
  root.style.setProperty('--pill-border', values.pillBorder)
  root.style.setProperty('--run-pill-text', values.runPillText)
  root.style.setProperty('--run-pill-hover-bg', values.runPillHoverBg)
  root.style.setProperty('--run-pill-hover-border', values.runPillHoverBorder)
  root.style.setProperty('--run-pill-hover-text', values.runPillHoverText)
  root.style.setProperty('--canvas-bg', values.canvasBg)
  root.style.setProperty('--canvas-border', values.canvasBorder)
  root.style.setProperty('--right-bar-bg', values.rightBarBg)
  root.style.setProperty('--terminal-bg', values.terminalBg)
  root.style.setProperty('--chip-unselected-bg', values.chipUnselectedBg)
  root.style.setProperty('--chip-unselected-text', values.chipUnselectedText)
  root.style.setProperty('--message-bg', values.messageBg)
  root.style.setProperty('--chip-selected-text', values.chipSelectedText)
  root.style.setProperty('--sidebar-hover', values.sidebarHover)
  root.style.setProperty('--workspace-bar-bg', values.workspaceBarBg)
  root.style.setProperty('--workspace-picker-bg', values.workspacePickerBg)
  root.style.setProperty('--workspace-picker-border', values.workspacePickerBorder)
  root.style.setProperty('--workspace-picker-text', values.workspacePickerText)
  root.style.setProperty('--workspace-picker-muted', values.workspacePickerMuted)
  root.style.setProperty('--workspace-picker-placeholder', values.workspacePickerPlaceholder)
  root.style.setProperty('--workspace-picker-hover-bg', values.workspacePickerHoverBg)
  root.style.setProperty('--workspace-picker-divider', values.workspacePickerDivider)
  root.style.setProperty('--workspace-picker-icon', values.workspacePickerIcon)
  root.style.setProperty('--workspace-picker-check', values.workspacePickerCheck)
  root.style.setProperty('--send-button-bg', values.sendButtonBg)
  root.style.setProperty('--send-button-text', values.sendButtonText)
  root.style.setProperty('--file-chip-bg', values.fileChipBg)
  root.style.setProperty('--file-chip-border', values.fileChipBorder)
  root.style.setProperty('--file-chip-text', values.fileChipText)
  root.style.setProperty('--file-chip-hover-bg', values.fileChipHoverBg)
  root.style.setProperty('--attachment-pill-bg', values.attachmentPillBg)
  root.style.setProperty('--attachment-pill-border', values.attachmentPillBorder)
  root.style.setProperty('--attachment-pill-text', values.attachmentPillText)
  root.style.setProperty('--attachment-pill-hover-bg', values.attachmentPillHoverBg)
  root.style.setProperty('--attachment-pill-icon', values.attachmentPillIcon)
  root.style.setProperty('--soul-card-bg', values.soulCardBg)
  root.style.setProperty('--soul-title-text', values.soulTitleText)
  root.style.setProperty('--soul-subtitle-text', values.soulSubtitleText)
  root.style.setProperty('--soul-header-border', values.soulHeaderBorder)
  root.style.setProperty('--soul-close-text', values.soulCloseText)
  root.style.setProperty('--soul-close-hover-text', values.soulCloseHoverText)
  root.style.setProperty('--soul-body-text', values.soulBodyText)
  root.style.setProperty('--soul-save-bg', values.soulSaveBg)
  root.style.setProperty('--soul-save-text', values.soulSaveText)
  root.style.setProperty('--soul-save-hover-bg', values.soulSaveHoverBg)
  root.style.setProperty('--soul-save-saved-bg', values.soulSaveSavedBg)
  root.style.setProperty('--soul-save-saved-text', values.soulSaveSavedText)
  root.style.setProperty('--sidebar-text', values.sidebarText)
  root.style.setProperty('--sidebar-item-text', values.sidebarItemText)
  root.style.setProperty('--sidebar-item-visible-text', values.sidebarItemVisibleText)
  root.style.setProperty('--divider', values.divider)
  root.style.setProperty('--divider-edge', values.dividerEdge)
  root.style.setProperty('--rb-surface', values.rbSurface)
  root.style.setProperty('--rb-text', values.rbText)
  root.style.setProperty('--rb-tab', values.rbTab)
  root.style.setProperty('--rb-tab-active', values.rbTabActive)
  root.style.setProperty('--update-done-bg', values.updateDoneBg)
  root.style.setProperty('--update-done-text', values.updateDoneText)
  root.style.setProperty('--composer-text', values.composerText)
  root.style.setProperty('--md-code-bg', values.mdCodeBg)
  root.style.setProperty('--md-pre-bg', values.mdPreBg)
  root.style.setProperty('--menu-bg', values.menuBg)
  root.style.setProperty('--menu-border', values.menuBorder)
  root.style.setProperty('--menu-text', values.menuText)
  root.style.setProperty('--menu-hover', values.menuHover)
  root.style.setProperty('--menu-divider', values.menuDivider)
  root.style.setProperty('--menu-empty', values.menuEmpty)
  root.style.setProperty('--menu-toggle-off', values.menuToggleOff)
  root.style.setProperty('--menu-toggle-on', values.menuToggleOn)
  root.style.setProperty('--gallery-surface', values.gallerySurface)
  root.style.setProperty('--gallery-thumb-bg', values.galleryThumbBg)
  root.style.setProperty('--gallery-shimmer-hi', values.galleryShimmerHi)
}

// Returns saved settings, or null when the user has never saved (so the app keeps its
// CSS defaults rather than forcing a theme — e.g. no surprise dark mode on a dark OS).
function readStoredInterface(): InterfaceSettingsState | null {
  try {
    const raw = window.localStorage.getItem(INTERFACE_STORAGE_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw) as Partial<InterfaceSettingsState>
    if (!parsed || !parsed.light || !parsed.dark || !parsed.theme) return null
    return {
      theme: parsed.theme,
      light: { ...DEFAULT_INTERFACE_SETTINGS.light, ...parsed.light },
      dark: { ...DEFAULT_INTERFACE_SETTINGS.dark, ...parsed.dark }
    }
  } catch {
    return null
  }
}

function storeInterface(settings: InterfaceSettingsState): void {
  try {
    window.localStorage.setItem(INTERFACE_STORAGE_KEY, JSON.stringify(settings))
  } catch {
    /* persistence is best-effort */
  }
}

function normalizeHex(hex: string): string {
  const value = hex.trim()
  if (/^#[0-9a-fA-F]{6}$/.test(value)) return value
  if (/^#[0-9a-fA-F]{3}$/.test(value)) {
    return `#${value.slice(1).split('').map((char) => char + char).join('')}`
  }
  return '#000000'
}

function hexLuminance(hex: string): number {
  const value = normalizeHex(hex)
  const r = parseInt(value.slice(1, 3), 16)
  const g = parseInt(value.slice(3, 5), 16)
  const b = parseInt(value.slice(5, 7), 16)
  return (0.299 * r + 0.587 * g + 0.114 * b) / 255
}

interface Rgba {
  r: number
  g: number
  b: number
  a: number
}

function clamp01(n: number): number {
  return n < 0 ? 0 : n > 1 ? 1 : n
}

// Parse #RGB / #RRGGBB / #RRGGBBAA into rgba (a in 0..1).
function parseColor(input: string): Rgba {
  const v = (input || '').trim().replace('#', '')
  const exp = v.length === 3 ? v.split('').map((c) => c + c).join('') : v
  const r = parseInt(exp.slice(0, 2) || '0', 16)
  const g = parseInt(exp.slice(2, 4) || '0', 16)
  const b = parseInt(exp.slice(4, 6) || '0', 16)
  const a = exp.length >= 8 ? parseInt(exp.slice(6, 8), 16) / 255 : 1
  return {
    r: Number.isNaN(r) ? 0 : r,
    g: Number.isNaN(g) ? 0 : g,
    b: Number.isNaN(b) ? 0 : b,
    a: Number.isNaN(a) ? 1 : a
  }
}

function toHex2(n: number): string {
  return Math.max(0, Math.min(255, Math.round(n))).toString(16).padStart(2, '0')
}

// 6-digit hex when fully opaque, else 8-digit (#RRGGBBAA, which CSS understands).
function rgbaToHex(color: Rgba): string {
  const base = `#${toHex2(color.r)}${toHex2(color.g)}${toHex2(color.b)}`
  return (color.a >= 1 ? base : `${base}${toHex2(color.a * 255)}`).toUpperCase()
}

function rgbToHsv(r: number, g: number, b: number): { h: number; s: number; v: number } {
  const rr = r / 255
  const gg = g / 255
  const bb = b / 255
  const max = Math.max(rr, gg, bb)
  const min = Math.min(rr, gg, bb)
  const d = max - min
  let h = 0
  if (d !== 0) {
    if (max === rr) h = ((gg - bb) / d) % 6
    else if (max === gg) h = (bb - rr) / d + 2
    else h = (rr - gg) / d + 4
    h *= 60
    if (h < 0) h += 360
  }
  return { h, s: max === 0 ? 0 : d / max, v: max }
}

function hsvToRgb(h: number, s: number, v: number): { r: number; g: number; b: number } {
  const c = v * s
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1))
  const m = v - c
  let rr = 0
  let gg = 0
  let bb = 0
  if (h < 60) [rr, gg, bb] = [c, x, 0]
  else if (h < 120) [rr, gg, bb] = [x, c, 0]
  else if (h < 180) [rr, gg, bb] = [0, c, x]
  else if (h < 240) [rr, gg, bb] = [0, x, c]
  else if (h < 300) [rr, gg, bb] = [x, 0, c]
  else [rr, gg, bb] = [c, 0, x]
  return { r: (rr + m) * 255, g: (gg + m) * 255, b: (bb + m) * 255 }
}

// Custom (non-native) color picker: saturation/value area + hue + alpha sliders +
// hex / opacity inputs. Avoids the OS color dialog and supports per-color opacity.
function ColorPicker({
  value,
  onChange,
  onClose,
  anchor
}: {
  value: string
  onChange: (value: string) => void
  onClose: () => void
  anchor: DOMRect
}): ReactElement {
  const initial = parseColor(value)
  const initialHsv = rgbToHsv(initial.r, initial.g, initial.b)
  const [hue, setHue] = useState(initialHsv.h)
  const [sat, setSat] = useState(initialHsv.s)
  const [val, setVal] = useState(initialHsv.v)
  const [alpha, setAlpha] = useState(initial.a)
  const svRef = useRef<HTMLDivElement>(null)
  const hueRef = useRef<HTMLDivElement>(null)
  const alphaRef = useRef<HTMLDivElement>(null)

  const emit = (h: number, s: number, v: number, a: number): void => {
    const rgb = hsvToRgb(h, s, v)
    onChange(rgbaToHex({ r: rgb.r, g: rgb.g, b: rgb.b, a }))
  }
  const onSvPointer = (event: PointerEvent<HTMLDivElement>): void => {
    const rect = svRef.current?.getBoundingClientRect()
    if (!rect) return
    const s = clamp01((event.clientX - rect.left) / rect.width)
    const v = 1 - clamp01((event.clientY - rect.top) / rect.height)
    setSat(s)
    setVal(v)
    emit(hue, s, v, alpha)
  }
  const onHuePointer = (event: PointerEvent<HTMLDivElement>): void => {
    const rect = hueRef.current?.getBoundingClientRect()
    if (!rect) return
    const h = clamp01((event.clientX - rect.left) / rect.width) * 360
    setHue(h)
    emit(h, sat, val, alpha)
  }
  const onAlphaPointer = (event: PointerEvent<HTMLDivElement>): void => {
    const rect = alphaRef.current?.getBoundingClientRect()
    if (!rect) return
    const a = clamp01((event.clientX - rect.left) / rect.width)
    setAlpha(a)
    emit(hue, sat, val, a)
  }
  const rgb = hsvToRgb(hue, sat, val)
  const hex6 = `#${toHex2(rgb.r)}${toHex2(rgb.g)}${toHex2(rgb.b)}`.toUpperCase()
  const opaque = `rgb(${Math.round(rgb.r)}, ${Math.round(rgb.g)}, ${Math.round(rgb.b)})`

  // Fixed-positioned so the scroll container can't clip it; flips above when low.
  const PICKER_W = 232
  const left = Math.max(8, Math.min(anchor.right - PICKER_W, window.innerWidth - PICKER_W - 8))
  const below = anchor.bottom + 8
  const top = below + 300 > window.innerHeight ? Math.max(8, anchor.top - 300) : below

  // Render outside the theme cards. The active dark card is moved with transform,
  // which would otherwise make this "fixed" picker relative to that transformed
  // card and trap it under the card's overflow clipping.
  return createPortal(
    <>
      <div className="cp-backdrop" role="presentation" onMouseDown={onClose} />
      <div
        className="cp"
        role="dialog"
        aria-label="Color picker"
        style={{ top, left }}
        onMouseDown={(event) => event.stopPropagation()}
      >
        <div
          ref={svRef}
          className="cp-sv"
          style={{ background: `linear-gradient(to top, #000, transparent), linear-gradient(to right, #fff, hsl(${hue}, 100%, 50%))` }}
          onPointerDown={(event) => {
            event.currentTarget.setPointerCapture(event.pointerId)
            onSvPointer(event)
          }}
          onPointerMove={(event) => {
            if (event.buttons === 1) onSvPointer(event)
          }}
        >
          <span className="cp-sv-thumb" style={{ left: `${sat * 100}%`, top: `${(1 - val) * 100}%`, background: opaque }} />
        </div>
        <div
          ref={hueRef}
          className="cp-hue"
          onPointerDown={(event) => {
            event.currentTarget.setPointerCapture(event.pointerId)
            onHuePointer(event)
          }}
          onPointerMove={(event) => {
            if (event.buttons === 1) onHuePointer(event)
          }}
        >
          <span className="cp-track-thumb" style={{ left: `${(hue / 360) * 100}%` }} />
        </div>
        <div
          ref={alphaRef}
          className="cp-alpha"
          onPointerDown={(event) => {
            event.currentTarget.setPointerCapture(event.pointerId)
            onAlphaPointer(event)
          }}
          onPointerMove={(event) => {
            if (event.buttons === 1) onAlphaPointer(event)
          }}
        >
          <span className="cp-alpha-fill" style={{ background: `linear-gradient(to right, transparent, ${opaque})` }} />
          <span className="cp-track-thumb" style={{ left: `${alpha * 100}%` }} />
        </div>
        <div className="cp-fields">
          <input
            className="cp-hex"
            value={hex6}
            spellCheck={false}
            onChange={(event) => {
              const parsed = parseColor(event.target.value)
              const hsv = rgbToHsv(parsed.r, parsed.g, parsed.b)
              setHue(hsv.h)
              setSat(hsv.s)
              setVal(hsv.v)
              emit(hsv.h, hsv.s, hsv.v, alpha)
            }}
          />
          <div className="cp-pct">
            <input
              type="number"
              min={0}
              max={100}
              value={Math.round(alpha * 100)}
              onChange={(event) => {
                const a = clamp01(Number(event.target.value) / 100)
                setAlpha(a)
                emit(hue, sat, val, a)
              }}
            />
            <span>%</span>
          </div>
        </div>
      </div>
    </>,
    document.body
  )
}

function ColorRow({ label, value, onChange }: { label: string; value: string; onChange: (value: string) => void }): ReactElement {
  const [anchor, setAnchor] = useState<DOMRect | null>(null)
  const pillRef = useRef<HTMLButtonElement>(null)
  const { r, g, b } = parseColor(value)
  const textColor = (0.299 * r + 0.587 * g + 0.114 * b) / 255 > 0.6 ? '#1a1c1f' : '#ffffff'
  const hex6 = `#${toHex2(r)}${toHex2(g)}${toHex2(b)}`.toUpperCase()
  return (
    <div className="iface-row">
      <span className="iface-row-label">{label}</span>
      <div className="iface-color-wrap">
        <button
          ref={pillRef}
          type="button"
          className="iface-color-pill"
          style={{ color: textColor }}
          onClick={() => setAnchor((current) => (current ? null : pillRef.current?.getBoundingClientRect() ?? null))}
        >
          <span className="iface-color-fill" style={{ background: value }} />
          <span className="iface-swatch" />
          <span className="iface-color-hex">{hex6}</span>
        </button>
        {anchor ? <ColorPicker anchor={anchor} value={value} onChange={onChange} onClose={() => setAnchor(null)} /> : null}
      </div>
    </div>
  )
}

function FontRow({ label, value, onChange }: { label: string; value: string; onChange: (value: string) => void }): ReactElement {
  return (
    <label className="iface-row">
      <span className="iface-row-label">{label}</span>
      <input
        type="text"
        className="iface-font-input"
        value={value}
        spellCheck={false}
        onChange={(event) => onChange(event.target.value)}
      />
    </label>
  )
}

function ThemeSection({
  title,
  values,
  onChange,
  className
}: {
  title: string
  values: ThemeValues
  onChange: (patch: Partial<ThemeValues>) => void
  className?: string
}): ReactElement {
  return (
    <section className={className ? `iface-group ${className}` : 'iface-group'}>
      <h3 className="iface-group-title">{title}</h3>
      <ColorRow label="Accent" value={values.accent} onChange={(accent) => onChange({ accent })} />
      <ColorRow label="Pane" value={values.pane} onChange={(pane) => onChange({ pane })} />
      <ColorRow label="Chips" value={values.chips} onChange={(chips) => onChange({ chips })} />
      <ColorRow label="Sidebar" value={values.sidebar} onChange={(sidebar) => onChange({ sidebar })} />
      <ColorRow label="Main content" value={values.mainContent} onChange={(mainContent) => onChange({ mainContent })} />
      <ColorRow label="Sub content" value={values.subContent} onChange={(subContent) => onChange({ subContent })} />
      <ColorRow label="Main text" value={values.mainText} onChange={(mainText) => onChange({ mainText })} />
      <ColorRow label="Chat bg" value={values.chatBg} onChange={(chatBg) => onChange({ chatBg })} />
      <ColorRow label="Composer bg" value={values.composerBg} onChange={(composerBg) => onChange({ composerBg })} />
      <ColorRow label="Composer border" value={values.composerBorder} onChange={(composerBorder) => onChange({ composerBorder })} />
      <ColorRow label="Chip bg" value={values.chipBg} onChange={(chipBg) => onChange({ chipBg })} />
      <ColorRow label="Chip border" value={values.chipBorder} onChange={(chipBorder) => onChange({ chipBorder })} />
      <ColorRow label="Sidebar active" value={values.sidebarActive} onChange={(sidebarActive) => onChange({ sidebarActive })} />
      <ColorRow label="Pill bg" value={values.pillBg} onChange={(pillBg) => onChange({ pillBg })} />
      <ColorRow label="Pill border" value={values.pillBorder} onChange={(pillBorder) => onChange({ pillBorder })} />
      <ColorRow label="Run pill text" value={values.runPillText} onChange={(runPillText) => onChange({ runPillText })} />
      <ColorRow label="Run pill hover bg" value={values.runPillHoverBg} onChange={(runPillHoverBg) => onChange({ runPillHoverBg })} />
      <ColorRow label="Run pill hover border" value={values.runPillHoverBorder} onChange={(runPillHoverBorder) => onChange({ runPillHoverBorder })} />
      <ColorRow label="Run pill hover text" value={values.runPillHoverText} onChange={(runPillHoverText) => onChange({ runPillHoverText })} />
      <ColorRow label="Canvas bg" value={values.canvasBg} onChange={(canvasBg) => onChange({ canvasBg })} />
      <ColorRow label="Canvas border" value={values.canvasBorder} onChange={(canvasBorder) => onChange({ canvasBorder })} />
      <ColorRow label="Right bar" value={values.rightBarBg} onChange={(rightBarBg) => onChange({ rightBarBg })} />
      <ColorRow label="Terminal" value={values.terminalBg} onChange={(terminalBg) => onChange({ terminalBg })} />
      <ColorRow label="Chip unselected bg" value={values.chipUnselectedBg} onChange={(chipUnselectedBg) => onChange({ chipUnselectedBg })} />
      <ColorRow label="Chip unselected text" value={values.chipUnselectedText} onChange={(chipUnselectedText) => onChange({ chipUnselectedText })} />
      <ColorRow label="Message bg" value={values.messageBg} onChange={(messageBg) => onChange({ messageBg })} />
      <ColorRow label="Chip selected text" value={values.chipSelectedText} onChange={(chipSelectedText) => onChange({ chipSelectedText })} />
      <ColorRow label="Sidebar hover" value={values.sidebarHover} onChange={(sidebarHover) => onChange({ sidebarHover })} />
      <ColorRow label="Workspace bar" value={values.workspaceBarBg} onChange={(workspaceBarBg) => onChange({ workspaceBarBg })} />
      <ColorRow label="Workspace picker bg" value={values.workspacePickerBg} onChange={(workspacePickerBg) => onChange({ workspacePickerBg })} />
      <ColorRow label="Workspace picker border" value={values.workspacePickerBorder} onChange={(workspacePickerBorder) => onChange({ workspacePickerBorder })} />
      <ColorRow label="Workspace picker text" value={values.workspacePickerText} onChange={(workspacePickerText) => onChange({ workspacePickerText })} />
      <ColorRow label="Workspace picker muted" value={values.workspacePickerMuted} onChange={(workspacePickerMuted) => onChange({ workspacePickerMuted })} />
      <ColorRow label="Workspace picker placeholder" value={values.workspacePickerPlaceholder} onChange={(workspacePickerPlaceholder) => onChange({ workspacePickerPlaceholder })} />
      <ColorRow label="Workspace picker hover" value={values.workspacePickerHoverBg} onChange={(workspacePickerHoverBg) => onChange({ workspacePickerHoverBg })} />
      <ColorRow label="Workspace picker divider" value={values.workspacePickerDivider} onChange={(workspacePickerDivider) => onChange({ workspacePickerDivider })} />
      <ColorRow label="Workspace picker icon" value={values.workspacePickerIcon} onChange={(workspacePickerIcon) => onChange({ workspacePickerIcon })} />
      <ColorRow label="Workspace picker check" value={values.workspacePickerCheck} onChange={(workspacePickerCheck) => onChange({ workspacePickerCheck })} />
      <ColorRow label="Send button bg" value={values.sendButtonBg} onChange={(sendButtonBg) => onChange({ sendButtonBg })} />
      <ColorRow label="Send button text" value={values.sendButtonText} onChange={(sendButtonText) => onChange({ sendButtonText })} />
      <ColorRow label="File chip bg" value={values.fileChipBg} onChange={(fileChipBg) => onChange({ fileChipBg })} />
      <ColorRow label="File chip border" value={values.fileChipBorder} onChange={(fileChipBorder) => onChange({ fileChipBorder })} />
      <ColorRow label="File chip text" value={values.fileChipText} onChange={(fileChipText) => onChange({ fileChipText })} />
      <ColorRow label="File chip hover" value={values.fileChipHoverBg} onChange={(fileChipHoverBg) => onChange({ fileChipHoverBg })} />
      <ColorRow label="Attachment pill bg" value={values.attachmentPillBg} onChange={(attachmentPillBg) => onChange({ attachmentPillBg })} />
      <ColorRow label="Attachment pill border" value={values.attachmentPillBorder} onChange={(attachmentPillBorder) => onChange({ attachmentPillBorder })} />
      <ColorRow label="Attachment pill text" value={values.attachmentPillText} onChange={(attachmentPillText) => onChange({ attachmentPillText })} />
      <ColorRow label="Attachment pill hover" value={values.attachmentPillHoverBg} onChange={(attachmentPillHoverBg) => onChange({ attachmentPillHoverBg })} />
      <ColorRow label="Attachment pill icon" value={values.attachmentPillIcon} onChange={(attachmentPillIcon) => onChange({ attachmentPillIcon })} />
      <ColorRow label="Soul card bg" value={values.soulCardBg} onChange={(soulCardBg) => onChange({ soulCardBg })} />
      <ColorRow label="Soul title text" value={values.soulTitleText} onChange={(soulTitleText) => onChange({ soulTitleText })} />
      <ColorRow label="Soul subtitle text" value={values.soulSubtitleText} onChange={(soulSubtitleText) => onChange({ soulSubtitleText })} />
      <ColorRow label="Soul header border" value={values.soulHeaderBorder} onChange={(soulHeaderBorder) => onChange({ soulHeaderBorder })} />
      <ColorRow label="Soul close text" value={values.soulCloseText} onChange={(soulCloseText) => onChange({ soulCloseText })} />
      <ColorRow label="Soul close hover" value={values.soulCloseHoverText} onChange={(soulCloseHoverText) => onChange({ soulCloseHoverText })} />
      <ColorRow label="Soul body text" value={values.soulBodyText} onChange={(soulBodyText) => onChange({ soulBodyText })} />
      <ColorRow label="Soul save bg" value={values.soulSaveBg} onChange={(soulSaveBg) => onChange({ soulSaveBg })} />
      <ColorRow label="Soul save text" value={values.soulSaveText} onChange={(soulSaveText) => onChange({ soulSaveText })} />
      <ColorRow label="Soul save hover" value={values.soulSaveHoverBg} onChange={(soulSaveHoverBg) => onChange({ soulSaveHoverBg })} />
      <ColorRow label="Soul saved bg" value={values.soulSaveSavedBg} onChange={(soulSaveSavedBg) => onChange({ soulSaveSavedBg })} />
      <ColorRow label="Soul saved text" value={values.soulSaveSavedText} onChange={(soulSaveSavedText) => onChange({ soulSaveSavedText })} />
      <ColorRow label="Sidebar text" value={values.sidebarText} onChange={(sidebarText) => onChange({ sidebarText })} />
      <ColorRow label="Sidebar item text" value={values.sidebarItemText} onChange={(sidebarItemText) => onChange({ sidebarItemText })} />
      <ColorRow label="Sidebar item visible" value={values.sidebarItemVisibleText} onChange={(sidebarItemVisibleText) => onChange({ sidebarItemVisibleText })} />
      <ColorRow label="Divider" value={values.divider} onChange={(divider) => onChange({ divider })} />
      <ColorRow label="Divider edge" value={values.dividerEdge} onChange={(dividerEdge) => onChange({ dividerEdge })} />
      <ColorRow label="Right bar surface" value={values.rbSurface} onChange={(rbSurface) => onChange({ rbSurface })} />
      <ColorRow label="Right bar text" value={values.rbText} onChange={(rbText) => onChange({ rbText })} />
      <ColorRow label="Right bar tab" value={values.rbTab} onChange={(rbTab) => onChange({ rbTab })} />
      <ColorRow label="Right bar tab active" value={values.rbTabActive} onChange={(rbTabActive) => onChange({ rbTabActive })} />
      <ColorRow label="Updated pill bg" value={values.updateDoneBg} onChange={(updateDoneBg) => onChange({ updateDoneBg })} />
      <ColorRow label="Updated pill text" value={values.updateDoneText} onChange={(updateDoneText) => onChange({ updateDoneText })} />
      <ColorRow label="Composer text" value={values.composerText} onChange={(composerText) => onChange({ composerText })} />
      <ColorRow label="Code chip bg" value={values.mdCodeBg} onChange={(mdCodeBg) => onChange({ mdCodeBg })} />
      <ColorRow label="Code block bg" value={values.mdPreBg} onChange={(mdPreBg) => onChange({ mdPreBg })} />
      <ColorRow label="Menu bg" value={values.menuBg} onChange={(menuBg) => onChange({ menuBg })} />
      <ColorRow label="Menu border" value={values.menuBorder} onChange={(menuBorder) => onChange({ menuBorder })} />
      <ColorRow label="Menu text" value={values.menuText} onChange={(menuText) => onChange({ menuText })} />
      <ColorRow label="Menu hover" value={values.menuHover} onChange={(menuHover) => onChange({ menuHover })} />
      <ColorRow label="Menu divider" value={values.menuDivider} onChange={(menuDivider) => onChange({ menuDivider })} />
      <ColorRow label="Menu empty text" value={values.menuEmpty} onChange={(menuEmpty) => onChange({ menuEmpty })} />
      <ColorRow label="Menu toggle off" value={values.menuToggleOff} onChange={(menuToggleOff) => onChange({ menuToggleOff })} />
      <ColorRow label="Menu toggle on" value={values.menuToggleOn} onChange={(menuToggleOn) => onChange({ menuToggleOn })} />
      <ColorRow label="Gallery surface" value={values.gallerySurface} onChange={(gallerySurface) => onChange({ gallerySurface })} />
      <ColorRow label="Gallery thumb bg" value={values.galleryThumbBg} onChange={(galleryThumbBg) => onChange({ galleryThumbBg })} />
      <ColorRow label="Gallery shimmer" value={values.galleryShimmerHi} onChange={(galleryShimmerHi) => onChange({ galleryShimmerHi })} />
      <FontRow label="UI font" value={values.uiFont} onChange={(uiFont) => onChange({ uiFont })} />
      <FontRow label="Code font" value={values.codeFont} onChange={(codeFont) => onChange({ codeFont })} />
    </section>
  )
}

const THEME_MODES: { mode: ThemeMode; label: string; icon: ReactElement }[] = [
  { mode: 'light', label: 'Light', icon: <Icon><circle cx="12" cy="12" r="4" /><path d="M12 3v2M12 19v2M3 12h2M19 12h2M5.6 5.6l1.4 1.4M17 17l1.4 1.4M18.4 5.6 17 7M7 17l-1.4 1.4" /></Icon> },
  { mode: 'dark', label: 'Dark', icon: <Icon><path d="M20 13a8 8 0 1 1-9-9 6 6 0 0 0 9 9Z" /></Icon> },
  { mode: 'system', label: 'System', icon: <Icon><rect x="3" y="5" width="18" height="12" rx="2" /><path d="M9 21h6M12 17v4" /></Icon> }
]

// The Interface tab: theme selector + per-theme color rows. Save writes the tokens onto
// :root (via applyInterfaceSettings) and persists them, so the choices drive the live
// app. (Light defaults equal the app's current colors, so nothing changes until edited.)
function InterfaceSettings(): ReactElement {
  const [settings, setSettings] = useState<InterfaceSettingsState>(() => readStoredInterface() ?? DEFAULT_INTERFACE_SETTINGS)
  const [baseline, setBaseline] = useState<InterfaceSettingsState>(() => readStoredInterface() ?? DEFAULT_INTERFACE_SETTINGS)
  const [saved, setSaved] = useState(false)
  const savedTimer = useRef<number | null>(null)
  useEffect(
    () => () => {
      if (savedTimer.current) window.clearTimeout(savedTimer.current)
    },
    []
  )
  const dirty = JSON.stringify(settings) !== JSON.stringify(baseline)
  // Auto-apply every change live (no Save needed); revert unsaved edits on close.
  const baselineRef = useRef(baseline)
  useEffect(() => {
    baselineRef.current = baseline
  }, [baseline])
  useEffect(
    () => () => {
      applyInterfaceSettings(baselineRef.current)
    },
    []
  )
  const setTheme = (theme: ThemeMode): void => {
    const next = { ...settings, theme }
    setSettings(next)
    applyInterfaceSettings(next)
    setSaved(false)
  }
  const patch = (key: 'light' | 'dark', values: Partial<ThemeValues>): void => {
    const next = { ...settings, [key]: { ...settings[key], ...values } }
    setSettings(next)
    applyInterfaceSettings(next)
    setSaved(false)
  }
  const handleSave = (): void => {
    if (!dirty) return
    setBaseline(settings)
    applyInterfaceSettings(settings)
    storeInterface(settings)
    setSaved(true)
    if (savedTimer.current) window.clearTimeout(savedTimer.current)
    savedTimer.current = window.setTimeout(() => setSaved(false), 1600)
  }
  // The active *resolved* mode (system → light/dark) decides which theme card sits on
  // top; the selector indicator tracks the raw choice (3 positions).
  const activeIndex = Math.max(0, THEME_MODES.findIndex((entry) => entry.mode === settings.theme))
  const resolved = resolveThemeMode(settings.theme)
  const panelsRef = useRef<HTMLDivElement>(null)
  const [swapReady, setSwapReady] = useState(false)
  // Shift the swap by exactly one card height + the 14px gap. (Both cards are identical
  // in structure, so measuring the first is enough.) Transitions turn on after mount so
  // there's no entrance animation.
  useEffect(() => {
    const wrap = panelsRef.current
    if (!wrap) return
    const card = wrap.firstElementChild as HTMLElement | null
    const update = (): void => {
      if (card) wrap.style.setProperty('--swap-shift', `${card.offsetHeight + 14}px`)
    }
    update()
    const observer = card ? new ResizeObserver(update) : null
    if (card) observer?.observe(card)
    const raf = window.requestAnimationFrame(() => setSwapReady(true))
    return () => {
      observer?.disconnect()
      window.cancelAnimationFrame(raf)
    }
  }, [])
  return (
    <div className="settings-scroll">
      <section className="iface-group iface-theme-card">
        <div className="iface-row iface-theme-main">
          <div className="iface-label">
            <span className="iface-label-title">Theme</span>
            <span className="iface-label-sub">Use light, dark, or match your system</span>
          </div>
          <div className="iface-seg" role="group" aria-label="Theme">
            <span
              className="iface-seg-indicator"
              style={{ transform: `translateX(${activeIndex * 100}%)` }}
              aria-hidden="true"
            />
            {THEME_MODES.map(({ mode, label, icon }) => (
              <button
                key={mode}
                type="button"
                className={settings.theme === mode ? 'iface-seg-btn active' : 'iface-seg-btn'}
                aria-pressed={settings.theme === mode}
                onClick={() => setTheme(mode)}
              >
                {icon}
                <span>{label}</span>
              </button>
            ))}
          </div>
        </div>
      </section>
      <div
        ref={panelsRef}
        className={`iface-theme-panels${resolved === 'dark' ? ' dark' : ''}${swapReady ? ' ready' : ''}`}
      >
        <ThemeSection
          className="iface-light-card"
          title="Light theme"
          values={settings.light}
          onChange={(values) => patch('light', values)}
        />
        <ThemeSection
          className="iface-dark-card"
          title="Dark theme"
          values={settings.dark}
          onChange={(values) => patch('dark', values)}
        />
      </div>
      <div className="iface-save-wrap">
        <button
          type="button"
          className={saved ? 'iface-save saved' : 'iface-save'}
          disabled={!dirty}
          aria-label={saved ? 'Saved' : 'Save'}
          onClick={handleSave}
        >
          {saved ? <CheckIcon /> : 'Save'}
        </button>
      </div>
    </div>
  )
}

// ── Admin mode: a power-user editor for every color declaration, + inspect overlay ──
const ADMIN_DECLS_KEY = 'adame.admin-decls'
const ADMIN_STYLE_ID = 'adame-admin-overrides'
const ADMIN_COLOR_PROPS = [
  'color',
  'background',
  'background-color',
  'border-color',
  'outline-color',
  'fill',
  'stroke',
  'box-shadow',
  'caret-color'
]

interface AdminDecl {
  id: string
  selector: string
  prop: string
  value: string
}

function isHexColor(value: string): boolean {
  return /^#[0-9a-fA-F]{3,8}$/.test(value.trim())
}

// Scan same-origin stylesheets for every rule that sets a color-ish property.
function collectColorDecls(): AdminDecl[] {
  const out: AdminDecl[] = []
  let n = 0
  for (const sheet of Array.from(document.styleSheets)) {
    let rules: CSSRuleList | undefined
    try {
      rules = sheet.cssRules
    } catch {
      continue // cross-origin sheet — can't read
    }
    if (!rules) continue
    for (const rule of Array.from(rules)) {
      if (!(rule instanceof CSSStyleRule)) continue
      for (const prop of ADMIN_COLOR_PROPS) {
        const value = rule.style.getPropertyValue(prop)
        if (value) out.push({ id: `d${n++}`, selector: rule.selectorText, prop, value: value.trim() })
      }
    }
  }
  return out
}

function declsToCss(decls: AdminDecl[]): string {
  return decls.map((d) => `${d.selector} { ${d.prop}: ${d.value}; }`).join('\n')
}

function applyAdminCss(css: string): void {
  let style = document.getElementById(ADMIN_STYLE_ID) as HTMLStyleElement | null
  if (!style) {
    style = document.createElement('style')
    style.id = ADMIN_STYLE_ID
    document.head.appendChild(style)
  }
  style.textContent = css
}

function clearAdminCss(): void {
  document.getElementById(ADMIN_STYLE_ID)?.remove()
}

function readStoredAdminDecls(): AdminDecl[] | null {
  try {
    const raw = window.localStorage.getItem(ADMIN_DECLS_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw)
    return Array.isArray(parsed) ? (parsed as AdminDecl[]) : null
  } catch {
    return null
  }
}

// One scanned color declaration; hex values get a chip that opens the picker, anything
// else (var(), rgba(), gradients, shadows) stays an editable text field.
function AdminDeclRow({ decl, flash, onChange }: { decl: AdminDecl; flash: boolean; onChange: (value: string) => void }): ReactElement {
  const [anchor, setAnchor] = useState<DOMRect | null>(null)
  const chipRef = useRef<HTMLButtonElement>(null)
  return (
    <div data-decl-id={decl.id} className={flash ? 'admin-row flash' : 'admin-row'}>
      <span className="admin-sel">{decl.selector}</span>
      <span className="admin-prop">{decl.prop}:</span>
      {isHexColor(decl.value) ? (
        <span className="admin-chip-wrap">
          <button
            ref={chipRef}
            type="button"
            className="admin-chip"
            onClick={() => setAnchor((current) => (current ? null : chipRef.current?.getBoundingClientRect() ?? null))}
          >
            <span className="admin-chip-sw" style={{ background: decl.value }} />
            <span className="admin-chip-hex">{decl.value.toUpperCase()}</span>
          </button>
          {anchor ? <ColorPicker anchor={anchor} value={decl.value} onChange={onChange} onClose={() => setAnchor(null)} /> : null}
        </span>
      ) : (
        <input className="admin-val" value={decl.value} spellCheck={false} onChange={(event) => onChange(event.target.value)} />
      )}
    </div>
  )
}

// Draggable panel (header handle) listing every color declaration as a chip/field row.
// Edits auto-apply via an injected <style>; Save persists, Export downloads, and closing
// without saving reverts to the last saved overrides. Inspect-click scrolls to the row.
function AdminPanel({ onClose }: { onClose: () => void }): ReactElement {
  const [decls, setDecls] = useState<AdminDecl[]>(() => readStoredAdminDecls() ?? collectColorDecls())
  const [pos, setPos] = useState(() => ({ x: Math.max(16, window.innerWidth / 2 - 280), y: 72 }))
  const [saved, setSaved] = useState(false)
  const [flashId, setFlashId] = useState<string | null>(null)
  const dragRef = useRef<{ dx: number; dy: number } | null>(null)
  const savedTimer = useRef<number | null>(null)
  const flashTimer = useRef<number | null>(null)
  const bodyRef = useRef<HTMLDivElement>(null)
  const declsRef = useRef(decls)
  useEffect(() => {
    declsRef.current = decls
  }, [decls])

  useEffect(() => {
    applyAdminCss(declsToCss(decls))
  }, [decls])
  // Inspect click: scroll the list to (and flash) the clicked element's most specific
  // matching declaration row.
  useEffect(() => {
    const onClick = (event: globalThis.MouseEvent): void => {
      const el = event.target as HTMLElement | null
      const body = bodyRef.current
      if (!el || !body || el.closest('.admin-panel')) return
      let best: AdminDecl | null = null
      let bestLen = -1
      for (const decl of declsRef.current) {
        try {
          if (el.matches(decl.selector) && decl.selector.length > bestLen) {
            best = decl
            bestLen = decl.selector.length
          }
        } catch {
          /* invalid selector for .matches (e.g. pseudo-elements) */
        }
      }
      if (!best) return
      setFlashId(best.id)
      body.querySelector(`[data-decl-id="${best.id}"]`)?.scrollIntoView({ block: 'center' })
      if (flashTimer.current) window.clearTimeout(flashTimer.current)
      flashTimer.current = window.setTimeout(() => setFlashId(null), 1400)
    }
    window.addEventListener('click', onClick)
    return () => window.removeEventListener('click', onClick)
  }, [])
  useEffect(
    () => () => {
      const stored = readStoredAdminDecls()
      if (stored) applyAdminCss(declsToCss(stored))
      else clearAdminCss()
      if (savedTimer.current) window.clearTimeout(savedTimer.current)
      if (flashTimer.current) window.clearTimeout(flashTimer.current)
    },
    []
  )

  const updateDecl = (id: string, value: string): void => {
    setDecls((current) => current.map((decl) => (decl.id === id ? { ...decl, value } : decl)))
    setSaved(false)
  }
  const handleSave = (): void => {
    try {
      window.localStorage.setItem(ADMIN_DECLS_KEY, JSON.stringify(decls))
    } catch {
      /* best-effort */
    }
    setSaved(true)
    if (savedTimer.current) window.clearTimeout(savedTimer.current)
    savedTimer.current = window.setTimeout(() => setSaved(false), 1600)
  }
  const handleExport = (): void => {
    const blob = new Blob([declsToCss(decls)], { type: 'text/css' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = 'adame-colors.css'
    link.click()
    URL.revokeObjectURL(url)
  }
  const onHeaderDown = (event: PointerEvent<HTMLElement>): void => {
    dragRef.current = { dx: event.clientX - pos.x, dy: event.clientY - pos.y }
    event.currentTarget.setPointerCapture(event.pointerId)
  }
  const onHeaderMove = (event: PointerEvent<HTMLElement>): void => {
    if (!dragRef.current) return
    setPos({ x: event.clientX - dragRef.current.dx, y: event.clientY - dragRef.current.dy })
  }
  const onHeaderUp = (): void => {
    dragRef.current = null
  }

  return (
    <section className="admin-panel" style={{ left: pos.x, top: pos.y }} role="dialog" aria-label="Admin">
      <header className="admin-head" onPointerDown={onHeaderDown} onPointerMove={onHeaderMove} onPointerUp={onHeaderUp}>
        <h2 className="admin-title">Admin</h2>
        <button
          className="close-button admin-close"
          type="button"
          aria-label="Close admin"
          onPointerDown={(event) => event.stopPropagation()}
          onClick={onClose}
        >
          <CloseIcon />
        </button>
      </header>
      <div className="admin-body" ref={bodyRef}>
        {decls.map((decl) => (
          <AdminDeclRow key={decl.id} decl={decl} flash={decl.id === flashId} onChange={(value) => updateDecl(decl.id, value)} />
        ))}
      </div>
      <footer className="admin-foot">
        <button
          type="button"
          className={saved ? 'iface-save saved' : 'iface-save'}
          aria-label={saved ? 'Saved' : 'Save'}
          onClick={handleSave}
        >
          {saved ? <CheckIcon /> : 'Save'}
        </button>
        <button type="button" className="iface-save" onClick={handleExport}>
          Export
        </button>
      </footer>
    </section>
  )
}

// Devtools-style highlight that follows the pointer while admin mode is on.
function AdminInspectOverlay(): ReactElement | null {
  const [rect, setRect] = useState<{ x: number; y: number; w: number; h: number } | null>(null)
  useEffect(() => {
    const onMove = (event: globalThis.MouseEvent): void => {
      const el = event.target as HTMLElement | null
      if (!el || el.closest('.admin-panel')) {
        setRect(null)
        return
      }
      const r = el.getBoundingClientRect()
      setRect({ x: r.left, y: r.top, w: r.width, h: r.height })
    }
    window.addEventListener('mousemove', onMove)
    return () => window.removeEventListener('mousemove', onMove)
  }, [])
  if (!rect) return null
  return <div className="admin-inspect" style={{ left: rect.x, top: rect.y, width: rect.w, height: rect.h }} aria-hidden="true" />
}

function Icon({ children }: { children: ReactElement | ReactElement[] }): ReactElement {
  return (
    <svg className="ui-icon" viewBox="0 0 24 24" aria-hidden="true">
      {children}
    </svg>
  )
}

function AccountIcon(): ReactElement {
  return (
    <Icon>
      <circle cx="12" cy="9" r="3.2" />
      <path d="M5.5 19.5a6.5 6.5 0 0 1 13 0" />
    </Icon>
  )
}

function EditIcon(): ReactElement {
  return (
    <Icon>
      <path d="M5 19h4l10-10a2.8 2.8 0 0 0-4-4L5 15v4Z" />
      <path d="M14 6l4 4" />
    </Icon>
  )
}

function CopyIcon(): ReactElement {
  return (
    <Icon>
      <rect x="8" y="8" width="11" height="11" rx="2.2" />
      <path d="M5 15.5V6.8A1.8 1.8 0 0 1 6.8 5h8.7" />
    </Icon>
  )
}

// App-update pill in the sidebar chrome, driven by the real auto-updater status.
// Actionable states use the green "available" treatment; passive/in-flight states
// use the muted "updated" treatment. Hidden entirely until a status exists (and in
// dev, where the state stays 'idle').
function AppUpdateButton({
  status,
  onAction
}: {
  status: UpdateStatus | null
  onAction: () => void
}): ReactElement | null {
  if (!status || status.state === 'idle') {
    return null
  }
  // [label, green-variant?, disabled?, aria]
  const view = ((): { label: string; green: boolean; disabled: boolean; aria: string } => {
    switch (status.state) {
      case 'available':
        return { label: 'Update', green: true, disabled: false, aria: 'Update available — download now' }
      case 'downloading':
        return {
          label: status.percent != null ? `${status.percent}%` : 'Updating…',
          green: false,
          disabled: true,
          aria: 'Downloading update'
        }
      case 'downloaded':
        return { label: 'Restart', green: true, disabled: false, aria: 'Update ready — restart to install' }
      case 'checking':
        return { label: 'Checking…', green: false, disabled: true, aria: 'Checking for updates' }
      case 'error':
        return { label: 'Retry', green: true, disabled: false, aria: 'Update failed — retry' }
      case 'not-available':
      default:
        return { label: 'Updated', green: false, disabled: false, aria: 'App is up to date — check again' }
    }
  })()
  return (
    <button
      className={view.green ? 'app-update-button available' : 'app-update-button updated'}
      type="button"
      onClick={onAction}
      disabled={view.disabled}
      title={status.state === 'error' && status.error ? status.error : undefined}
      aria-label={view.aria}
    >
      {view.label}
    </button>
  )
}

function SidebarIcon(): ReactElement {
  return (
    <Icon>
      <rect x="5" y="4" width="14" height="16" rx="3" />
      <path d="M10 5v14" />
    </Icon>
  )
}

function RightBarIcon(): ReactElement {
  return (
    <Icon>
      <rect x="5" y="4" width="14" height="16" rx="3" />
      <path d="M14 5v14" />
    </Icon>
  )
}

function SearchIcon(): ReactElement {
  return (
    <Icon>
      <circle cx="11" cy="11" r="6.5" />
      <path d="m16 16 4 4" />
    </Icon>
  )
}

function FolderIcon(): ReactElement {
  return (
    <Icon>
      <path d="M3.5 7.5h6l2 2h9v8.5a2 2 0 0 1-2 2h-15v-12a2 2 0 0 1 2-2Z" />
      <path d="M3.5 10h17" />
    </Icon>
  )
}

function FolderPlusIcon(): ReactElement {
  return (
    <Icon>
      <path d="M3.5 7.5h6l2 2h9v8.5a2 2 0 0 1-2 2h-15v-12a2 2 0 0 1 2-2Z" />
      <path d="M3.5 10h17" />
      <path d="M12 14v5" />
      <path d="M9.5 16.5h5" />
    </Icon>
  )
}

function FolderOffIcon(): ReactElement {
  return (
    <Icon>
      <path d="M3.5 7.5h6l2 2h9v8.5a2 2 0 0 1-2 2h-15v-12a2 2 0 0 1 2-2Z" />
      <path d="M3.5 10h17" />
      <path d="M8 16h8" />
    </Icon>
  )
}

function CheckIcon(): ReactElement {
  return (
    <Icon>
      <path d="m5 12 4 4 10-10" />
    </Icon>
  )
}

function SettingsIcon(): ReactElement {
  return (
    <Icon>
      <circle cx="12" cy="12" r="3.5" />
      <path d="M19 12a7.8 7.8 0 0 0-.1-1.2l2-1.6-2-3.5-2.4 1a8 8 0 0 0-2-1.1L14 3h-4l-.4 2.6a8 8 0 0 0-2 1.1l-2.4-1-2 3.5 2 1.6A7.8 7.8 0 0 0 5 12c0 .4 0 .8.1 1.2l-2 1.6 2 3.5 2.4-1a8 8 0 0 0 2 1.1L10 21h4l.4-2.6a8 8 0 0 0 2-1.1l2.4 1 2-3.5-2-1.6c.1-.4.2-.8.2-1.2Z" />
    </Icon>
  )
}

function TerminalIcon(): ReactElement {
  return (
    <Icon>
      <path d="M4 6h16v12H4z" />
      <path d="m7 10 3 2-3 2" />
      <path d="M12 15h5" />
    </Icon>
  )
}

function ViewModeIcon({ mode }: { mode: SessionViewMode }): ReactElement {
  if (mode === 2) {
    return (
      <Icon>
        <rect x="4" y="5" width="7" height="14" rx="1.5" />
        <rect x="13" y="5" width="7" height="14" rx="1.5" />
      </Icon>
    )
  }

  if (mode === 4) {
    return (
      <Icon>
        <rect x="4" y="4" width="7" height="7" rx="1.2" />
        <rect x="13" y="4" width="7" height="7" rx="1.2" />
        <rect x="4" y="13" width="7" height="7" rx="1.2" />
        <rect x="13" y="13" width="7" height="7" rx="1.2" />
      </Icon>
    )
  }

  return (
    <Icon>
      <rect x="5" y="5" width="14" height="14" rx="2" />
    </Icon>
  )
}

function PlusIcon(): ReactElement {
  return (
    <Icon>
      <path d="M12 5v14" />
      <path d="M5 12h14" />
    </Icon>
  )
}

// Solid mark matching the reference: a square tab on top of a wider body, with a
// square notch cut out of the body's top-center (evenodd punches the hole through).
function ConfigureIcon(): ReactElement {
  return (
    <Icon>
      <path
        d="M9 4 H15 V9 H21 V20 H3 V9 H9 Z M9 9 H15 V14 H9 Z"
        fill="currentColor"
        stroke="none"
        fillRule="evenodd"
        clipRule="evenodd"
      />
    </Icon>
  )
}

function ReviewIcon(): ReactElement {
  return (
    <Icon>
      <path d="M8 7.5a5.5 5.5 0 1 1-2 2" />
      <path d="M7 3.5v4h4" />
      <path d="m9.5 12 1.8 1.8 3.5-4" />
    </Icon>
  )
}

// Execution-auth indicator: outline check-circle for "passive", filled for "autonomous".
function AuthModeIcon({ filled }: { filled: boolean }): ReactElement {
  return (
    <Icon>
      {filled ? (
        <>
          <circle cx="12" cy="12" r="8.5" fill="currentColor" stroke="none" />
          <path d="m8.3 12.3 2.5 2.5 4.9-5.4" stroke="#fff" />
        </>
      ) : (
        <>
          <circle cx="12" cy="12" r="8.5" />
          <path d="m8.3 12.3 2.5 2.5 4.9-5.4" />
        </>
      )}
    </Icon>
  )
}

function MicIcon(): ReactElement {
  return (
    <Icon>
      <path d="M12 4a3 3 0 0 0-3 3v5a3 3 0 0 0 6 0V7a3 3 0 0 0-3-3Z" />
      <path d="M5 11a7 7 0 0 0 14 0" />
      <path d="M12 18v3" />
    </Icon>
  )
}

function ArrowUpIcon(): ReactElement {
  return (
    <Icon>
      <path d="M12 19V5" />
      <path d="m6 11 6-6 6 6" />
    </Icon>
  )
}

function StopIcon(): ReactElement {
  return (
    <Icon>
      <rect x="7" y="7" width="10" height="10" rx="1.5" />
    </Icon>
  )
}

function ChevronDownIcon(): ReactElement {
  return (
    <Icon>
      <path d="m7 10 5 5 5-5" />
    </Icon>
  )
}

function ChevronLeftIcon(): ReactElement {
  return (
    <Icon>
      <path d="m15 6-6 6 6 6" />
    </Icon>
  )
}

function ChevronRightIcon(): ReactElement {
  return (
    <Icon>
      <path d="m9 6 6 6-6 6" />
    </Icon>
  )
}

function ArrowRightIcon(): ReactElement {
  return (
    <Icon>
      <path d="M5 12h14" />
      <path d="m13 6 6 6-6 6" />
    </Icon>
  )
}

function ExpandIcon(): ReactElement {
  return (
    <Icon>
      <path d="M9 4H5a1 1 0 0 0-1 1v4" />
      <path d="M15 4h4a1 1 0 0 1 1 1v4" />
      <path d="M15 20h4a1 1 0 0 0 1-1v-4" />
      <path d="M9 20H5a1 1 0 0 1-1-1v-4" />
    </Icon>
  )
}

function CloseIcon(): ReactElement {
  return (
    <Icon>
      <path d="m7 7 10 10" />
      <path d="m17 7-10 10" />
    </Icon>
  )
}

function RefreshIcon(): ReactElement {
  return (
    <Icon>
      <path d="M19 11a7 7 0 1 0-1.8 4.7" />
      <path d="M19 5.5V11h-5.5" />
    </Icon>
  )
}

function ExternalLinkIcon(): ReactElement {
  return (
    <Icon>
      <path d="M14 5h5v5" />
      <path d="M19 5 10.5 13.5" />
      <path d="M18 13.5V18a1.5 1.5 0 0 1-1.5 1.5h-10A1.5 1.5 0 0 1 5 18V8a1.5 1.5 0 0 1 1.5-1.5H11" />
    </Icon>
  )
}

function GlobeIcon(): ReactElement {
  return (
    <Icon>
      <circle cx="12" cy="12" r="8" />
      <path d="M4 12h16" />
      <path d="M12 4c2.5 2.5 2.5 13 0 16M12 4c-2.5 2.5-2.5 13 0 16" />
    </Icon>
  )
}

function FileIcon(): ReactElement {
  return (
    <Icon>
      <path d="M7 3.5h7l3 3V20H7z" />
      <path d="M14 3.5V7h3" />
      <path d="M9.5 12h5" />
      <path d="M9.5 15h5" />
    </Icon>
  )
}

function FolderTreeIcon(): ReactElement {
  return (
    <Icon>
      <path d="M4 6h6l2 2h8v5H4z" />
      <path d="M7 13v4h5" />
      <path d="M14 17h6" />
    </Icon>
  )
}
