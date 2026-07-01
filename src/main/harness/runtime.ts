import { BrowserWindow, dialog, shell, type App } from "../../shared/electron";
import { BackendBridge } from "./backend-bridge";
import { BrowserController } from "./browser-controller";
import { CredentialsStore } from "./credentials";
import { OpenAiOAuth } from "./openai-oauth";
import type {
  ApiKeyStatus,
  OpenAiOAuthStatus,
  ArtifactOpenResult,
  ArtifactReadResult,
  FileDiffResult,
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
  MemoryListResult,
  ExecutionAuthMode,
  ExecutionAuthModeResult,
  JsonValue,
  LoadedSession,
  LocalProviderSettings,
  ModelProvider,
  SaveLocalProviderSettingsInput,
  RunGraphDetailResult,
  SaveApiKeyResult,
  SessionSummary,
  ToolListResult,
  ToolStatusResult,
  SkillConfigCreateInput,
  SkillConfigImportInput,
  SkillConfigItem,
  SkillConfigListResult,
  SkillConfigUpdateInput,
  UploadedAttachment,
  WorkspaceContext,
  WorkspaceListResult,
} from "../../shared/harness-types";

interface SessionListResult {
  sessions: SessionSummary[];
}

interface SessionResult {
  session: SessionSummary;
}

interface SettingResult {
  key: string;
  value: JsonValue;
}

const WORKSPACE_PATH_SETTING_KEY = "workspace.path";
const WORKSPACE_AUTHORIZED_PATHS_SETTING_KEY = "workspace.authorized_paths";
const LOCAL_BASE_URL_SETTING_KEY = "local.base_url";
const LOCAL_MODEL_SETTING_KEY = "local.model";

export class AdameRuntime {
  private readonly backend: BackendBridge;
  private readonly credentials: CredentialsStore;
  private readonly openAiOAuth: OpenAiOAuth;
  private readonly browser: BrowserController;
  private initialized: Promise<void> | null = null;
  private readonly pendingClarifications = new Map<
    string,
    (response: JsonValue) => void
  >();

  constructor(app: App) {
    this.backend = new BackendBridge(app);
    this.credentials = new CredentialsStore(app);
    this.openAiOAuth = new OpenAiOAuth(this.credentials);
    this.browser = new BrowserController();
    this.backend.setRequestHandler((method, params) =>
      this.handleBackendRequest(method, params),
    );
  }

  onChatEvent(listener: (event: ChatEvent) => void): () => void {
    const handler = (notification: {
      method: string;
      params: unknown;
    }): void => {
      if (notification.method === "session/update") {
        listener(notification.params as ChatEvent);
      }
    };
    this.backend.on("notification", handler);
    return () => this.backend.off("notification", handler);
  }

  async initialize(): Promise<void> {
    if (!this.initialized) {
      this.initialized = this.backend.initialize().catch((error) => {
        this.initialized = null;
        throw error;
      });
    }
    return this.initialized;
  }

  getStatus(): BackendStatus {
    return this.backend.getStatus();
  }

  async ping(): Promise<BackendPingResult> {
    await this.initialize();
    return this.backend.call<BackendPingResult>("ping");
  }

  async listSessions(): Promise<SessionSummary[]> {
    await this.initialize();
    const result = await this.backend.call<SessionListResult>("session/list");
    return result.sessions;
  }

  async createSession(
    workspacePath: string | null = null,
  ): Promise<SessionSummary> {
    await this.initialize();
    const result = await this.backend.call<SessionResult>("session/new", {
      workspacePath,
    });
    return result.session;
  }

  async branchSession(
    sessionId: string,
    title: string | null = null,
    fromMessageId: number | null = null,
  ): Promise<LoadedSession> {
    await this.initialize();
    return this.backend.call<LoadedSession>("session/branch", {
      sessionId,
      title,
      fromMessageId,
    });
  }

  async loadSession(sessionId: string): Promise<LoadedSession> {
    await this.initialize();
    return this.backend.call<LoadedSession>("session/load", { sessionId });
  }

  async archiveSession(sessionId: string): Promise<SessionSummary> {
    await this.initialize();
    const result = await this.backend.call<SessionResult>("session/archive", {
      sessionId,
    });
    return result.session;
  }

  async renameSession(
    sessionId: string,
    title: string,
  ): Promise<SessionSummary> {
    await this.initialize();
    const result = await this.backend.call<SessionResult>("session/rename", {
      sessionId,
      title,
    });
    return result.session;
  }

  async setSessionPinned(
    sessionId: string,
    pinned: boolean,
  ): Promise<SessionSummary> {
    await this.initialize();
    const result = await this.backend.call<SessionResult>("session/pin", {
      sessionId,
      pinned,
    });
    return result.session;
  }

  async deleteSession(sessionId: string): Promise<SessionSummary> {
    await this.initialize();
    const result = await this.backend.call<SessionResult>("session/delete", {
      sessionId,
    });
    return result.session;
  }

  async getWorkspace(): Promise<WorkspaceContext> {
    await this.initialize();
    return workspaceFromPath(await this.getWorkspacePathSetting());
  }

  async listWorkspaces(): Promise<WorkspaceListResult> {
    await this.initialize();
    return this.getWorkspaceListResult();
  }

  async addWorkspacePath(workspacePath: string): Promise<WorkspaceListResult> {
    await this.initialize();
    const paths = await this.getAuthorizedWorkspacePaths();
    const normalizedPaths = uniqueNonEmptyStrings([...paths, workspacePath]);
    await this.setAuthorizedWorkspacePaths(normalizedPaths);
    await this.setWorkspacePathSetting(workspacePath);
    return this.getWorkspaceListResult();
  }

  async selectWorkspacePath(
    workspacePath: string,
  ): Promise<WorkspaceListResult> {
    await this.initialize();
    const paths = await this.getAuthorizedWorkspacePaths();
    const normalizedPaths = uniqueNonEmptyStrings([...paths, workspacePath]);
    await this.setAuthorizedWorkspacePaths(normalizedPaths);
    await this.setWorkspacePathSetting(workspacePath);
    return this.getWorkspaceListResult();
  }

  async clearWorkspace(): Promise<WorkspaceListResult> {
    await this.initialize();
    await this.setWorkspacePathSetting(null);
    return this.getWorkspaceListResult();
  }

  async removeWorkspacePath(
    workspacePath: string,
  ): Promise<WorkspaceListResult> {
    await this.initialize();
    const targetPath = workspacePath.trim();
    const paths = (await this.getAuthorizedWorkspacePaths()).filter(
      (path) => path !== targetPath,
    );
    const currentPath = await this.getWorkspacePathSetting();
    await this.setAuthorizedWorkspacePaths(paths);
    if (currentPath === targetPath) {
      await this.setWorkspacePathSetting(null);
    }
    return this.getWorkspaceListResult();
  }

  async getExecutionAuthMode(): Promise<ExecutionAuthModeResult> {
    await this.initialize();
    return this.backend.call<ExecutionAuthModeResult>("execution-auth/get");
  }

  async setExecutionAuthMode(
    mode: ExecutionAuthMode,
  ): Promise<ExecutionAuthModeResult> {
    await this.initialize();
    return this.backend.call<ExecutionAuthModeResult>("execution-auth/set", {
      mode,
    });
  }

  async listTools(): Promise<ToolListResult> {
    await this.initialize();
    return this.backend.call<ToolListResult>("tools/list");
  }

  async getToolStatus(
    sessionId: string | null = null,
  ): Promise<ToolStatusResult> {
    await this.initialize();
    const params: { sessionId: string | null; apiKey?: string } = { sessionId };
    const apiKey = this.credentials.readOpenAiApiKey();
    if (apiKey) {
      params.apiKey = apiKey;
    }
    return this.backend.call<ToolStatusResult>("tools/status", params);
  }

  async configureTool(key: string, value: JsonValue): Promise<JsonValue> {
    await this.initialize();
    return this.backend.call<JsonValue>("tools/configure", { key, value });
  }

  async listSkillConfig(): Promise<SkillConfigListResult> {
    await this.initialize();
    return this.backend.call<SkillConfigListResult>("skills/list-config");
  }

  async createSkillConfig(input: unknown): Promise<SkillConfigItem> {
    await this.initialize();
    const create =
      input && typeof input === "object" && !Array.isArray(input)
        ? (input as SkillConfigCreateInput)
        : { name: "" };
    return this.backend.call<SkillConfigItem>("skills/create-config", { ...create });
  }

  async importSkillConfig(input: unknown): Promise<SkillConfigItem> {
    await this.initialize();
    const imported =
      input && typeof input === "object" && !Array.isArray(input)
        ? (input as SkillConfigImportInput)
        : { path: "" };
    return this.backend.call<SkillConfigItem>("skills/import-config", { ...imported });
  }

  async updateSkillConfig(id: string, input: unknown): Promise<SkillConfigItem> {
    await this.initialize();
    const update =
      input && typeof input === "object" && !Array.isArray(input)
        ? (input as SkillConfigUpdateInput)
        : {};
    return this.backend.call<SkillConfigItem>("skills/update-config", { id, ...update });
  }

  async deleteSkillConfig(id: string): Promise<{ deleted: boolean; id: string }> {
    await this.initialize();
    return this.backend.call<{ deleted: boolean; id: string }>("skills/delete-config", { id });
  }

  async restoreSkillDefault(id: string): Promise<SkillConfigItem> {
    await this.initialize();
    return this.backend.call<SkillConfigItem>("skills/restore-default", { id });
  }

  async listProcesses(
    sessionId: string | null = null,
  ): Promise<BackendProcessResult> {
    await this.initialize();
    return this.backend.call<BackendProcessResult>("process/list", {
      sessionId,
    });
  }

  async stopProcess(
    processId: string,
    sessionId: string | null = null,
  ): Promise<BackendProcessResult> {
    await this.initialize();
    return this.backend.call<BackendProcessResult>("process/stop", {
      processId,
      sessionId,
    });
  }

  async openArtifact(path: string): Promise<ArtifactOpenResult> {
    await this.initialize();
    return this.backend.call<ArtifactOpenResult>("artifacts/open", { path });
  }

  async readArtifact(path: string): Promise<ArtifactReadResult> {
    await this.initialize();
    return this.backend.call<ArtifactReadResult>("artifacts/read", { path });
  }

  revealArtifact(path: string): { revealed: boolean } {
    // Open the containing folder and highlight the file (Finder/Explorer).
    shell.showItemInFolder(path);
    return { revealed: true };
  }

  async fileDiff(
    sessionId: string,
    turnId: string,
    path: string,
  ): Promise<FileDiffResult> {
    await this.initialize();
    return this.backend.call<FileDiffResult>("files/diff", {
      sessionId,
      turnId,
      path,
    });
  }

  async getRunGraphDetail(
    sessionId: string,
    turnId: string,
  ): Promise<RunGraphDetailResult> {
    await this.initialize();
    return this.backend.call<RunGraphDetailResult>("run_graph/detail", {
      sessionId,
      turnId,
    });
  }

  resolveClarification(
    requestId: string,
    answer: string | null,
    cancelled: boolean,
  ): { resolved: boolean } {
    const resolver = this.pendingClarifications.get(requestId);
    if (!resolver) {
      return { resolved: false };
    }
    this.pendingClarifications.delete(requestId);
    resolver({ answer: cancelled ? null : answer, cancelled });
    return { resolved: true };
  }

  async getContextStatus(sessionId: string): Promise<ContextStatus> {
    await this.initialize();
    return this.backend.call<ContextStatus>("context/status", { sessionId });
  }

  async listMemory(query: string | null = null): Promise<MemoryListResult> {
    await this.initialize();
    return this.backend.call<MemoryListResult>("memory/list", { query });
  }

  async deleteMemory(id: string): Promise<{ deleted: boolean; id: string }> {
    await this.initialize();
    return this.backend.call<{ deleted: boolean; id: string }>(
      "memory/delete",
      { id },
    );
  }

  async uploadAttachment(
    input: AttachmentUploadInput,
  ): Promise<AttachmentUploadResult> {
    await this.initialize();
    const params: { [key: string]: JsonValue } = {
      name: input.name,
      mimeType: input.mimeType,
      size: input.size,
    };
    if (input.path) {
      params.path = input.path;
    }
    if (input.base64) {
      params.base64 = input.base64;
    }
    return this.backend.call<AttachmentUploadResult>(
      "attachments/upload",
      params,
    );
  }

  getOpenAiApiKeyStatus(): ApiKeyStatus {
    return this.credentials.getOpenAiApiKeyStatus();
  }

  getOpenAiApiKey(): string | null {
    // Raw key for the renderer's Realtime (voice) WebSocket and settings inputs,
    // which can't read it from the backend. Local desktop app: the renderer is trusted.
    return this.credentials.readOpenAiApiKey() ?? null;
  }

  getAnthropicApiKey(): string | null {
    return this.credentials.readAnthropicApiKey() ?? null;
  }

  getDeepSeekApiKey(): string | null {
    return this.credentials.readDeepSeekApiKey() ?? null;
  }

  saveOpenAiApiKey(apiKey: string): SaveApiKeyResult {
    return this.credentials.saveOpenAiApiKey(apiKey);
  }

  getOpenAiOAuthStatus(): OpenAiOAuthStatus {
    return this.openAiOAuth.getStatus();
  }

  startOpenAiOAuth(): Promise<OpenAiOAuthStatus> {
    return this.openAiOAuth.startLogin();
  }

  logoutOpenAiOAuth(): OpenAiOAuthStatus {
    return this.openAiOAuth.logout();
  }

  getAnthropicApiKeyStatus(): ApiKeyStatus {
    return this.credentials.getAnthropicApiKeyStatus();
  }

  saveAnthropicApiKey(apiKey: string): SaveApiKeyResult {
    return this.credentials.saveAnthropicApiKey(apiKey);
  }

  getDeepSeekApiKeyStatus(): ApiKeyStatus {
    return this.credentials.getDeepSeekApiKeyStatus();
  }

  saveDeepSeekApiKey(apiKey: string): SaveApiKeyResult {
    return this.credentials.saveDeepSeekApiKey(apiKey);
  }

  async getLocalProviderSettings(): Promise<LocalProviderSettings> {
    await this.initialize();
    return {
      baseUrl: await this.getLocalBaseUrlSetting(),
      model: await this.getLocalModelSetting(),
    };
  }

  async saveLocalProviderSettings(
    settings: SaveLocalProviderSettingsInput,
  ): Promise<LocalProviderSettings> {
    await this.initialize();
    if ("baseUrl" in settings) {
      await this.setLocalBaseUrlSetting(settings.baseUrl ?? null);
    }
    if ("model" in settings) {
      await this.setLocalModelSetting(settings.model ?? null);
    }
    return this.getLocalProviderSettings();
  }

  async sendChatPrompt(
    sessionId: string,
    message: string,
    attachments: UploadedAttachment[] = [],
    options: ChatSendOptions = {},
  ): Promise<ChatPromptResult> {
    await this.initialize();
    const loadedSession = await this.backend.call<LoadedSession>(
      "session/load",
      { sessionId },
    );
    const params: { [key: string]: JsonValue } = {
      sessionId,
      message,
    };
    if (options.maxMode) {
      params.maxMode = true;
    }
    if (options.imageEdit) {
      params.imageEdit = true;
    }
    const selectedProvider =
      options.provider ??
      modelProviderFromString(loadedSession.session.provider) ??
      "openai";
    if (options.provider) {
      params.provider = options.provider;
    }
    if (options.model) {
      params.model = options.model;
    }
    if (loadedSession.session.workspacePath) {
      params.workspacePath = loadedSession.session.workspacePath;
    }
    const openAiApiKey = this.credentials.readOpenAiApiKey();
    const anthropicApiKey = this.credentials.readAnthropicApiKey();
    const deepSeekApiKey = this.credentials.readDeepSeekApiKey();
    if (openAiApiKey) {
      params.openAiApiKey = openAiApiKey;
      if (selectedProvider === "openai") {
        params.apiKey = openAiApiKey;
      }
    }
    if (anthropicApiKey) {
      params.anthropicApiKey = anthropicApiKey;
      if (selectedProvider === "anthropic") {
        params.apiKey = anthropicApiKey;
      }
    }
    if (deepSeekApiKey) {
      params.deepSeekApiKey = deepSeekApiKey;
      if (selectedProvider === "deepseek") {
        params.apiKey = deepSeekApiKey;
      }
    }
    if (selectedProvider === "local") {
      const localBaseUrl = await this.getLocalBaseUrlSetting();
      const localModel =
        options.model?.trim() || (await this.getLocalModelSetting());
      if (localBaseUrl) {
        params.localBaseUrl = localBaseUrl;
      }
      if (localModel && !params.model) {
        params.model = localModel;
      }
    }
    // "Sign in with ChatGPT" supersedes the stored OpenAI API key for routing: when a
    // valid subscription token is available, send it (refreshed here). The backend
    // routes all LLM calls through the Codex subscription endpoint, but KEEPS openAiApiKey
    // (when present) so direct-API media tools — image generation/edit, audio, which the
    // subscription token can't reach — still work on a dual login. The generic routing
    // `apiKey` is dropped so it can't be mistaken for the LLM key.
    if (selectedProvider === "openai") {
      const oauth = await this.openAiOAuth.getValidAccessToken();
      if (oauth) {
        params.openAiAuthMode = "oauth";
        params.openAiAccessToken = oauth.accessToken;
        if (oauth.accountId) {
          params.openAiAccountId = oauth.accountId;
        }
        delete params.apiKey;
      }
    }
    if (attachments.length > 0) {
      params.attachments = attachments.map((attachment) => ({
        id: attachment.id,
        name: attachment.name,
        mimeType: attachment.mimeType,
        size: attachment.size,
        path: attachment.path,
        createdAt: attachment.createdAt,
      }));
    }
    // No total-duration cap: a turn may legitimately run for minutes (e.g. several
    // image generations). Instead, fail only on 180s of complete silence — every
    // session/update notification rearms the clock. Per-call HTTP timeouts (120s
    // each, in media.py / the provider) still bound any single API request.
    try {
      return await this.backend.call<ChatPromptResult>(
        "chat/prompt",
        params,
        480000,
        { idle: true },
      );
    } catch (error) {
      // A failed turn — most often the 180s inactivity watchdog — can otherwise leave the
      // backend still grinding on the turn. Kill it (like a user Stop) so it doesn't run on
      // in limbo, then surface the error so the UI reports the turn as cut off.
      try {
        await this.interruptChat(sessionId);
      } catch {
        // best effort — the turn may already be gone
      }
      throw error;
    }
  }

  async interruptChat(sessionId: string): Promise<ChatInterruptResult> {
    await this.initialize();
    return this.backend.call<ChatInterruptResult>(
      "chat/interrupt",
      { sessionId },
      5000,
    );
  }

  private async handleBackendRequest(
    method: string,
    params: JsonValue,
  ): Promise<JsonValue> {
    if (method === "permission/request") {
      return this.requestToolPermission(params);
    }
    if (method === "artifacts/open") {
      return this.openArtifactRequest(params);
    }
    if (method === "clarify/request") {
      return this.requestClarification(params);
    }
    if (method.startsWith("browser/")) {
      return this.browser.handle(method, params);
    }
    throw new Error(`Main-process method not implemented: ${method}`);
  }

  private async openArtifactRequest(params: JsonValue): Promise<JsonValue> {
    const request = isRecord(params) ? params : {};
    const path = stringValue(request.path, "");
    if (!path) {
      return { opened: false, reason: "path is required" };
    }
    const error = await shell.openPath(path);
    return { opened: error === "", reason: error || null };
  }

  private async requestClarification(params: JsonValue): Promise<JsonValue> {
    const request = isRecord(params) ? params : {};
    const requestId = stringValue(request.requestId, "");
    if (!requestId || BrowserWindow.getAllWindows().length === 0) {
      return { cancelled: true, answer: null };
    }
    return new Promise<JsonValue>((resolve) => {
      this.pendingClarifications.set(requestId, resolve);
    });
  }

  private async requestToolPermission(params: JsonValue): Promise<JsonValue> {
    const request = isRecord(params) ? params : {};
    const toolName = stringValue(request.toolName, "tool");
    const summary = stringValue(request.summary, `Allow ${toolName}?`);
    const detail = stringValue(request.detail, "");
    const focusedWindow =
      BrowserWindow.getFocusedWindow() ??
      BrowserWindow.getAllWindows()[0] ??
      null;
    const buttons = [
      "Allow once",
      "Allow this session",
      "Always allow",
      "Deny",
    ];
    const options = {
      type: "question" as const,
      buttons,
      defaultId: 3,
      cancelId: 3,
      message: summary,
      detail: detail || `Adame wants to run ${toolName}.`,
    };
    const result = focusedWindow
      ? await dialog.showMessageBox(focusedWindow, options)
      : await dialog.showMessageBox(options);
    const scope =
      result.response === 1
        ? "session"
        : result.response === 2
          ? "always"
          : "once";
    return {
      approved: result.response !== 3,
      scope,
    };
  }

  async stop(): Promise<void> {
    await this.backend.stop();
  }

  terminate(): void {
    this.browser.disposeAll();
    this.backend.terminate();
  }

  private async getWorkspaceListResult(): Promise<WorkspaceListResult> {
    const currentPath = await this.getWorkspacePathSetting();
    const sessionWorkspacePaths =
      await this.getSessionWorkspacePathsByRecency();
    const authorizedPaths = uniqueNonEmptyStrings([
      ...(await this.getAuthorizedWorkspacePaths()),
      ...(currentPath ? [currentPath] : []),
    ]);
    const paths = uniqueNonEmptyStrings([
      ...sessionWorkspacePaths,
      ...authorizedPaths,
    ]);
    await this.setAuthorizedWorkspacePaths(authorizedPaths);
    return {
      current: workspaceFromPath(currentPath),
      workspaces: paths
        .map(workspaceFromPath)
        .filter((workspace): workspace is WorkspaceContext & { path: string } =>
          Boolean(workspace.path),
        ),
    };
  }

  private async getSessionWorkspacePathsByRecency(): Promise<string[]> {
    const result = await this.backend.call<SessionListResult>("session/list");
    const sessions = [...result.sessions]
      .filter(
        (session) =>
          session.messageCount > 0 &&
          isRealWorkspacePathForSession(session.workspacePath, session.id),
      )
      .sort((left, right) => right.updatedAt - left.updatedAt);

    return uniqueNonEmptyStrings(
      sessions
        .map((session) => session.workspacePath)
        .filter((workspacePath): workspacePath is string =>
          Boolean(workspacePath),
        ),
    );
  }

  private async getWorkspacePathSetting(): Promise<string | null> {
    const result = await this.backend.call<SettingResult>("settings/get", {
      key: WORKSPACE_PATH_SETTING_KEY,
      default: null,
    });
    return typeof result.value === "string" && result.value.trim()
      ? result.value
      : null;
  }

  private async setWorkspacePathSetting(
    workspacePath: string | null,
  ): Promise<void> {
    await this.backend.call("settings/set", {
      key: WORKSPACE_PATH_SETTING_KEY,
      value: workspacePath,
    });
  }

  private async getLocalBaseUrlSetting(): Promise<string | null> {
    const result = await this.backend.call<SettingResult>("settings/get", {
      key: LOCAL_BASE_URL_SETTING_KEY,
      default: null,
    });
    return typeof result.value === "string" && result.value.trim()
      ? result.value
      : null;
  }

  private async setLocalBaseUrlSetting(baseUrl: string | null): Promise<void> {
    await this.backend.call("settings/set", {
      key: LOCAL_BASE_URL_SETTING_KEY,
      value: baseUrl?.trim() || null,
    });
  }

  private async getLocalModelSetting(): Promise<string | null> {
    const result = await this.backend.call<SettingResult>("settings/get", {
      key: LOCAL_MODEL_SETTING_KEY,
      default: null,
    });
    return typeof result.value === "string" && result.value.trim()
      ? result.value
      : null;
  }

  private async setLocalModelSetting(model: string | null): Promise<void> {
    await this.backend.call("settings/set", {
      key: LOCAL_MODEL_SETTING_KEY,
      value: model?.trim() || null,
    });
  }

  private async getAuthorizedWorkspacePaths(): Promise<string[]> {
    const result = await this.backend.call<SettingResult>("settings/get", {
      key: WORKSPACE_AUTHORIZED_PATHS_SETTING_KEY,
      default: [],
    });
    if (!Array.isArray(result.value)) {
      return [];
    }
    return uniqueNonEmptyStrings(
      result.value.filter(
        (value): value is string => typeof value === "string",
      ),
    );
  }

  private async setAuthorizedWorkspacePaths(
    workspacePaths: string[],
  ): Promise<void> {
    await this.backend.call("settings/set", {
      key: WORKSPACE_AUTHORIZED_PATHS_SETTING_KEY,
      value: uniqueNonEmptyStrings(workspacePaths),
    });
  }
}

function uniqueNonEmptyStrings(values: string[]): string[] {
  const seen = new Set<string>();
  const result: string[] = [];
  for (const value of values) {
    const normalized = value.trim();
    if (!normalized || seen.has(normalized)) {
      continue;
    }
    seen.add(normalized);
    result.push(normalized);
  }
  return result;
}

function isRecord(value: JsonValue): value is { [key: string]: JsonValue } {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function stringValue(value: JsonValue | undefined, fallback: string): string {
  return typeof value === "string" && value.trim() ? value : fallback;
}

function modelProviderFromString(
  value: string | null | undefined,
): ModelProvider | null {
  return value === "openai" ||
    value === "anthropic" ||
    value === "deepseek" ||
    value === "local"
    ? value
    : null;
}

function isRealWorkspacePathForSession(
  workspacePath: string | null,
  sessionId: string,
): workspacePath is string {
  return (
    Boolean(workspacePath) && !workspacePath!.endsWith(`${sessionId}_output`)
  );
}

function workspaceFromPath(workspacePath: string | null): WorkspaceContext {
  if (!workspacePath) {
    return { path: null, name: null };
  }
  const normalized = workspacePath.replace(/\/+$/, "");
  const name = normalized.split("/").pop() || normalized;
  return { path: workspacePath, name };
}
