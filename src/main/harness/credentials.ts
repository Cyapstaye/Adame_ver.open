import { existsSync, mkdirSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { safeStorage, type App } from '../../shared/electron'
import type { ApiKeyStatus, OpenAiOAuthStatus, SaveApiKeyResult } from '../../shared/harness-types'

type ApiKeyProvider = 'openai' | 'anthropic' | 'deepseek' | 'local'

interface SecretFile {
  provider: ApiKeyProvider
  encryptedValue: string
  updatedAt: string
}

// The full "Sign in with ChatGPT" token bundle, persisted encrypted at rest. Stays in
// the main process — only OpenAiOAuthStatus (no secrets) is ever exposed to the renderer.
export interface OpenAiOAuthTokens {
  accessToken: string
  refreshToken: string | null
  accountId: string | null
  planType: string | null
  // Absolute expiry of the access token (epoch ms), used to refresh proactively.
  expiresAt: number
}

interface OAuthSecretFile {
  encryptedValue: string
  updatedAt: string
}

export class CredentialsStore {
  private readonly secretsDir: string
  private readonly openAiKeyPath: string
  private readonly anthropicKeyPath: string
  private readonly deepSeekKeyPath: string
  private readonly openAiOAuthPath: string

  constructor(app: App) {
    this.secretsDir = join(app.getPath('userData'), 'Adame', 'secrets')
    this.openAiKeyPath = join(this.secretsDir, 'openai-api-key.json')
    this.anthropicKeyPath = join(this.secretsDir, 'anthropic-api-key.json')
    this.deepSeekKeyPath = join(this.secretsDir, 'deepseek-api-key.json')
    this.openAiOAuthPath = join(this.secretsDir, 'openai-oauth.json')
    mkdirSync(this.secretsDir, { recursive: true })
  }

  // --- "Sign in with ChatGPT" (OAuth) token bundle ------------------------------

  saveOpenAiOAuthTokens(tokens: OpenAiOAuthTokens): void {
    if (!safeStorage.isEncryptionAvailable()) {
      throw new Error('Electron safeStorage encryption is not available on this machine')
    }
    const encrypted = safeStorage.encryptString(JSON.stringify(tokens))
    const payload: OAuthSecretFile = {
      encryptedValue: encrypted.toString('base64'),
      updatedAt: new Date().toISOString()
    }
    writeFileSync(this.openAiOAuthPath, JSON.stringify(payload, null, 2), { mode: 0o600 })
  }

  readOpenAiOAuthTokens(): OpenAiOAuthTokens | null {
    if (!existsSync(this.openAiOAuthPath) || !safeStorage.isEncryptionAvailable()) {
      return null
    }
    try {
      const payload = JSON.parse(readFileSync(this.openAiOAuthPath, 'utf8')) as OAuthSecretFile
      if (!payload.encryptedValue) {
        return null
      }
      const decrypted = safeStorage.decryptString(Buffer.from(payload.encryptedValue, 'base64'))
      const tokens = JSON.parse(decrypted) as OpenAiOAuthTokens
      return tokens.accessToken ? tokens : null
    } catch {
      return null
    }
  }

  clearOpenAiOAuth(): void {
    this.deleteApiKey(this.openAiOAuthPath)
  }

  getOpenAiOAuthStatus(): OpenAiOAuthStatus {
    const tokens = this.readOpenAiOAuthTokens()
    if (!tokens) {
      return { connected: false, accountId: null, planType: null, expiresAt: null }
    }
    return {
      connected: true,
      accountId: tokens.accountId,
      planType: tokens.planType,
      expiresAt: tokens.expiresAt ? new Date(tokens.expiresAt).toISOString() : null
    }
  }

  getOpenAiApiKeyStatus(): ApiKeyStatus {
    return this.getApiKeyStatus('openai', this.openAiKeyPath, 'OPENAI_API_KEY')
  }

  getAnthropicApiKeyStatus(): ApiKeyStatus {
    return this.getApiKeyStatus('anthropic', this.anthropicKeyPath, 'ANTHROPIC_API_KEY')
  }

  getDeepSeekApiKeyStatus(): ApiKeyStatus {
    return this.getApiKeyStatus('deepseek', this.deepSeekKeyPath, 'DEEPSEEK_API_KEY')
  }

  saveOpenAiApiKey(apiKey: string): SaveApiKeyResult {
    return this.saveOptionalApiKey('openai', this.openAiKeyPath, apiKey, 'OpenAI')
  }

  saveAnthropicApiKey(apiKey: string): SaveApiKeyResult {
    return this.saveOptionalApiKey('anthropic', this.anthropicKeyPath, apiKey, 'Anthropic')
  }

  saveDeepSeekApiKey(apiKey: string): SaveApiKeyResult {
    return this.saveOptionalApiKey('deepseek', this.deepSeekKeyPath, apiKey, 'DeepSeek')
  }

  readOpenAiApiKey(): string | null {
    return this.readApiKey(this.openAiKeyPath) ?? process.env.OPENAI_API_KEY ?? null
  }

  readAnthropicApiKey(): string | null {
    return this.readApiKey(this.anthropicKeyPath) ?? process.env.ANTHROPIC_API_KEY ?? null
  }

  readDeepSeekApiKey(): string | null {
    return this.readApiKey(this.deepSeekKeyPath) ?? process.env.DEEPSEEK_API_KEY ?? null
  }

  private getApiKeyStatus(provider: ApiKeyProvider, keyPath: string, envName: string): ApiKeyStatus {
    const encryptionAvailable = safeStorage.isEncryptionAvailable()
    const storedKey = this.readApiKey(keyPath)

    if (storedKey) {
      return {
        configured: true,
        source: 'safeStorage',
        encryptionAvailable,
        maskedKey: maskSecret(storedKey)
      }
    }

    const envKey = process.env[envName]
    if (envKey) {
      return {
        configured: true,
        source: 'environment',
        encryptionAvailable,
        maskedKey: maskSecret(envKey)
      }
    }

    return {
      configured: false,
      source: 'none',
      encryptionAvailable,
      maskedKey: null
    }
  }

  private deleteApiKey(keyPath: string): void {
    if (!existsSync(keyPath)) {
      return
    }
    try {
      unlinkSync(keyPath)
    } catch {
      // A stale key file should not block saving optional local settings.
    }
  }

  private saveOptionalApiKey(
    provider: ApiKeyProvider,
    keyPath: string,
    apiKey: string,
    providerLabel: string
  ): SaveApiKeyResult {
    const trimmed = apiKey.trim()
    if (!trimmed) {
      this.deleteApiKey(keyPath)
      return { configured: false }
    }
    return this.saveApiKey(provider, keyPath, trimmed, providerLabel)
  }

  private saveApiKey(
    provider: ApiKeyProvider,
    keyPath: string,
    apiKey: string,
    providerLabel: string
  ): SaveApiKeyResult {
    const trimmed = apiKey.trim()
    if (!trimmed) {
      throw new Error(`${providerLabel} API key is required`)
    }
    if (!safeStorage.isEncryptionAvailable()) {
      throw new Error('Electron safeStorage encryption is not available on this machine')
    }

    const encrypted = safeStorage.encryptString(trimmed)
    const payload: SecretFile = {
      provider,
      encryptedValue: encrypted.toString('base64'),
      updatedAt: new Date().toISOString()
    }
    writeFileSync(keyPath, JSON.stringify(payload, null, 2), { mode: 0o600 })
    return { configured: true }
  }

  private readApiKey(keyPath: string): string | null {
    if (!existsSync(keyPath)) {
      return null
    }
    if (!safeStorage.isEncryptionAvailable()) {
      return null
    }

    let payload: SecretFile
    try {
      payload = JSON.parse(readFileSync(keyPath, 'utf8')) as SecretFile
    } catch {
      return null
    }
    if (!payload.encryptedValue) {
      return null
    }
    try {
      return safeStorage.decryptString(Buffer.from(payload.encryptedValue, 'base64'))
    } catch {
      return null
    }
  }
}

function maskSecret(secret: string): string {
  if (secret.length <= 8) {
    return '****'
  }
  return `${secret.slice(0, 3)}****${secret.slice(-4)}`
}
