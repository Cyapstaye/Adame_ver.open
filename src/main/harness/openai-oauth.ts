import { createHash, randomBytes } from 'node:crypto'
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http'
import { shell } from '../../shared/electron'
import type { OpenAiOAuthStatus } from '../../shared/harness-types'
import type { CredentialsStore, OpenAiOAuthTokens } from './credentials'

// "Sign in with ChatGPT" lets a ChatGPT Plus/Pro/Team subscriber drive the OpenAI
// provider through their subscription instead of a metered API key. This is the same
// OAuth 2.0 + PKCE flow the Codex CLI uses. The client id and endpoints are OpenAI's
// public first-party values; the token is then spoken to an undocumented Codex backend
// (see providers/openai.py). OpenAI can change any of this without notice.
const CLIENT_ID = 'app_EMoamEEZ73f0CkXaXp7hrann'
const AUTHORIZE_URL = 'https://auth.openai.com/oauth/authorize'
const TOKEN_URL = 'https://auth.openai.com/oauth/token'
const CALLBACK_PORT = 1455
const CALLBACK_PATH = '/auth/callback'
const REDIRECT_URI = `http://localhost:${CALLBACK_PORT}${CALLBACK_PATH}`
const SCOPE = 'openid profile email offline_access'
// Refresh a little before the token actually expires so an in-flight turn never races
// the boundary.
const EXPIRY_SKEW_MS = 60_000
// Abandon a login the user never completes so the loopback port is freed.
const LOGIN_TIMEOUT_MS = 5 * 60_000

function base64url(buf: Buffer): string {
  return buf.toString('base64').replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
}

function generatePkce(): { verifier: string; challenge: string } {
  const verifier = base64url(randomBytes(64))
  const challenge = base64url(createHash('sha256').update(verifier).digest())
  return { verifier, challenge }
}

interface JwtAuthClaims {
  chatgpt_account_id?: string
  chatgpt_plan_type?: string
}

function decodeJwtClaims(jwt: string): Record<string, unknown> | null {
  const parts = jwt.split('.')
  if (parts.length < 2) {
    return null
  }
  try {
    const json = Buffer.from(parts[1].replace(/-/g, '+').replace(/_/g, '/'), 'base64').toString('utf8')
    return JSON.parse(json) as Record<string, unknown>
  } catch {
    return null
  }
}

// The ChatGPT account id + plan live in a namespaced claim of the id_token (and, as a
// fallback, the access token). The Codex backend requires the account id header.
function extractAccount(idToken: string | undefined, accessToken: string): { accountId: string | null; planType: string | null } {
  for (const jwt of [idToken, accessToken]) {
    if (!jwt) {
      continue
    }
    const claims = decodeJwtClaims(jwt)
    const auth = claims?.['https://api.openai.com/auth'] as JwtAuthClaims | undefined
    if (auth?.chatgpt_account_id) {
      return { accountId: auth.chatgpt_account_id, planType: auth.chatgpt_plan_type ?? null }
    }
  }
  return { accountId: null, planType: null }
}

interface TokenResponse {
  access_token?: string
  refresh_token?: string
  id_token?: string
  expires_in?: number
}

export class OpenAiOAuth {
  private loginInProgress = false

  constructor(private readonly credentials: CredentialsStore) {}

  getStatus(): OpenAiOAuthStatus {
    return this.credentials.getOpenAiOAuthStatus()
  }

  logout(): OpenAiOAuthStatus {
    this.credentials.clearOpenAiOAuth()
    return this.getStatus()
  }

  // Drive the full browser flow: open the consent page, catch the loopback redirect,
  // exchange the code, persist the tokens. Resolves with the connected status.
  async startLogin(): Promise<OpenAiOAuthStatus> {
    if (this.loginInProgress) {
      throw new Error('A ChatGPT sign-in is already in progress.')
    }
    this.loginInProgress = true
    try {
      const { verifier, challenge } = generatePkce()
      const state = base64url(randomBytes(32))
      const code = await this.awaitAuthorizationCode(state, challenge)
      const tokens = await this.exchangeCode(code, verifier)
      this.credentials.saveOpenAiOAuthTokens(tokens)
      return this.getStatus()
    } finally {
      this.loginInProgress = false
    }
  }

  // Returns a non-expired access token (refreshing if needed) plus the account id, or
  // null when the user is not signed in / the session can no longer be refreshed.
  async getValidAccessToken(): Promise<{ accessToken: string; accountId: string | null } | null> {
    let tokens = this.credentials.readOpenAiOAuthTokens()
    if (!tokens) {
      return null
    }
    if (tokens.expiresAt - EXPIRY_SKEW_MS <= Date.now()) {
      const refreshed = await this.refresh(tokens)
      if (!refreshed) {
        return null
      }
      tokens = refreshed
    }
    return { accessToken: tokens.accessToken, accountId: tokens.accountId }
  }

  private awaitAuthorizationCode(state: string, challenge: string): Promise<string> {
    return new Promise<string>((resolve, reject) => {
      let settled = false
      const server: Server = createServer((req: IncomingMessage, res: ServerResponse) => {
        const requestUrl = new URL(req.url ?? '/', REDIRECT_URI)
        if (requestUrl.pathname !== CALLBACK_PATH) {
          res.writeHead(404).end()
          return
        }
        const returnedState = requestUrl.searchParams.get('state')
        const code = requestUrl.searchParams.get('code')
        const error = requestUrl.searchParams.get('error')
        const finish = (ok: boolean): void => {
          res.writeHead(200, { 'Content-Type': 'text/html' }).end(
            `<!doctype html><meta charset="utf-8"><title>Adame</title>` +
              `<body style="font-family:system-ui;padding:3rem;text-align:center">` +
              `<h2>${ok ? 'Signed in to ChatGPT' : 'Sign-in failed'}</h2>` +
              `<p>You can close this tab and return to Adame.</p></body>`
          )
          close()
        }
        if (error) {
          finish(false)
          fail(new Error(`ChatGPT sign-in was denied (${error}).`))
          return
        }
        if (!code || returnedState !== state) {
          finish(false)
          fail(new Error('ChatGPT sign-in returned an invalid response.'))
          return
        }
        finish(true)
        if (!settled) {
          settled = true
          resolve(code)
        }
      })

      const timer = setTimeout(() => fail(new Error('ChatGPT sign-in timed out.')), LOGIN_TIMEOUT_MS)

      function close(): void {
        clearTimeout(timer)
        server.close()
      }
      function fail(err: Error): void {
        if (settled) {
          return
        }
        settled = true
        close()
        reject(err)
      }

      server.on('error', (err: NodeJS.ErrnoException) => {
        const message =
          err.code === 'EADDRINUSE'
            ? `Port ${CALLBACK_PORT} is in use — close whatever is using it and try again.`
            : `Could not start the sign-in listener: ${err.message}`
        fail(new Error(message))
      })

      server.listen(CALLBACK_PORT, '127.0.0.1', () => {
        const authorizeUrl = new URL(AUTHORIZE_URL)
        authorizeUrl.search = new URLSearchParams({
          response_type: 'code',
          client_id: CLIENT_ID,
          redirect_uri: REDIRECT_URI,
          scope: SCOPE,
          code_challenge: challenge,
          code_challenge_method: 'S256',
          // Mirror the Codex CLI so the id_token carries the chatgpt_account_id claim.
          id_token_add_organizations: 'true',
          codex_cli_simplified_flow: 'true',
          state
        }).toString()
        void shell.openExternal(authorizeUrl.toString())
      })
    })
  }

  private async exchangeCode(code: string, verifier: string): Promise<OpenAiOAuthTokens> {
    const data = await this.postToken({
      grant_type: 'authorization_code',
      code,
      redirect_uri: REDIRECT_URI,
      client_id: CLIENT_ID,
      code_verifier: verifier
    })
    if (!data.access_token) {
      throw new Error('ChatGPT sign-in did not return an access token.')
    }
    const { accountId, planType } = extractAccount(data.id_token, data.access_token)
    return {
      accessToken: data.access_token,
      refreshToken: data.refresh_token ?? null,
      accountId,
      planType,
      expiresAt: Date.now() + (data.expires_in ?? 3600) * 1000
    }
  }

  // The refresh response omits the account id, so carry the previously-extracted
  // accountId/planType forward. A hard failure clears the session (forces re-login).
  private async refresh(current: OpenAiOAuthTokens): Promise<OpenAiOAuthTokens | null> {
    if (!current.refreshToken) {
      this.credentials.clearOpenAiOAuth()
      return null
    }
    let data: TokenResponse
    try {
      data = await this.postToken({
        grant_type: 'refresh_token',
        refresh_token: current.refreshToken,
        client_id: CLIENT_ID,
        scope: SCOPE
      })
    } catch {
      this.credentials.clearOpenAiOAuth()
      return null
    }
    if (!data.access_token) {
      this.credentials.clearOpenAiOAuth()
      return null
    }
    const refreshedAccount = extractAccount(data.id_token, data.access_token)
    const tokens: OpenAiOAuthTokens = {
      accessToken: data.access_token,
      refreshToken: data.refresh_token ?? current.refreshToken,
      accountId: refreshedAccount.accountId ?? current.accountId,
      planType: refreshedAccount.planType ?? current.planType,
      expiresAt: Date.now() + (data.expires_in ?? 3600) * 1000
    }
    this.credentials.saveOpenAiOAuthTokens(tokens)
    return tokens
  }

  private async postToken(params: Record<string, string>): Promise<TokenResponse> {
    const response = await fetch(TOKEN_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: new URLSearchParams(params).toString()
    })
    if (!response.ok) {
      const detail = await response.text().catch(() => '')
      throw new Error(`Token request failed (HTTP ${response.status}): ${detail.slice(0, 200)}`)
    }
    return (await response.json()) as TokenResponse
  }
}
