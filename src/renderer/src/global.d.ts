import type { AdameBridge } from '../../shared/harness-types'

declare global {
  interface Window {
    adame?: AdameBridge
  }
}

export {}
