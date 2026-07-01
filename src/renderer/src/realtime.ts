// Voice input for the composer: record the mic, then transcribe the clip with the
// OpenAI transcription API and hand the text back. No realtime streaming or turn
// detection — you speak, click the mic to stop, and it's typed into the composer.
// Sending the message stays a manual button.

const TRANSCRIBE_MODEL = 'gpt-4o-transcribe'
const TRANSCRIPTIONS_URL = 'https://api.openai.com/v1/audio/transcriptions'

export interface VoiceCaptureHandle {
  // Stop recording and transcribe what was captured.
  stop: () => void
  // Stop recording and discard it (no transcription).
  cancel: () => void
}

export interface VoiceCaptureOptions {
  apiKey: string
  onTranscript: (text: string) => void
  onError: (message: string) => void
}

export async function startVoiceCapture(options: VoiceCaptureOptions): Promise<VoiceCaptureHandle> {
  const { apiKey, onTranscript, onError } = options
  let stream: MediaStream | null = null
  let cancelled = false
  const chunks: BlobPart[] = []

  const stopTracks = (): void => stream?.getTracks().forEach((track) => track.stop())

  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } })
  } catch {
    onError('Microphone access was denied.')
    return { stop: () => undefined, cancel: () => undefined }
  }

  const recorder = new MediaRecorder(stream)
  recorder.ondataavailable = (event: BlobEvent): void => {
    if (event.data.size > 0) chunks.push(event.data)
  }
  recorder.onstop = (): void => {
    stopTracks()
    if (cancelled || chunks.length === 0) return
    void transcribe(new Blob(chunks, { type: recorder.mimeType || 'audio/webm' }), apiKey, onTranscript, onError)
  }
  recorder.start()

  return {
    stop: () => {
      if (recorder.state !== 'inactive') recorder.stop()
      else stopTracks()
    },
    cancel: () => {
      cancelled = true
      if (recorder.state !== 'inactive') recorder.stop()
      else stopTracks()
    }
  }
}

async function transcribe(
  blob: Blob,
  apiKey: string,
  onTranscript: (text: string) => void,
  onError: (message: string) => void
): Promise<void> {
  const ext = blob.type.includes('ogg') ? 'ogg' : blob.type.includes('mp4') ? 'mp4' : 'webm'
  const form = new FormData()
  form.append('file', blob, `audio.${ext}`)
  form.append('model', TRANSCRIBE_MODEL)
  try {
    const response = await fetch(TRANSCRIPTIONS_URL, {
      method: 'POST',
      headers: { Authorization: `Bearer ${apiKey}` },
      body: form
    })
    if (!response.ok) {
      const detail = await response.text().catch(() => '')
      onError(`Transcription failed (${response.status}). ${detail.slice(0, 160)}`)
      return
    }
    const data = (await response.json()) as { text?: string }
    const text = (data.text ?? '').trim()
    if (text) onTranscript(text)
  } catch (error) {
    onError(error instanceof Error ? error.message : 'Transcription request failed.')
  }
}
