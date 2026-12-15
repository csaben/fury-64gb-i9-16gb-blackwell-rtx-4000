import { Plugin } from "@opencode/plugin/tui"
import { createSignal, Show } from "solid-js"
import { spawn, spawnSync, type ChildProcess } from "node:child_process"
import { existsSync, readFileSync } from "node:fs"
import os from "node:os"
import path from "node:path"

interface VoiceConfig {
  baseUrl: string
  model: string
  hotkey: string
  pauseMs: number
  partialMs: number
  maxChunkMs: number
  energyThreshold: number
  pulseServer: string
  source: string
}

const DEFAULT_CONFIG: VoiceConfig = {
  baseUrl: "http://127.0.0.1:8001/v1",
  model: "qwen3-asr-0.6b",
  hotkey: "alt+m",
  pauseMs: 650,
  partialMs: 700,
  maxChunkMs: 15000,
  energyThreshold: 0.008,
  pulseServer: "/mnt/wslg/PulseServer",
  source: "",
}

const SAMPLE_RATE = 16000
const BYTES_PER_SAMPLE = 2
const FRAME_MS = 50
const FRAME_BYTES = (SAMPLE_RATE * BYTES_PER_SAMPLE * FRAME_MS) / 1000 // 1600 bytes = 50ms
const PREROLL_FRAMES = 5 // 250ms pre-roll so word onsets aren't clipped

function loadVoiceConfig(options?: Record<string, any>): VoiceConfig {
  const cfgPath = path.join(os.homedir(), ".config", "opencode", "fury-voice.json")
  let fileCfg: Partial<VoiceConfig> = {}
  try {
    if (existsSync(cfgPath)) {
      fileCfg = JSON.parse(readFileSync(cfgPath, "utf8"))
    }
  } catch {
    // Fall back to defaults if JSON is invalid
  }
  return {
    ...DEFAULT_CONFIG,
    ...fileCfg,
    ...(options && typeof options === "object" ? options : {}),
  }
}

function buildPulseEnv(cfg: VoiceConfig): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = { ...process.env }
  if (!env.PULSE_SERVER) {
    if (cfg.pulseServer && existsSync(cfg.pulseServer)) {
      env.PULSE_SERVER = cfg.pulseServer
    } else if (existsSync("/mnt/wslg/PulseServer")) {
      env.PULSE_SERVER = "/mnt/wslg/PulseServer"
    }
  }
  return env
}

function detectPulseSource(cfg: VoiceConfig, env: NodeJS.ProcessEnv): string | undefined {
  if (cfg.source && cfg.source.trim()) return cfg.source.trim()
  try {
    const res = spawnSync("pactl", ["list", "short", "sources"], {
      env,
      encoding: "utf8",
      timeout: 2000,
    })
    if (res.status === 0 && res.stdout) {
      const names = res.stdout
        .split("\n")
        .map((line) => line.trim().split(/\s+/)[1])
        .filter((name): name is string => Boolean(name))
      // Prefer WSLg RDP mic or any non-monitor input source
      const rdp = names.find((n) => !n.endsWith(".monitor") && /rdp|mic|input/i.test(n))
      if (rdp) return rdp
      const nonMonitor = names.find((n) => !n.endsWith(".monitor"))
      if (nonMonitor) return nonMonitor
    }
  } catch {
    // pactl unavailable; let parec/ffmpeg use default source
  }
  return undefined
}

function commandExists(cmd: string): boolean {
  const res = spawnSync("which", [cmd], { encoding: "utf8", timeout: 1500 })
  return res.status === 0
}

function wrapWav(pcm: Buffer, sampleRate = SAMPLE_RATE): Buffer {
  const header = Buffer.alloc(44)
  header.write("RIFF", 0)
  header.writeUInt32LE(36 + pcm.length, 4)
  header.write("WAVE", 8)
  header.write("fmt ", 12)
  header.writeUInt32LE(16, 16)
  header.writeUInt16LE(1, 20) // PCM
  header.writeUInt16LE(1, 22) // mono
  header.writeUInt32LE(sampleRate, 24)
  header.writeUInt32LE(sampleRate * 2, 28)
  header.writeUInt16LE(2, 32)
  header.writeUInt16LE(16, 34)
  header.write("data", 36)
  header.writeUInt32LE(pcm.length, 40)
  return Buffer.concat([header, pcm])
}

function frameRms(frame: Buffer): number {
  const samples = Math.floor(frame.length / 2)
  if (samples === 0) return 0
  let sumSq = 0
  for (let i = 0; i < samples; i++) {
    const v = frame.readInt16LE(i * 2) / 32768
    sumSq += v * v
  }
  return Math.sqrt(sumSq / samples)
}

function joinParts(...parts: string[]): string {
  let out = ""
  for (const raw of parts) {
    const p = raw.trim()
    if (!p) continue
    if (!out) {
      out = p
    } else if (/\s$/.test(out)) {
      out += p
    } else {
      out += " " + p
    }
  }
  return out
}

function transcriptionsUrl(baseUrl: string): string {
  const b = baseUrl.replace(/\/+$/, "")
  if (/\/audio\/transcriptions$/.test(b) || /\/inference$/.test(b)) return b
  return /\/v\d+$/.test(b) ? `${b}/audio/transcriptions` : `${b}/v1/audio/transcriptions`
}

async function transcribePcm(cfg: VoiceConfig, pcm: Buffer): Promise<string> {
  const wav = wrapWav(pcm)
  const fd = new FormData()
  fd.append("file", new Blob([new Uint8Array(wav)], { type: "audio/wav" }), "audio.wav")
  if (cfg.model) fd.append("model", cfg.model)
  fd.append("response_format", "json")
  fd.append("temperature", "0")

  const resp = await fetch(transcriptionsUrl(cfg.baseUrl), {
    method: "POST",
    body: fd,
    signal: AbortSignal.timeout(25000),
  })
  const text = await resp.text()
  if (!resp.ok) {
    throw new Error(`ASR HTTP ${resp.status}: ${text.slice(0, 160)}`)
  }
  try {
    const parsed = JSON.parse(text) as { text?: string }
    return String(parsed.text ?? "").trim()
  } catch {
    return text.trim()
  }
}

type EditorLike = {
  plainText: string
  isDestroyed?: boolean
  setText: (text: string) => void
  insertText?: (text: string) => void
  gotoBufferEnd?: () => void
  focus?: () => void
}

export default Plugin.define({
  id: "fury.voice",
  setup(context) {
    const initialCfg = loadVoiceConfig(context.options)

    const [recording, setRecording] = createSignal(false)
    const [transcribing, setTranscribing] = createSignal(false)
    const [speaking, setSpeaking] = createSignal(false)
    const [elapsedSec, setElapsedSec] = createSignal(0)
    const [hovered, setHovered] = createSignal(false)
    const [lastPreview, setLastPreview] = createSignal("")

    // Remember the last active prompt editor so clicking the footer button still edits it
    let lastEditor: EditorLike | null = null
    const getEditor = (): EditorLike | null => {
      const cur = (context.renderer as any)?.currentFocusedEditor as EditorLike | null | undefined
      if (cur && !cur.isDestroyed) {
        lastEditor = cur
        return cur
      }
      if (lastEditor && !lastEditor.isDestroyed) return lastEditor
      return null
    }

    // Track focused editor gently while typing
    const focusPoll = setInterval(() => {
      const cur = (context.renderer as any)?.currentFocusedEditor as EditorLike | null | undefined
      if (cur && !cur.isDestroyed) lastEditor = cur
    }, 500)

    let proc: ChildProcess | null = null
    let timer: ReturnType<typeof setInterval> | null = null
    let activeCfg: VoiceConfig = initialCfg
    let baseText = ""
    let committed = ""
    let tentative = ""
    let preroll: Buffer[] = []
    let chunkFrames: Buffer[] = []
    let leftover = Buffer.alloc(0)
    let inSpeech = false
    let silentMs = 0
    let chunkMs = 0
    let lastPartialAt = 0
    let partialInFlight = false
    let commitQueue: Promise<void> = Promise.resolve()
    let sessionToken = 0

    const syncEditor = () => {
      const full = joinParts(baseText, committed, tentative)
      const ed = getEditor()
      if (ed) {
        try {
          ed.setText(full)
          ed.gotoBufferEnd?.()
        } catch {
          // Ignore if editor was unmounted mid-update
        }
      }
      setLastPreview(joinParts(committed, tentative))
    }

    const enqueueCommit = (pcm: Buffer, token: number) => {
      if (pcm.length < FRAME_BYTES * 4) return // ignore <200ms blips
      setTranscribing(true)
      commitQueue = commitQueue
        .then(async () => {
          const text = await transcribePcm(activeCfg, pcm)
          if (token !== sessionToken) return
          if (text) {
            committed = joinParts(committed, text)
          }
          tentative = ""
          syncEditor()
        })
        .catch((err: unknown) => {
          if (token !== sessionToken) return
          const msg = err instanceof Error ? err.message : String(err)
          context.ui.toast.show({
            title: "Voice ASR Error",
            message: `${msg} (is 'fury-llm asr start' running?)`,
            variant: "error",
            duration: 5000,
          })
        })
        .finally(() => {
          if (token === sessionToken) setTranscribing(false)
        })
    }

    const triggerPartial = (pcm: Buffer, token: number) => {
      if (partialInFlight || pcm.length < FRAME_BYTES * 6) return
      partialInFlight = true
      transcribePcm(activeCfg, pcm)
        .then((text) => {
          if (token !== sessionToken || !recording()) return
          if (text && chunkFrames.length > 0) {
            tentative = text
            syncEditor()
          }
        })
        .catch(() => {
          // Non-fatal on tentative partial; commit will report errors
        })
        .finally(() => {
          partialInFlight = false
        })
    }

    const processFrame = (frame: Buffer, token: number) => {
      const rms = frameRms(frame)
      const loud = rms >= activeCfg.energyThreshold

      if (!inSpeech) {
        preroll.push(frame)
        if (preroll.length > PREROLL_FRAMES) preroll.shift()
        if (loud) {
          inSpeech = true
          setSpeaking(true)
          silentMs = 0
          chunkFrames = [...preroll]
          preroll = []
          chunkMs = chunkFrames.length * FRAME_MS
          lastPartialAt = Date.now()
        }
        return
      }

      chunkFrames.push(frame)
      chunkMs += FRAME_MS

      if (loud) {
        silentMs = 0
        setSpeaking(true)
      } else {
        silentMs += FRAME_MS
        if (silentMs >= 250) setSpeaking(false)
      }

      const now = Date.now()
      if (silentMs >= activeCfg.pauseMs || chunkMs >= activeCfg.maxChunkMs) {
        const pcm = Buffer.concat(chunkFrames)
        chunkFrames = []
        chunkMs = 0
        silentMs = 0
        inSpeech = false
        setSpeaking(false)
        enqueueCommit(pcm, token)
      } else if (now - lastPartialAt >= activeCfg.partialMs) {
        lastPartialAt = now
        const pcm = Buffer.concat(chunkFrames)
        triggerPartial(pcm, token)
      }
    }

    const stopDictation = async (flush = true) => {
      if (!recording() && !proc) return
      const token = sessionToken
      setRecording(false)
      setSpeaking(false)
      if (timer) {
        clearInterval(timer)
        timer = null
      }
      if (proc) {
        try {
          proc.kill("SIGTERM")
        } catch {}
        proc = null
      }

      if (flush && chunkFrames.length > 0) {
        const pcm = Buffer.concat(chunkFrames)
        chunkFrames = []
        chunkMs = 0
        inSpeech = false
        enqueueCommit(pcm, token)
      } else {
        chunkFrames = []
        chunkMs = 0
        inSpeech = false
      }

      await commitQueue
      const ed = getEditor()
      ed?.focus?.()
      ed?.gotoBufferEnd?.()
    }

    const startDictation = async () => {
      activeCfg = loadVoiceConfig(context.options)
      const env = buildPulseEnv(activeCfg)

      // Quick ASR reachability check before recording so failures are instant & obvious
      try {
        const healthUrl = activeCfg.baseUrl.replace(/\/+$/, "").replace(/\/v\d+$/, "") + "/health"
        const r = await fetch(healthUrl, { signal: AbortSignal.timeout(1500) })
        if (!r.ok) throw new Error(`HTTP ${r.status}`)
      } catch {
        context.ui.toast.show({
          title: "Qwen3-ASR not running",
          message: `Cannot reach ${activeCfg.baseUrl}. Run: fury-llm asr start`,
          variant: "warning",
          duration: 6000,
        })
        return
      }

      const useParec = commandExists("parec")
      const useFfmpeg = !useParec && commandExists("ffmpeg")
      if (!useParec && !useFfmpeg) {
        context.ui.toast.show({
          title: "Audio capture tool missing",
          message: "Install pulseaudio-utils in WSL: sudo apt install -y pulseaudio-utils",
          variant: "error",
          duration: 6000,
        })
        return
      }

      const source = detectPulseSource(activeCfg, env)
      const ed = getEditor()
      baseText = ed?.plainText ?? ""
      committed = ""
      tentative = ""
      preroll = []
      chunkFrames = []
      leftover = Buffer.alloc(0)
      inSpeech = false
      silentMs = 0
      chunkMs = 0
      partialInFlight = false
      sessionToken += 1
      const token = sessionToken

      const cmd = useParec ? "parec" : "ffmpeg"
      const args = useParec
        ? [
            "--format=s16le",
            `--rate=${SAMPLE_RATE}`,
            "--channels=1",
            "--raw",
            "--latency-msec=50",
            ...(source ? ["-d", source] : []),
          ]
        : [
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "pulse",
            "-i",
            source || "default",
            "-ar",
            String(SAMPLE_RATE),
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
          ]

      const startedAt = Date.now()
      setElapsedSec(0)
      setLastPreview("")
      setRecording(true)
      timer = setInterval(() => {
        setElapsedSec((Date.now() - startedAt) / 1000)
      }, 200)

      const child = spawn(cmd, args, { env, stdio: ["ignore", "pipe", "pipe"] })
      proc = child

      let stderrBuf = ""
      child.stderr?.on("data", (d: Buffer) => {
        stderrBuf = (stderrBuf + d.toString("utf8")).slice(-300)
      })

      child.stdout?.on("data", (data: Buffer) => {
        if (token !== sessionToken || !recording()) return
        const buf = leftover.length > 0 ? Buffer.concat([leftover, data]) : data
        let offset = 0
        while (offset + FRAME_BYTES <= buf.length) {
          processFrame(buf.subarray(offset, offset + FRAME_BYTES), token)
          offset += FRAME_BYTES
        }
        leftover = offset < buf.length ? Buffer.from(buf.subarray(offset)) : Buffer.alloc(0)
      })

      child.on("error", (err) => {
        if (token !== sessionToken) return
        void stopDictation(false)
        context.ui.toast.show({
          title: "Mic capture failed",
          message: err.message,
          variant: "error",
          duration: 5000,
        })
      })

      child.on("exit", (code) => {
        if (token !== sessionToken || !recording()) return
        void stopDictation(false)
        if (code && code !== 0) {
          context.ui.toast.show({
            title: "WSLg mic stopped",
            message: stderrBuf.trim() || `${cmd} exited with code ${code}`,
            variant: "error",
            duration: 6000,
          })
        }
      })

      ed?.focus?.()
    }

    const toggleDictation = () => {
      if (recording()) {
        void stopDictation(true)
      } else {
        void startDictation()
      }
    }

    // Register global hotkey (default Alt+M) and /mic slash command
    const unregApp = context.ui.slot({
      append: "app",
      render: () => {
        context.keymap.layer(() => ({
          mode: "global",
          commands: [
            {
              id: "fury.voice.toggle",
              title: "Toggle voice dictation (Qwen3-ASR)",
              group: "Voice",
              bind: initialCfg.hotkey || "alt+m",
              palette: true,
              slash: {
                name: "mic",
                aliases: ["voice", "dictate"],
              },
              run: () => {
                toggleDictation()
              },
            },
          ],
        }))
        return null
      },
    })

    // Clickable Mic button right in OpenCode's prompt footer (works on Home + Session)
    const unregFooter = context.ui.slot({
      append: "prompt.footer",
      render: () => (
        <box
          flexShrink={0}
          onMouseOver={() => setHovered(true)}
          onMouseOut={() => setHovered(false)}
          onMouseUp={() => toggleDictation()}
        >
          <text
            fg={
              recording()
                ? context.theme.text.error ?? context.theme.text.accent ?? context.theme.text.base
                : hovered()
                  ? context.theme.text.base
                  : context.theme.text.muted
            }
            wrapMode="none"
          >
            <Show
              when={recording()}
              fallback={
                transcribing()
                  ? " · [ … transcribing ]"
                  : ` · [ 🎙 Mic ${initialCfg.hotkey || "alt+m"} ]`
              }
            >
              {` · [ ● Rec ${elapsedSec().toFixed(1)}s${speaking() ? " ♪" : ""} ]`}
            </Show>
          </text>
        </box>
      ),
    })

    // Subtle live listening banner right above the composer while recording
    const unregTop = context.ui.slot({
      append: "session.composer.top",
      render: () => (
        <Show when={recording() || transcribing()}>
          <box flexDirection="row" flexShrink={0}>
            <text
              fg={
                recording()
                  ? context.theme.text.error ?? context.theme.text.base
                  : context.theme.text.muted
              }
              wrapMode="none"
            >
              {recording()
                ? `● Listening (${activeCfg.model}) — speak naturally, click Mic or press ${activeCfg.hotkey || "alt+m"} to finish`
                : "… Finishing transcription"}
            </text>
            <Show when={lastPreview()}>
              <text fg={context.theme.text.muted} wrapMode="none">
                {`  |  ${lastPreview().slice(-48)}`}
              </text>
            </Show>
          </box>
        </Show>
      ),
    })

    return () => {
      clearInterval(focusPoll)
      void stopDictation(false)
      unregTop()
      unregFooter()
      unregApp()
    }
  },
})
