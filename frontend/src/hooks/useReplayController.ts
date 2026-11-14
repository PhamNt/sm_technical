import { useCallback, useEffect, useRef } from 'react'
import { api, ApiError, type EventPage, type Scenario } from '@/api/client'
import { useReplay } from '@/state/replay'

const wait = (ms: number, signal: AbortSignal) => new Promise<void>((resolve, reject) => {
  const timer = setTimeout(done, ms)
  function done() { signal.removeEventListener('abort', aborted); resolve() }
  function aborted() { clearTimeout(timer); reject(new DOMException('Aborted', 'AbortError')) }
  signal.addEventListener('abort', aborted, { once: true })
  if (signal.aborted) aborted()
})
export function useReplayController(scenario: Scenario | undefined) {
  const scenarioId = useReplay(s => s.scenarioId), algorithm = useReplay(s => s.algorithm)
  const playhead = useReplay(s => s.playhead), playing = useReplay(s => s.playing), job = useReplay(s => s.job)
  const generation = useRef(0), sequence = useRef(0), pending = useRef<AbortController | null>(null), preparing = useRef<AbortController | null>(null)
  const eventCache = useRef<{ run: string; time: number; events: EventPage['events'] }>({ run: '', time: 0, events: [] })
  const readyId = job?.status === 'ready' ? job.replay_id : null
  const invalidateRequest = useCallback(() => { pending.current?.abort(); sequence.current++ }, [])
  const invalidateReplay = useCallback(() => { invalidateRequest(); preparing.current?.abort(); generation.current++ }, [invalidateRequest])

  useEffect(() => {
    generation.current++; sequence.current++; pending.current?.abort(); preparing.current?.abort()
    eventCache.current = { run: '', time: 0, events: [] }
    if (scenario) useReplay.setState({ playhead: Date.parse(scenario.start_time) })
    return invalidateReplay
  }, [scenarioId, algorithm, scenario, invalidateReplay])

  const prepare = useCallback(async () => {
    if (!scenario) return
    preparing.current?.abort(); pending.current?.abort()
    const controller = new AbortController(); preparing.current = controller
    const version = ++generation.current; sequence.current++
    eventCache.current = { run: '', time: 0, events: [] }
    useReplay.setState({ job: null, snapshot: null, routes: null, risk: null, riskError: null, events: [], eventTimes: [], error: null, playing: false, busy: true, selection: null, finalOpen: false, playhead: Date.parse(scenario.start_time) })
    try {
      let next = await api.prepare(scenario.scenario_id, algorithm, controller.signal)
      const deadline = performance.now() + 30_000
      while (version === generation.current && !controller.signal.aborted) {
        useReplay.setState({ job: next })
        if (next.status === 'ready') {
          const index = await api.eventTimes(next.replay_id, controller.signal)
          if (version === generation.current) useReplay.setState({ eventTimes: index.times.map(Date.parse), busy: false })
          return
        }
        if (next.status === 'failed' || next.status === 'evicted') throw new Error(next.error?.message ?? 'Dữ liệu phát lại đã được giải phóng khỏi bộ nhớ đệm. Hãy chuẩn bị lại.')
        if (performance.now() > deadline) throw new Error('Chuẩn bị phát lại quá hạn. Hãy kiểm tra trạng thái hoặc thử lại.')
        await wait(250, controller.signal); next = await api.job(next.replay_id, controller.signal)
      }
    } catch (error) {
      if (!controller.signal.aborted && version === generation.current) useReplay.setState({ error: (error as Error).message, busy: false })
    }
  }, [scenario, algorithm])

  const load = useCallback(async (key: string, time: number) => {
    pending.current?.abort(); const controller = new AbortController(); pending.current = controller
    const request = ++sequence.current, version = generation.current
    useReplay.setState({ busy: true })
    try {
      // Risk errors are local to the alerts panel; existing replay remains usable.
      // Share the debounced cutoff, abort signal and generation/sequence guards.
      const [snapshot, routes, riskResult] = await Promise.all([api.snapshot(key, time, controller.signal), api.routes(key, time, controller.signal),
        api.risk(key, time, controller.signal).then(data => ({ data, error: null })).catch((error: Error) => ({ data: null, error: error.message }))])
      if (request !== sequence.current || version !== generation.current || controller.signal.aborted) return
      let events = eventCache.current.run === key && time >= eventCache.current.time ? eventCache.current.events : []
      let cursor = events.at(-1)?.index ?? -1
      // Only fetch the new prefix at this cutoff. Keep a bounded recent feed;
      // event navigation uses a separate timestamps-only historical index.
      for (;;) {
        const page = await api.events(key, time, cursor, controller.signal)
        events = [...events, ...page.events].slice(-120); cursor = page.next_after_index
        if (!page.has_more) break
      }
      if (request !== sequence.current || version !== generation.current || controller.signal.aborted) return
      eventCache.current = { run: key, time, events }
      useReplay.setState({ snapshot, routes, risk: riskResult.data, riskError: riskResult.error, events, busy: false, error: null })
    } catch (error) {
      if (controller.signal.aborted || request !== sequence.current || version !== generation.current) return
      useReplay.setState({ error: (error as Error).message, busy: false, playing: false })
      if (error instanceof ApiError && [404, 409].includes(error.status)) {
        const status = await api.job(key).catch(() => null)
        if (version === generation.current && useReplay.getState().job?.replay_id === key) {
          useReplay.setState({ job: status ?? { replay_id: key, scenario_id: scenarioId, algorithm, status: 'evicted' }, error: 'Không có dữ liệu phát lại trong bộ nhớ đệm. Hãy chuẩn bị lại.' })
        }
      }
    }
  }, [scenarioId, algorithm])

  useEffect(() => {
    if (!readyId || playing) return
    pending.current?.abort(); sequence.current++
    const timer = setTimeout(() => void load(readyId, playhead), 120)
    return () => { clearTimeout(timer); invalidateRequest() }
  }, [readyId, playhead, playing, load, invalidateRequest])

  useEffect(() => {
    if (!readyId || !playing) return
    let stopped = false
    let timer: ReturnType<typeof setTimeout>
    const tick = async () => {
      await load(readyId, useReplay.getState().playhead)
      if (!stopped) timer = setTimeout(() => void tick(), 500)
    }
    void tick()
    return () => { stopped = true; clearTimeout(timer); invalidateRequest() }
  }, [readyId, playing, load, invalidateRequest])

  useEffect(() => {
    if (!playing || !scenario || !readyId) return
    let previous = performance.now()
    const timer = setInterval(() => {
      const now = performance.now(), state = useReplay.getState(), end = Date.parse(scenario.horizon)
      const next = Math.min(end, state.playhead + (now - previous) * state.speed); previous = now
      useReplay.setState({ playhead: next, playing: next < end })
    }, 100)
    return () => clearInterval(timer)
  }, [playing, readyId, scenario])
  return { prepare }
}
