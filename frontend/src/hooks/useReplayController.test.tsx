import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { api, ApiError, type ReplayJob, type Snapshot, type LateRiskResponse } from '@/api/client'
import { useReplay } from '@/state/replay'
import { deferred, eventPage, geo, job, scenario, snapshot, start, risk } from '@/test/fixtures'
import { useReplayController } from './useReplayController'

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'performance'] })
  useReplay.setState(useReplay.getInitialState(), true)
  useReplay.getState().choose(scenario.scenario_id)
  vi.spyOn(api, 'prepare').mockResolvedValue(job)
  vi.spyOn(api, 'job').mockResolvedValue(job)
  vi.spyOn(api, 'eventTimes').mockResolvedValue({ scope: 'historical_event_navigation', replay_id: job.replay_id, times: [scenario.start_time] })
  vi.spyOn(api, 'snapshot').mockImplementation(async (_, time) => snapshot(time))
  vi.spyOn(api, 'routes').mockResolvedValue(geo)
  vi.spyOn(api, 'events').mockResolvedValue(eventPage)
  vi.spyOn(api, 'risk').mockImplementation(async (_, time) => risk(time))
})
afterEach(() => { vi.useRealTimers(); vi.restoreAllMocks() })
const advance = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms) })

describe('released-only replay controller', () => {
  it('ignores stale risk even when old transport ignores cancellation, and resets on replay change', async () => {
    const old = deferred<LateRiskResponse>()
    vi.mocked(api.risk).mockImplementationOnce(() => old.promise).mockImplementation(async (_, time) => risk(time))
    const { rerender } = renderHook(({ value }) => useReplayController(value), { initialProps: { value: scenario } })
    act(() => { useReplay.setState({ job }) })
    await advance(120)
    act(() => useReplay.getState().seek(start + 3000))
    await advance(120)
    expect(useReplay.getState().risk?.at).toBe(new Date(start + 3000).toISOString())
    await act(async () => { old.resolve(risk(start)); await old.promise })
    expect(useReplay.getState().risk?.at).toBe(new Date(start + 3000).toISOString())
    expect(api.risk).toHaveBeenCalledTimes(2)
    act(() => { useReplay.getState().choose('other'); rerender({ value: { ...scenario, scenario_id: 'other' } }) })
    expect(useReplay.getState().risk).toBeNull()
  })

  it('isolates risk backend errors without breaking replay snapshots', async () => {
    vi.mocked(api.risk).mockRejectedValue(new ApiError(503, 'risk_model_unavailable', 'Risk model unavailable'))
    renderHook(() => useReplayController(scenario))
    act(() => useReplay.setState({ job }))
    await advance(120)
    expect(useReplay.getState().snapshot).not.toBeNull()
    expect(useReplay.getState().error).toBeNull()
    expect(useReplay.getState().risk).toBeNull()
    expect(useReplay.getState().riskError).toBe('Risk model unavailable')
  })
  it('prepares, polls queued/preparing to ready and loads a common cutoff', async () => {
    vi.mocked(api.prepare).mockResolvedValue({ ...job, status: 'queued' })
    vi.mocked(api.job).mockResolvedValueOnce({ ...job, status: 'preparing' }).mockResolvedValueOnce(job)
    const { result } = renderHook(() => useReplayController(scenario))
    let preparation!: Promise<void>
    act(() => { preparation = result.current.prepare() })
    await advance(500)
    await act(async () => { await preparation })
    await advance(120)
    expect(api.job).toHaveBeenCalledTimes(2)
    expect(useReplay.getState().snapshot?.at).toBe(scenario.start_time)
    expect(api.routes).toHaveBeenCalledWith(job.replay_id, start, expect.any(AbortSignal))
    expect(useReplay.getState().eventTimes).toEqual([start])
  })

  it.each(['failed', 'evicted'] as const)('reports preparation %s without starting playback', async status => {
    vi.mocked(api.prepare).mockResolvedValue({ ...job, status, error: { message: 'Unavailable fixture' } })
    const { result } = renderHook(() => useReplayController(scenario))
    await act(async () => { await result.current.prepare() })
    expect(useReplay.getState().error).toBe('Unavailable fixture')
    expect(useReplay.getState().playing).toBe(false)
    expect(api.snapshot).not.toHaveBeenCalled()
  })

  it('ignores late scrub responses even when a transport ignores abort', async () => {
    const slow = deferred<Snapshot>()
    vi.mocked(api.snapshot).mockImplementationOnce(() => slow.promise).mockImplementation(async (_, time) => snapshot(time))
    renderHook(() => useReplayController(scenario))
    act(() => { useReplay.setState({ job }) })
    await advance(120)
    act(() => { useReplay.getState().seek(start + 60_000) })
    await advance(120)
    expect(useReplay.getState().snapshot?.at).toBe(new Date(start + 60_000).toISOString())
    await act(async () => { slow.resolve(snapshot(start)); await slow.promise })
    expect(useReplay.getState().snapshot?.at).toBe(new Date(start + 60_000).toISOString())
    expect(api.events).toHaveBeenCalledTimes(1)
  })

  it('discards preparation from a previous scenario', async () => {
    const old = deferred<ReplayJob>()
    vi.mocked(api.prepare).mockReturnValueOnce(old.promise)
    const { result, rerender } = renderHook(({ value }) => useReplayController(value), { initialProps: { value: scenario } })
    let preparation!: Promise<void>
    act(() => { preparation = result.current.prepare() })
    const other = { ...scenario, scenario_id: 'other' }
    act(() => { useReplay.getState().choose('other'); rerender({ value: other }) })
    await act(async () => { old.resolve(job); await preparation })
    expect(useReplay.getState().job).toBeNull()
    expect(api.eventTimes).not.toHaveBeenCalled()
  })

  it('debounces scrub, pauses, and clears timers on unmount', async () => {
    const { unmount } = renderHook(() => useReplayController(scenario))
    act(() => { useReplay.setState({ job }) })
    await advance(120)
    act(() => { useReplay.getState().seek(start + 1000); useReplay.getState().seek(start + 2000); useReplay.getState().seek(start + 3000) })
    await advance(120)
    expect(api.snapshot).toHaveBeenCalledTimes(2)
    act(() => { useReplay.setState({ speed: 30, playing: true }) })
    await advance(1000)
    expect(useReplay.getState().playhead).toBe(start + 33_000)
    act(() => { useReplay.getState().togglePlay() })
    const paused = useReplay.getState().playhead
    await advance(1000)
    expect(useReplay.getState().playhead).toBe(paused)
    unmount()
    expect(vi.getTimerCount()).toBe(0)
    const calls = vi.mocked(api.snapshot).mock.calls.length
    await advance(2000)
    expect(api.snapshot).toHaveBeenCalledTimes(calls)
  })

  it('stops precisely at horizon', async () => {
    renderHook(() => useReplayController(scenario))
    act(() => { useReplay.setState({ job, playhead: Date.parse(scenario.horizon) - 1000, speed: 30, playing: true }) })
    await advance(200)
    expect(useReplay.getState().playhead).toBe(Date.parse(scenario.horizon))
    expect(useReplay.getState().playing).toBe(false)
  })

  it('uses event cursors forward and resets the prefix when seeking backwards', async () => {
    vi.mocked(api.events).mockResolvedValue({ ...eventPage, next_after_index: 4, events: [{ index: 4, event: 'PICKUP_COMPLETED', time: scenario.start_time, elapsed_seconds: 0, details: {} }] })
    renderHook(() => useReplayController(scenario))
    act(() => { useReplay.setState({ job }) })
    await advance(120)
    act(() => { useReplay.getState().seek(start + 1000) })
    await advance(120)
    expect(api.events).toHaveBeenLastCalledWith(job.replay_id, start + 1000, 4, expect.any(AbortSignal))
    act(() => { useReplay.getState().seek(start) })
    await advance(120)
    expect(api.events).toHaveBeenLastCalledWith(job.replay_id, start, -1, expect.any(AbortSignal))
  })

  it('shows a cache miss and permits prepare again', async () => {
    vi.mocked(api.snapshot).mockRejectedValue(new ApiError(409, 'replay_unavailable', 'Evicted'))
    vi.mocked(api.job).mockResolvedValue({ ...job, status: 'evicted' })
    renderHook(() => useReplayController(scenario))
    act(() => { useReplay.setState({ job }) })
    await advance(120)
    expect(useReplay.getState().job?.status).toBe('evicted')
    expect(useReplay.getState().error).toMatch(/Hãy chuẩn bị lại/)
  })

  it('reports snapshot errors and stops playback', async () => {
    vi.mocked(api.snapshot).mockRejectedValue(new Error('Backend offline'))
    renderHook(() => useReplayController(scenario))
    act(() => { useReplay.setState({ job, playing: true }) })
    await advance(120)
    expect(useReplay.getState().error).toBe('Backend offline')
    expect(useReplay.getState().playing).toBe(false)
  })
})
