import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { ApiError } from '@/api/client'
import { sandboxApi, type LiveSession } from '@/api/sandbox'
import { deferred } from '@/test/fixtures'
import { liveSession, taskEventResponse, roadEventResponse, shipperEventResponse } from '@/test/live'
import { useReplay } from '@/state/replay'
import { useLiveSession } from './useLiveSession'

beforeEach(() => {
  useReplay.setState(useReplay.getInitialState(), true)
  vi.spyOn(sandboxApi, 'create').mockResolvedValue(liveSession())
  vi.spyOn(sandboxApi, 'get').mockResolvedValue(liveSession(1))
  vi.spyOn(sandboxApi, 'advance').mockResolvedValue(liveSession(1))
  vi.spyOn(sandboxApi, 'close').mockResolvedValue(undefined)
  vi.spyOn(sandboxApi, 'submitEvent').mockResolvedValue(taskEventResponse())
  vi.spyOn(sandboxApi, 'submitRoadEvent').mockResolvedValue(roadEventResponse())
  vi.spyOn(sandboxApi, 'submitShipperEvent').mockResolvedValue(shipperEventResponse())
})
afterEach(async () => { cleanup(); await Promise.resolve(); await Promise.resolve(); vi.useRealTimers(); vi.restoreAllMocks() })

it('keeps live state outside Replay and never advances from elapsed wall time while paused', async () => {
  vi.useFakeTimers()
  useReplay.setState({ playhead: 1234, selection: { kind: 'shop', id: 'old-shop' } })
  const { result } = renderHook(useLiveSession)
  await act(async () => { await result.current.create('load_30', 'greedy_fleet_v2') })
  await act(async () => { await vi.advanceTimersByTimeAsync(10000) })
  expect(sandboxApi.advance).not.toHaveBeenCalled()
  expect(result.current.session?.snapshot.elapsed_simulation_seconds).toBe(0)
  expect(useReplay.getState()).toMatchObject({ playhead: 1234, selection: { kind: 'shop', id: 'old-shop' }, snapshot: null })
})

it('resumes the session owned by this tab after reload without allocating another session', async () => {
  sessionStorage.setItem('smartlogistics.live-session', JSON.stringify({ id: 'live-1' }))
  vi.mocked(sandboxApi.get).mockResolvedValue(liveSession(7))
  const { result } = renderHook(useLiveSession)
  await act(async () => { await result.current.create('load_100', 'alns_online_v1', true) })
  expect(sandboxApi.create).not.toHaveBeenCalled()
  expect(result.current.session?.revision).toBe(7)
  expect(result.current.playing).toBe(true)
  await act(async () => { await result.current.close() })
  expect(sessionStorage.getItem('smartlogistics.live-session')).toBeNull()
})

it('creates a replacement only when the stored session has expired', async () => {
  sessionStorage.setItem('smartlogistics.live-session', JSON.stringify({ id: 'expired' }))
  vi.mocked(sandboxApi.get).mockRejectedValue(new ApiError(404, 'session_not_found', 'Expired'))
  const { result } = renderHook(useLiveSession)
  await act(async () => { await result.current.create('load_30', 'greedy_fleet_v2') })
  expect(sandboxApi.create).toHaveBeenCalledOnce()
  expect(result.current.session?.id).toBe('live-1')
})

it('keeps ownership on connection failure instead of creating an orphan session', async () => {
  sessionStorage.setItem('smartlogistics.live-session', JSON.stringify({ id: 'live-1' }))
  vi.mocked(sandboxApi.get).mockRejectedValue(new ApiError(0, 'network', 'Uncertain'))
  const { result } = renderHook(useLiveSession)
  await act(async () => { await result.current.create('load_30', 'greedy_fleet_v2', true) })
  expect(sandboxApi.create).not.toHaveBeenCalled()
  expect(result.current.playing).toBe(false)
  expect(JSON.parse(sessionStorage.getItem('smartlogistics.live-session')!)).toEqual({ id: 'live-1' })
})

it('recovers a creation interrupted by reload with the original key and latest snapshot', async () => {
  const command = { scenario_id: 'load_30', algorithm: 'greedy_fleet_v2', request_id: 'original-key' }
  sessionStorage.setItem('smartlogistics.live-session', JSON.stringify({ create: command }))
  vi.mocked(sandboxApi.get).mockResolvedValue(liveSession(9))
  const { result } = renderHook(useLiveSession)
  await act(async () => { await result.current.create('load_100', 'alns_online_v1') })
  expect(sandboxApi.create).toHaveBeenCalledWith(command)
  expect(result.current.session?.revision).toBe(9)
})

it('explains session capacity without closing sessions owned by other tabs', async () => {
  vi.mocked(sandboxApi.create).mockRejectedValue(new ApiError(429, 'session_limit', 'At most two live sessions; close one first'))
  const { result } = renderHook(useLiveSession)
  await act(async () => { await result.current.create('load_30', 'greedy_fleet_v2', true) })
  expect(result.current.error).toContain('Đã đủ 2 phiên Live')
  expect(result.current.playing).toBe(false)
  expect(sandboxApi.close).not.toHaveBeenCalled()
  expect(sessionStorage.getItem('smartlogistics.live-session')).toBeNull()
})

it('serializes calls and uses acknowledged revision and a bounded simulation step', async () => {
  const pending = deferred<LiveSession>()
  vi.mocked(sandboxApi.advance).mockReturnValue(pending.promise)
  const { result } = renderHook(useLiveSession)
  await act(async () => { await result.current.create('load_30', 'greedy_fleet_v2') })
  let first!: Promise<void>
  act(() => { first = result.current.advance(60); void result.current.advance(60) })
  expect(sandboxApi.advance).toHaveBeenCalledTimes(1)
  expect(sandboxApi.advance).toHaveBeenCalledWith('live-1', { seconds: 60, expected_revision: 0, request_id: expect.any(String) })
  await act(async () => { pending.resolve(liveSession(1)); await first })
  expect(result.current.session?.revision).toBe(1)
})

it('applies autoplay backpressure and pauses while a server step is still running', async () => {
  vi.useFakeTimers()
  const pending = deferred<LiveSession>()
  vi.mocked(sandboxApi.advance).mockReturnValue(pending.promise)
  const { result } = renderHook(useLiveSession)
  await act(async () => { await result.current.create('load_30', 'greedy_fleet_v2') })
  act(() => result.current.setPlaying(true))
  await act(async () => { await vi.advanceTimersByTimeAsync(250) })
  expect(result.current.busy).toBe(true)
  expect(sandboxApi.advance).toHaveBeenCalledWith('live-1',expect.objectContaining({seconds:20}))
  await act(async () => { await vi.advanceTimersByTimeAsync(10000) })
  expect(sandboxApi.advance).toHaveBeenCalledTimes(1)
  act(() => result.current.setPlaying(false))
  await act(async () => { pending.resolve(liveSession(1)); await pending.promise })
  await act(async () => { await vi.advanceTimersByTimeAsync(10000) })
  expect(sandboxApi.advance).toHaveBeenCalledTimes(1)
  expect(result.current.session?.snapshot.elapsed_simulation_seconds).toBe(60)
})

it('retries an uncertain advance with the identical request ID, revision and duration', async () => {
  vi.mocked(sandboxApi.advance).mockRejectedValueOnce(new ApiError(408, 'timeout', 'Uncertain')).mockResolvedValue(liveSession(1))
  const { result } = renderHook(useLiveSession)
  await act(async () => { await result.current.create('load_30', 'greedy_fleet_v2') })
  await act(async () => { await result.current.advance(60) })
  expect(result.current.uncertain).toBe(true)
  expect(result.current.session?.revision).toBe(0)
  await act(async () => { await result.current.advance(300) })
  expect(vi.mocked(sandboxApi.advance).mock.calls[1]).toEqual(vi.mocked(sandboxApi.advance).mock.calls[0])
  expect(result.current.session?.revision).toBe(1)
  expect(result.current.uncertain).toBe(false)
})

it('retries uncertain creation without allocating a different session command', async () => {
  vi.mocked(sandboxApi.create).mockRejectedValueOnce(new ApiError(0, 'network', 'Uncertain')).mockResolvedValue(liveSession())
  const { result } = renderHook(useLiveSession)
  await act(async () => { await result.current.create('load_30', 'greedy_fleet_v2') })
  await act(async () => { await result.current.create('load_100', 'alns_online_v1') })
  expect(vi.mocked(sandboxApi.create).mock.calls[1]).toEqual(vi.mocked(sandboxApi.create).mock.calls[0])
  expect(result.current.session?.scenario_id).toBe('load_30')
})

it('resynchronizes stale revisions and stops playback instead of resubmitting a changed command', async () => {
  vi.mocked(sandboxApi.advance).mockRejectedValue(new ApiError(409, 'revision_conflict', 'Refresh'))
  vi.mocked(sandboxApi.get).mockResolvedValue(liveSession(3))
  const { result } = renderHook(useLiveSession)
  await act(async () => { await result.current.create('load_30', 'greedy_fleet_v2') })
  act(() => result.current.setPlaying(true))
  await act(async () => { await result.current.advance(60) })
  expect(result.current.session?.revision).toBe(3)
  expect(result.current.playing).toBe(false)
  expect(sandboxApi.advance).toHaveBeenCalledTimes(1)
})

it('closes using the current server revision and preserves delete idempotency after a lost response', async () => {
  vi.mocked(sandboxApi.close).mockRejectedValueOnce(new ApiError(0, 'network', 'Uncertain')).mockResolvedValue(undefined)
  const { result } = renderHook(useLiveSession)
  await act(async () => { await result.current.create('load_30', 'greedy_fleet_v2') })
  await act(async () => { await result.current.close() })
  expect(result.current.pendingAction).toBe('close')
  await act(async () => { await result.current.close() })
  expect(vi.mocked(sandboxApi.close).mock.calls[1]).toEqual(vi.mocked(sandboxApi.close).mock.calls[0])
  expect(sandboxApi.get).toHaveBeenCalledTimes(1)
  expect(result.current.session).toBeNull()
})

it('reclaims a session whose creation finishes after leaving Live mode', async () => {
  const pending = deferred<LiveSession>()
  vi.mocked(sandboxApi.create).mockReturnValue(pending.promise)
  const { result, unmount } = renderHook(useLiveSession)
  let creating!: Promise<void>
  act(() => { creating = result.current.create('load_30', 'greedy_fleet_v2') })
  unmount()
  await act(async () => { pending.resolve(liveSession()); await creating; await Promise.resolve() })
  expect(sandboxApi.close).toHaveBeenCalledWith('live-1', 1, expect.any(String))
})

it('submits NEW_TASK with revision and preserves the exact command after an uncertain response', async () => {
  vi.mocked(sandboxApi.submitEvent).mockRejectedValueOnce(new ApiError(408,'timeout','Uncertain')).mockResolvedValue(taskEventResponse())
  const { result } = renderHook(useLiveSession)
  await act(async () => { await result.current.create('load_30','greedy_fleet_v2') })
  const draft = { type: 'NEW_TASK' as const, shop_id: 'shop_01', quantity: 2, ready_delay_seconds: 0, deadline_offset_seconds: 1800, scheduled_at: null }
  await act(async () => { await result.current.submitTask(draft) })
  expect(result.current.pendingAction).toBe('event')
  expect(result.current.session?.revision).toBe(0)
  await act(async () => { await result.current.advance(60) })
  expect(sandboxApi.advance).not.toHaveBeenCalled()
  await act(async () => { await result.current.submitTask({ ...draft, shop_id: 'shop_02', quantity: 9 }) })
  expect(vi.mocked(sandboxApi.submitEvent).mock.calls[1]).toEqual(vi.mocked(sandboxApi.submitEvent).mock.calls[0])
  expect(sandboxApi.submitEvent).toHaveBeenCalledWith('live-1', { ...draft, request_id: expect.any(String), expected_revision: 0 })
  expect(result.current.session?.snapshot.tasks[0].task_id).toBe('live_task_0001')
  expect(result.current.uncertain).toBe(false)
})

it('keeps scheduled authoring metadata separate from released Engine tasks', async () => {
  vi.mocked(sandboxApi.submitEvent).mockResolvedValue(taskEventResponse('scheduled'))
  const { result } = renderHook(useLiveSession)
  await act(async () => { await result.current.create('load_30','alns_online_v1') })
  await act(async () => { await result.current.submitTask({ type: 'NEW_TASK', shop_id: 'shop_01', quantity: 2, ready_delay_seconds: 0, deadline_offset_seconds: 1800, scheduled_at: '2019-03-04T13:05:00Z' }) })
  expect(result.current.session?.event_schedule).toHaveLength(1)
  expect(result.current.session?.snapshot.tasks).toHaveLength(0)
  expect(result.current.session?.snapshot.metrics.released_tasks).toBe(0)
})

it('retains the last Engine snapshot after rejected NEW_TASK without inventing tasks', async () => {
  vi.mocked(sandboxApi.submitEvent).mockRejectedValue(new ApiError(422,'invalid_new_task','Bad deadline'))
  const { result } = renderHook(useLiveSession)
  await act(async () => { await result.current.create('load_30','greedy_fleet_v2') })
  await act(async () => { await result.current.submitTask({ type: 'NEW_TASK', shop_id: 'shop_01', quantity: 2, ready_delay_seconds: 0, deadline_offset_seconds: 1800 }) })
  expect(result.current.session?.revision).toBe(0)
  expect(result.current.session?.snapshot.tasks).toHaveLength(0)
  expect(result.current.error).toBe('Bad deadline')
  expect(result.current.uncertain).toBe(false)
  expect(sandboxApi.get).not.toHaveBeenCalled()
})

it('retains the road command, revision and idempotency key after lost response',async()=>{
  vi.mocked(sandboxApi.submitRoadEvent).mockRejectedValueOnce(new ApiError(0,'network','uncertain')).mockResolvedValue(roadEventResponse())
  const {result}=renderHook(useLiveSession)
  await act(async()=>{await result.current.create('load_30','greedy_fleet_v2')})
  await act(async()=>{await result.current.submitRoad({type:'ROAD_BLOCK',edge_id:'10:20:0',duration_seconds:300,scheduled_at:null})})
  expect(result.current.pendingAction).toBe('road')
  await act(async()=>{await result.current.advance(60);await result.current.submitTask({type:'NEW_TASK',shop_id:'a',quantity:1,ready_delay_seconds:0,deadline_offset_seconds:100})})
  expect(sandboxApi.advance).not.toHaveBeenCalled();expect(sandboxApi.submitEvent).not.toHaveBeenCalled()
  await act(async()=>{await result.current.submitRoad({type:'ROAD_BLOCK',edge_id:'20:10:0',duration_seconds:60})})
  expect(vi.mocked(sandboxApi.submitRoadEvent).mock.calls[1]).toEqual(vi.mocked(sandboxApi.submitRoadEvent).mock.calls[0])
  expect(result.current.session?.road_overlay.edges[0].edge_id).toBe('10:20:0')
})

it('retries a shipper outage exactly and blocks other commands while its response is unknown',async()=>{
  vi.mocked(sandboxApi.submitShipperEvent).mockRejectedValueOnce(new ApiError(0,'network','unknown')).mockResolvedValue(shipperEventResponse())
  const {result}=renderHook(useLiveSession)
  await act(async()=>{await result.current.create('load_30','greedy_fleet_v2')})
  await act(async()=>{await result.current.submitShipper({type:'SHIPPER_BREAKDOWN',shipper_id:'s1',duration_seconds:300,scheduled_at:null})})
  expect(result.current.pendingAction).toBe('shipper')
  await act(async()=>{
    await result.current.advance(60)
    await result.current.submitRoad({type:'ROAD_BLOCK',edge_id:'1:2:0',duration_seconds:60})
    await result.current.submitTask({type:'NEW_TASK',shop_id:'a',quantity:1,ready_delay_seconds:0,deadline_offset_seconds:100})
  })
  expect(sandboxApi.advance).not.toHaveBeenCalled();expect(sandboxApi.submitRoadEvent).not.toHaveBeenCalled();expect(sandboxApi.submitEvent).not.toHaveBeenCalled()
  await act(async()=>{await result.current.submitShipper({type:'SHIPPER_UNAVAILABLE',shipper_id:'s2',duration_seconds:60})})
  expect(vi.mocked(sandboxApi.submitShipperEvent).mock.calls[1]).toEqual(vi.mocked(sandboxApi.submitShipperEvent).mock.calls[0])
  expect(result.current.session?.shipper_overlay.shippers[0].phase).toBe('stopped')
})

it('retains the acknowledged Engine snapshot after a rejected shipper command',async()=>{
  vi.mocked(sandboxApi.submitShipperEvent).mockRejectedValue(new ApiError(422,'invalid_shipper_event','Unknown shipper'))
  const {result}=renderHook(useLiveSession)
  await act(async()=>{await result.current.create('load_30','greedy_fleet_v2')})
  await act(async()=>{await result.current.submitShipper({type:'SHIPPER_BREAKDOWN',shipper_id:'wrong',duration_seconds:60})})
  expect(result.current.session?.revision).toBe(0)
  expect(result.current.session?.shipper_overlay.shippers).toHaveLength(0)
  expect(result.current.uncertain).toBe(false)
  expect(result.current.error).toBe('Unknown shipper')
})
