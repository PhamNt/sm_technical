import { useCallback, useEffect, useRef, useState } from 'react'
import type { Algorithm } from '@/api/client'
import { ApiError } from '@/api/client'
import { sandboxErrorLabel } from '@/lib/sandboxLabels'
import { sandboxApi, type AdvanceSession, type CreateSession, type LiveSession, type NewTaskCommand, type NewTaskDraft, type RoadEventCommand, type RoadEventDraft, type ShipperCommand, type ShipperEventDraft } from '@/api/sandbox'

const ownershipKey = 'smartlogistics.live-session'
type Ownership = { id: string } | { create: CreateSession }
function readOwnership(): Ownership | null {
  try {
    const value = JSON.parse(sessionStorage.getItem(ownershipKey) ?? 'null')
    if (typeof value?.id === 'string') return { id: value.id }
    if (value?.create && typeof value.create.request_id === 'string'
      && ['load_30', 'load_60', 'load_100'].includes(value.create.scenario_id)
      && ['greedy_fleet_v2', 'alns_online_v1'].includes(value.create.algorithm)) return { create: value.create }
  } catch { /* Storage may be disabled. */ }
  return null
}
function remember(ownership: Ownership | null) {
  try {
    if (ownership) sessionStorage.setItem(ownershipKey, JSON.stringify(ownership))
    else sessionStorage.removeItem(ownershipKey)
  } catch { /* Live still works without browser storage. */ }
}
function forgetSession(id: string) {
  const ownership = readOwnership()
  if (ownership && 'id' in ownership && ownership.id === id) remember(null)
}

async function closeDetached(session: LiveSession) {
  try {
    const latest = await sandboxApi.get(session.id)
    await sandboxApi.close(latest.id, latest.revision, crypto.randomUUID())
    forgetSession(session.id)
  } catch { /* Idle expiry reclaims a session if the network is unavailable. */ }
}

export function useLiveSession() {
  const [session, setSession] = useState<LiveSession | null>(null), [busy, setBusy] = useState(false)
  const [playing, setPlaying] = useState(false), [error, setError] = useState(''), [uncertain, setUncertain] = useState(false)
  const mounted = useRef(false), current = useRef<LiveSession | null>(null), inFlight = useRef(false)
  const pendingCreate = useRef<CreateSession | null>(null), pendingAdvance = useRef<AdvanceSession | null>(null)
  const pendingEvent = useRef<NewTaskCommand | null>(null)
  const pendingRoad = useRef<RoadEventCommand | null>(null)
  const pendingShipper = useRef<ShipperCommand | null>(null)
  const pendingDelete = useRef<{ id: string; revision: number; requestId: string } | null>(null)
  useEffect(() => {
    mounted.current = true
    return () => { mounted.current = false; if (current.current && !inFlight.current) void closeDetached(current.current) }
  }, [])
  const accept = useCallback((next: LiveSession) => {
    current.current = next
    if (!mounted.current) { void closeDetached(next); return }
    remember({ id: next.id })
    setSession(next); setError(''); setUncertain(false)
    if (next.status !== 'active') setPlaying(false)
  }, [])
  const fail = useCallback((e: unknown) => {
    if (!mounted.current) return
    setError(e instanceof ApiError && e.code === 'session_limit'
      ? 'Đã đủ 2 phiên Live trên máy chủ. Hãy đóng một phiên trong tab đang mở. Nếu các tab cũ đã mất, khởi động lại backend để xóa các phiên còn lưu trong RAM.'
      : sandboxErrorLabel((e as Error).message)); setPlaying(false)
    setUncertain(e instanceof ApiError && [0, 408].includes(e.status))
  }, [])
  const create = useCallback(async (scenario: CreateSession['scenario_id'], algorithm: Algorithm, playOnSuccess = false) => {
    if (inFlight.current || current.current) return
    inFlight.current = true; setBusy(true); setError('')
    try {
      const ownership = readOwnership()
      let next: LiveSession | null = null
      if (ownership && 'id' in ownership) {
        try { next = await sandboxApi.get(ownership.id) }
        catch (e) {
          if (!(e instanceof ApiError) || ![404, 410].includes(e.status)) throw e
          remember(null)
        }
      }
      if (!next) {
        const recoveringCreation = !!pendingCreate.current || !!(ownership && 'create' in ownership)
        const body = pendingCreate.current ?? (ownership && 'create' in ownership ? ownership.create : null)
          ?? { scenario_id: scenario, algorithm, request_id: crypto.randomUUID() }
        pendingCreate.current = body
        remember({ create: body })
        next = await sandboxApi.create(body)
        // An idempotent create retry returns its original snapshot; refresh before resuming.
        remember({ id: next.id })
        if (recoveringCreation) next = await sandboxApi.get(next.id)
      }
      pendingCreate.current = null; accept(next)
      if (mounted.current && playOnSuccess && next.status === 'active') setPlaying(true)
    }
    catch (e) {
      if (e instanceof ApiError && ![0, 408].includes(e.status)) {
        pendingCreate.current = null
        const ownership = readOwnership()
        if (ownership && 'create' in ownership) remember(null)
      }
      fail(e)
    }
    finally { inFlight.current = false; if (mounted.current) setBusy(false) }
  }, [accept, fail])
  const advance = useCallback(async (seconds = 60) => {
    const live = current.current
    if (inFlight.current || !live || live.status !== 'active' || pendingEvent.current || pendingRoad.current || pendingShipper.current || pendingDelete.current) return
    inFlight.current = true; setBusy(true); setError('')
    const body = pendingAdvance.current ?? { seconds, expected_revision: live.revision, request_id: crypto.randomUUID() }
    pendingAdvance.current = body
    try { const next = await sandboxApi.advance(live.id, body); pendingAdvance.current = null; accept(next) }
    catch (e) {
      if (e instanceof ApiError && ![0, 408].includes(e.status)) {
        pendingAdvance.current = null
        try { accept(await sandboxApi.get(live.id)) } catch { /* Keep the last acknowledged snapshot visible. */ }
      }
      fail(e)
    } finally { inFlight.current = false; if (mounted.current) setBusy(false) }
  }, [accept, fail])
  const submitTask = useCallback(async (draft?: NewTaskDraft) => {
    const live = current.current
    if (inFlight.current || !live || live.status !== 'active' || pendingAdvance.current || pendingRoad.current || pendingShipper.current || pendingDelete.current || (!draft && !pendingEvent.current)) return null
    inFlight.current = true; setBusy(true); setPlaying(false); setError('')
    const body = pendingEvent.current ?? { ...draft!, expected_revision: live.revision, request_id: crypto.randomUUID() }
    pendingEvent.current = body
    try {
      const result = await sandboxApi.submitEvent(live.id, body)
      pendingEvent.current = null; accept(result.session)
      return result.event
    } catch (e) {
      if (e instanceof ApiError && ![0, 408].includes(e.status)) {
        pendingEvent.current = null
        if (e.status === 409) {
          try { accept(await sandboxApi.get(live.id)) } catch { /* Retain the last acknowledged state. */ }
        }
      }
      fail(e)
      return null
    } finally { inFlight.current = false; if (mounted.current) setBusy(false) }
  }, [accept, fail])
  const submitRoad = useCallback(async (draft?: RoadEventDraft) => {
    const live = current.current
    if (inFlight.current || !live || live.status !== 'active' || pendingAdvance.current || pendingEvent.current || pendingShipper.current || pendingDelete.current || (!draft && !pendingRoad.current)) return null
    inFlight.current = true; setBusy(true); setPlaying(false); setError('')
    const body = pendingRoad.current ?? { ...draft!, expected_revision: live.revision, request_id: crypto.randomUUID() }
    pendingRoad.current = body
    try {
      const response = await sandboxApi.submitRoadEvent(live.id,body)
      pendingRoad.current = null; accept(response.session)
      return response.event
    } catch (e) {
      if (e instanceof ApiError && ![0,408].includes(e.status)) {
        pendingRoad.current = null
        if (e.status === 409) { try { accept(await sandboxApi.get(live.id)) } catch { /* Keep acknowledged state. */ } }
      }
      fail(e); return null
    } finally { inFlight.current = false; if (mounted.current) setBusy(false) }
  }, [accept,fail])
  const submitShipper = useCallback(async (draft?: ShipperEventDraft) => {
    const live = current.current
    if (inFlight.current || !live || live.status !== 'active' || pendingAdvance.current || pendingEvent.current || pendingRoad.current || pendingDelete.current || (!draft && !pendingShipper.current)) return null
    inFlight.current = true; setBusy(true); setPlaying(false); setError('')
    const body = pendingShipper.current ?? { ...draft!, expected_revision: live.revision, request_id: crypto.randomUUID() }
    pendingShipper.current = body
    try {
      const response = await sandboxApi.submitShipperEvent(live.id,body)
      pendingShipper.current = null; accept(response.session)
      return response.event
    } catch (e) {
      if (e instanceof ApiError && ![0,408].includes(e.status)) {
        pendingShipper.current = null
        if (e.status===409) { try { accept(await sandboxApi.get(live.id)) } catch { /* Keep acknowledged state. */ } }
      }
      fail(e); return null
    } finally { inFlight.current = false; if (mounted.current) setBusy(false) }
  }, [accept,fail])
  const close = useCallback(async () => {
    const live = current.current
    if (inFlight.current || !live) return
    inFlight.current = true; setBusy(true); setPlaying(false); setError('')
    try {
      if (!pendingDelete.current) {
        const latest = await sandboxApi.get(live.id)
        pendingDelete.current = { id: live.id, revision: latest.revision, requestId: crypto.randomUUID() }
      }
      const command = pendingDelete.current
      await sandboxApi.close(command.id, command.revision, command.requestId)
      forgetSession(live.id)
      current.current = null; pendingDelete.current = null; pendingAdvance.current = null; pendingEvent.current = null; pendingRoad.current = null; pendingShipper.current = null
      if (mounted.current) { setSession(null); setUncertain(false) }
    } catch (e) {
      if (e instanceof ApiError && [404, 410].includes(e.status)) {
        forgetSession(live.id)
        current.current = null; pendingDelete.current = null; pendingAdvance.current = null; pendingEvent.current = null; pendingRoad.current = null; pendingShipper.current = null
        if (mounted.current) { setSession(null); setUncertain(false) }
      } else { if (e instanceof ApiError && ![0, 408].includes(e.status)) pendingDelete.current = null; fail(e) }
    } finally { inFlight.current = false; if (mounted.current) setBusy(false) }
  }, [fail])
  useEffect(() => {
    if (!playing || busy || !session || session.status !== 'active') return
    // 20 seconds keeps a full nine-hour scenario plus all bounded authoring
    // events within the existing 2048-command session budget.
    const timer = setTimeout(() => void advance(20), 250)
    return () => clearTimeout(timer)
  }, [playing, busy, session, advance])
  return { session, busy, playing, error, uncertain, create, advance, close, submitTask, submitRoad, submitShipper, setPlaying,
    pendingAction: pendingDelete.current ? 'close' : pendingShipper.current ? 'shipper' : pendingRoad.current ? 'road' : pendingEvent.current ? 'event' : pendingAdvance.current ? 'advance' : pendingCreate.current ? 'create' : null }
}
