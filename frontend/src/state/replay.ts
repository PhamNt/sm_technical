import { create } from 'zustand'
import type { Algorithm, EventPage, GeoCollection, ReplayJob, Snapshot, LateRiskResponse } from '@/api/client'
export type View = 'replay' | 'comparison' | 'experiments'
export type Selection = { kind: 'shipper' | 'shop' | 'trip' | 'task'; id: string }
  | { kind: 'road'; id: string | null; candidateIds: string[] } | null
type State = {
  view: View; scenarioId: string; algorithm: Algorithm; playhead: number; playing: boolean; speed: number
  job: ReplayJob | null; snapshot: Snapshot | null; routes: GeoCollection | null; events: EventPage['events']; eventTimes: number[]
  error: string | null; busy: boolean; selection: Selection; finalOpen: boolean
  risk: LateRiskResponse | null; riskError: string | null
  setView: (view: View) => void; choose: (id: string, algorithm?: Algorithm) => void; seek: (time: number) => void
  togglePlay: () => void; setSpeed: (speed: number) => void; select: (selection: Selection) => void
}
const cleared = { job: null, snapshot: null, routes: null, events: [], eventTimes: [], error: null, risk: null, riskError: null, busy: false, selection: null, finalOpen: false, playing: false }
export const useReplay = create<State>((set) => ({
  ...cleared, view: 'replay', scenarioId: '', algorithm: 'greedy_fleet_v2', playhead: 0, speed: 30,
  setView: view => set({ view, playing: false, selection: null }),
  choose: (scenarioId, algorithm) => set(state => ({ ...cleared, scenarioId, algorithm: algorithm ?? state.algorithm, playhead: 0 })),
  seek: playhead => set({ playhead, playing: false, risk: null, riskError: null }),
  togglePlay: () => set(state => ({ playing: !state.playing })), setSpeed: speed => set({ speed }), select: selection => set({ selection }),
}))

export type MapSnapshot = Pick<Snapshot, 'tasks' | 'shippers' | 'trips'>
export function selectedEntities(snapshot: MapSnapshot | null, selection: Selection) {
  const task = selection?.kind === 'task' ? snapshot?.tasks.find(t => t.task_id === selection.id) : undefined
  const tripId = selection?.kind === 'trip' ? selection.id : task?.assigned_trip
  const trip = snapshot?.trips.find(t => t.trip_id === tripId)
  return { tripId: trip?.trip_id, shipperId: selection?.kind === 'shipper' ? selection.id : trip?.shipper_id,
    shopId: selection?.kind === 'shop' ? selection.id : task?.shop_id }
}
