import type { components } from './schema'
export type Scenario = components['schemas']['ScenarioInfo']
export type Snapshot = components['schemas']['Snapshot']
export type ReplayJob = components['schemas']['ReplayJob']
export type Comparison = components['schemas']['Comparison']
export type RunResult = components['schemas']['RunResult']
export type Experiments = components['schemas']['Experiments']
export type ExperimentCase = components['schemas']['ExperimentCase']
export type GeoCollection = components['schemas']['GeoCollection']
export type EventPage = components['schemas']['EventPage']
export type EventTimes = components['schemas']['EventTimes']
export type LateRiskResponse = components['schemas']['LateRiskResponse']
export type LateRiskTask = components['schemas']['LateRiskTask']
export type Metrics = components['schemas']['Metrics']
export type Algorithm = components['schemas']['ReplayRequest']['algorithm']
export type Shipper = Snapshot['shippers'][number]
export type Task = Snapshot['tasks'][number]
export type Trip = Snapshot['trips'][number]

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string) { super(message); this.name = 'ApiError' }
}
async function request<T>(path: string, signal?: AbortSignal, body?: unknown): Promise<T> {
  const timeout = AbortSignal.timeout(15_000)
  try {
    const response = await fetch(`/dashboard${path}`, { signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
      ...(body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {}) })
    const data = await response.json()
    if (!response.ok) throw new ApiError(response.status, data.detail?.code ?? 'http_error', data.detail?.message ?? String(data.detail ?? 'Yêu cầu API thất bại'))
    return data as T
  } catch (error) {
    if (timeout.aborted) throw new ApiError(408, 'timeout', 'API phản hồi quá hạn. Hãy kiểm tra backend và thử lại.')
    if (error instanceof ApiError || signal?.aborted) throw error
    throw new ApiError(0, 'network_unavailable', 'Không kết nối được backend. Hãy chạy API tại 127.0.0.1:8000 rồi thử lại.')
  }
}
const id = encodeURIComponent
const at = (value: number) => new Date(value).toISOString()
export const api = {
  contract: () => request<Record<string, unknown>>('/contract'),
  scenarios: () => request<components['schemas']['ScenarioCatalog']>('/scenarios'),
  graph: () => request<GeoCollection>('/graph'),
  locations: () => request<GeoCollection>('/locations'),
  prepare: (scenario: string, algorithm: Algorithm, signal?: AbortSignal) => request<ReplayJob>('/replays', signal, { scenario_id: scenario, algorithm }),
  job: (key: string, signal?: AbortSignal) => request<ReplayJob>(`/replays/${id(key)}`, signal),
  snapshot: (key: string, time: number, signal?: AbortSignal) => request<Snapshot>(`/replays/${id(key)}/snapshot?at=${id(at(time))}`, signal),
  routes: (key: string, time: number, signal?: AbortSignal) => request<GeoCollection>(`/replays/${id(key)}/routes?at=${id(at(time))}`, signal),
  risk: (key: string, time: number, signal?: AbortSignal) => request<LateRiskResponse>(`/replays/${id(key)}/risk?at=${id(at(time))}`, signal),
  events: (key: string, time: number, cursor: number, signal?: AbortSignal) => request<EventPage>(`/replays/${id(key)}/events?until=${id(at(time))}&after_index=${cursor}&limit=500`, signal),
  eventTimes: (key: string, signal?: AbortSignal) => request<EventTimes>(`/replays/${id(key)}/event-times`, signal),
  result: (scenario: string, algorithm: Algorithm, signal?: AbortSignal) => request<RunResult>(`/scenarios/${id(scenario)}/results/${algorithm}`, signal),
  comparison: (scenario: string, signal?: AbortSignal) => request<Comparison>(`/comparisons/${id(scenario)}`, signal),
  experiments: (signal?: AbortSignal) => request<Experiments>('/experiments', signal),
}
let staticPromise: Promise<{ scenarios: Scenario[]; graph: GeoCollection; locations: GeoCollection }> | null = null
export function loadStatic() {
  if (!staticPromise) staticPromise = Promise.all([api.contract(), api.scenarios(), api.graph(), api.locations()])
    .then(([, catalog, graph, locations]) => ({ scenarios: catalog.scenarios, graph, locations }))
    .catch(error => { staticPromise = null; throw error })
  return staticPromise
}
