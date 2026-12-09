import type { components } from './schema'
import { ApiError } from './client'

export type LiveSession = components['schemas']['SessionView']
export type LiveRiskResponse = components['schemas']['LiveRiskResponse']
export type CreateSession = components['schemas']['CreateSession']
export type AdvanceSession = components['schemas']['AdvanceSession']
export type NewTaskCommand = components['schemas']['NewTaskCommand']
export type TaskEvent = components['schemas']['TaskEvent']
export type TaskEventResponse = components['schemas']['TaskEventResponse']
export type NewTaskDraft = Omit<NewTaskCommand, 'request_id' | 'expected_revision'>
export type RoadEvent = components['schemas']['RoadEvent']
export type ShipperEvent = components['schemas']['ShipperEvent']
export type ShipperEffect = components['schemas']['ShipperEffect']
export type ShipperEventResponse = components['schemas']['ShipperEventResponse']
export type ShipperCommand = components['schemas']['ShipperCommand']
export type ShipperEventDraft = Omit<ShipperCommand,'request_id'|'expected_revision'>
export type RoadEventResponse = components['schemas']['RoadEventResponse']
export type RoadEventCommand = components['schemas']['RoadBlockCommand'] | components['schemas']['CongestionCommand']
export type RoadEventDraft = Omit<components['schemas']['RoadBlockCommand'], 'request_id' | 'expected_revision'> | Omit<components['schemas']['CongestionCommand'], 'request_id' | 'expected_revision'>

async function request<T>(path: string, method = 'GET', body?: unknown): Promise<T> {
  const timeout = AbortSignal.timeout(30_000)
  try {
    const response = await fetch(`/sandbox/sessions${path}`, { method, signal: timeout,
      ...(body ? { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {}) })
    if (response.status === 204) return undefined as T
    const data = await response.json()
    if (!response.ok) throw new ApiError(response.status, data.detail?.code ?? 'live_request_failed', data.detail?.message ?? 'Yêu cầu Live không hợp lệ')
    return data as T
  } catch (error) {
    if (error instanceof ApiError) throw error
    throw new ApiError(timeout.aborted ? 408 : 0, 'live_connection_uncertain', 'Chưa xác nhận được kết quả. Thử lại sẽ dùng cùng mã yêu cầu để tránh chạy hai lần.')
  }
}
export const sandboxApi = {
  create: (body: CreateSession) => request<LiveSession>('', 'POST', body),
  get: (id: string) => request<LiveSession>(`/${encodeURIComponent(id)}`),
  risk: (id: string) => request<LiveRiskResponse>(`/${encodeURIComponent(id)}/risk`),
  advance: (id: string, body: AdvanceSession) => request<LiveSession>(`/${encodeURIComponent(id)}/advance`, 'POST', body),
  submitEvent: (id: string, body: NewTaskCommand) => request<TaskEventResponse>(`/${encodeURIComponent(id)}/events`, 'POST', body),
  submitRoadEvent: (id: string, body: RoadEventCommand) => request<RoadEventResponse>(`/${encodeURIComponent(id)}/events`, 'POST', body),
  submitShipperEvent: (id: string, body: ShipperCommand) => request<ShipperEventResponse>(`/${encodeURIComponent(id)}/events`, 'POST', body),
  close: (id: string, revision: number, requestId: string) => request<void>(`/${encodeURIComponent(id)}?expected_revision=${revision}&request_id=${encodeURIComponent(requestId)}`, 'DELETE'),
}
