import { afterEach, expect, it, vi } from 'vitest'
import { api, ApiError, loadStatic } from './client'
import { geo, job, scenario } from '@/test/fixtures'

afterEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals() })
it('sends the validated prepare request and encodes replay cutoff', async () => {
  const fetch = vi.fn().mockResolvedValue({ ok: true, json: async () => job })
  vi.stubGlobal('fetch', fetch)
  expect(await api.prepare(scenario.scenario_id, job.algorithm)).toEqual(job)
  expect(fetch.mock.calls[0][0]).toBe('/dashboard/replays')
  expect(JSON.parse(fetch.mock.calls[0][1].body)).toEqual({ scenario_id: scenario.scenario_id, algorithm: job.algorithm })
  await api.snapshot('some/key', Date.parse(scenario.start_time))
  expect(fetch.mock.calls[1][0]).toContain('some%2Fkey/snapshot?at=2019-03-04T13%3A00%3A00.000Z')
  await api.risk('some/key', Date.parse(scenario.start_time))
  expect(fetch.mock.calls[2][0]).toContain('some%2Fkey/risk?at=2019-03-04T13%3A00%3A00.000Z')
})

it('preserves backend error code and message', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, status: 422, json: async () => ({ detail: { code: 'invalid_scenario', message: 'Unknown scenario' } }) }))
  await expect(api.prepare('wrong', job.algorithm)).rejects.toMatchObject({ status: 422, code: 'invalid_scenario', message: 'Unknown scenario' })
})

it('explains network unavailability', async () => {
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('fetch failed')))
  await expect(api.graph()).rejects.toBeInstanceOf(ApiError)
  await expect(api.graph()).rejects.toMatchObject({ code: 'network_unavailable' })
})

it('distinguishes timeout from network failure', async () => {
  const timeout = AbortSignal.abort()
  vi.spyOn(AbortSignal, 'timeout').mockReturnValue(timeout)
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new DOMException('Timeout', 'TimeoutError')))
  await expect(api.graph()).rejects.toMatchObject({ status: 408, code: 'timeout' })
})

it('loads the real catalog schema and shares graph fetch across concurrent mounts', async () => {
  const fetch = vi.fn().mockImplementation(async (path: string) => ({ ok: true, json: async () => path.endsWith('/scenarios') ? { api_version: 'dashboard-v1', scope: 'experiment_catalog_metadata', scenarios: [scenario] } : geo }))
  vi.stubGlobal('fetch', fetch)
  const [a, b] = await Promise.all([loadStatic(), loadStatic()])
  expect(a).toBe(b)
  expect(a.scenarios[0].scenario_id).toBe('fixture')
  expect(fetch.mock.calls.filter(([path]) => path === '/dashboard/graph')).toHaveLength(1)
})
