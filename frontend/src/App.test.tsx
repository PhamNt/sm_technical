import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import * as client from '@/api/client'
import { useReplay } from '@/state/replay'
import { eventPage, geo, job, scenario, snapshot, risk } from '@/test/fixtures'
import App from './App'

vi.mock('@/components/OperationsMap', () => ({ OperationsMap: () => <div aria-label="Unit map boundary"/> }))
const second = { ...scenario, scenario_id: 'fixture-second', task_count: 3 }
const resources = { scenarios: [scenario, second], graph: geo, locations: geo }
beforeEach(() => {
  useReplay.setState(useReplay.getInitialState(), true)
  vi.spyOn(client, 'loadStatic').mockResolvedValue(resources)
  vi.spyOn(client.api, 'prepare').mockResolvedValue(job)
  vi.spyOn(client.api, 'risk').mockImplementation(async (_, time) => risk(time))
  vi.spyOn(client.api, 'snapshot').mockResolvedValue(snapshot())
  vi.spyOn(client.api, 'routes').mockResolvedValue(geo)
  vi.spyOn(client.api, 'events').mockResolvedValue(eventPage)
  vi.spyOn(client.api, 'eventTimes').mockResolvedValue({ scope: 'historical_event_navigation', replay_id: job.replay_id, times: [] })
})
afterEach(() => { vi.restoreAllMocks() })

it('loads scenarios, prepares replay, and clears old state on algorithm/scenario change', async () => {
  render(<App/>)
  const selector = await screen.findByLabelText('Kịch bản', { exact: true })
  expect(selector).toHaveValue('fixture')
  expect(selector.querySelectorAll('option')).toHaveLength(2)
  fireEvent.click(screen.getByRole('button', { name: 'Chuẩn bị phát lại' }))
  await waitFor(() => expect(useReplay.getState().snapshot).not.toBeNull())
  expect(screen.getByText('● Sẵn sàng phát lại')).toBeVisible()
  expect(screen.queryByText('U thực tế')).not.toBeInTheDocument()
  fireEvent.change(screen.getByLabelText('Thuật toán'), { target: { value: 'alns_online_v1' } })
  expect(useReplay.getState().snapshot).toBeNull()
  expect(useReplay.getState().job).toBeNull()
  expect(useReplay.getState().playing).toBe(false)
  fireEvent.change(selector, { target: { value: 'fixture-second' } })
  expect(useReplay.getState().scenarioId).toBe('fixture-second')
  expect(useReplay.getState().algorithm).toBe('alns_online_v1')
  expect(screen.getByText('Chưa chuẩn bị')).toBeVisible()
})

it('recovers catalog loading after a network error', async () => {
  vi.mocked(client.loadStatic).mockRejectedValueOnce(new Error('Backend unavailable'))
  render(<App/>)
  expect(await screen.findByText('Backend unavailable')).toBeVisible()
  fireEvent.click(screen.getByRole('button', { name: 'Thử lại' }))
  expect(await screen.findByLabelText('Kịch bản', { exact: true })).toHaveValue('fixture')
})

it('shows preparation failure and a meaningful retry action', async () => {
  vi.mocked(client.api.prepare).mockResolvedValue({ ...job, status: 'failed', error: { message: 'Artifact verification failed' } })
  render(<App/>)
  await screen.findByLabelText('Kịch bản', { exact: true })
  fireEvent.click(screen.getByRole('button', { name: 'Chuẩn bị phát lại' }))
  expect(await screen.findByText('Artifact verification failed')).toBeVisible()
  expect(screen.getByRole('button', { name: 'Chuẩn bị lại' })).toBeEnabled()
  expect(client.api.snapshot).not.toHaveBeenCalled()
})
