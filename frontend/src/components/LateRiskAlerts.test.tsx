import { act, fireEvent, render, screen, within } from '@testing-library/react'
import { beforeEach, expect, it } from 'vitest'
import type { LateRiskTask, Snapshot } from '@/api/client'
import { useReplay, selectedEntities } from '@/state/replay'
import { job, snapshot, risk, start } from '@/test/fixtures'
import { LateRiskAlerts, riskLevel, visibleRiskRows } from './LateRiskAlerts'

const cutoff = start + 60_000
function fixture() {
  const snap = snapshot(cutoff), response = risk(cutoff)
  const rows: LateRiskTask[] = [
    { task_id: 'zero', trip_id: 'trip_1', shipper_id: 'shipper_1', scored_at: new Date(start).toISOString(), predicted_pickup_completion: '2019-03-04T13:02:00Z', deadline: '2019-03-04T13:04:00Z', slack_seconds: 120, late_probability: 0, status: 'scored', reason: null, model_version: response.model_version, source: 'verified_original_committed_decision' },
    { task_id: 'one', trip_id: 'trip_2', shipper_id: 'shipper_2', scored_at: new Date(start).toISOString(), predicted_pickup_completion: '2019-03-04T13:05:00Z', deadline: '2019-03-04T13:04:00Z', slack_seconds: -60, late_probability: 1, status: 'scored', reason: null, model_version: response.model_version, source: 'verified_original_committed_decision' },
    { task_id: 'overdue', trip_id: 'trip_1', shipper_id: 'shipper_1', scored_at: new Date(start).toISOString(), predicted_pickup_completion: null, deadline: new Date(start).toISOString(), slack_seconds: null, late_probability: null, status: 'overdue_at_commit', reason: 'deadline_reached_at_original_commit; no_ml_probability', model_version: response.model_version, source: 'verified_original_committed_decision' },
    { task_id: 'unsupported', trip_id: 'trip_1', shipper_id: 'shipper_1', scored_at: new Date(start).toISOString(), predicted_pickup_completion: null, deadline: null, slack_seconds: null, late_probability: null, status: 'unsupported', reason: 'missing_original_deadline', model_version: response.model_version, source: 'verified_original_committed_decision' },
  ]
  response.tasks = rows
  snap.tasks = rows.map((r, i) => ({ ...snap.tasks[0], task_id: r.task_id, shop_id: `shop_${i}`, status: 'ASSIGNED', assigned_trip: r.trip_id, pickup_completed: false, pickup_completed_at: null }))
  snap.trips = ['trip_1', 'trip_2'].map((trip_id, i) => ({ trip_id, shipper_id: `shipper_${i + 1}`, task_ids: rows.filter(r => r.trip_id === trip_id).map(r => r.task_id), submitted_at: new Date(start).toISOString() } as Snapshot['trips'][number]))
  snap.shippers = ['shipper_1', 'shipper_2'].map(shipper_id => ({ shipper_id } as Snapshot['shippers'][number]))
  return { snap, response }
}
beforeEach(() => {
  useReplay.setState(useReplay.getInitialState(), true)
  const { snap, response } = fixture()
  useReplay.setState({ job, snapshot: snap, risk: response, playhead: cutoff })
})

it('renders scored 0/1, null reasons, timezone and signed seconds with transparent UI thresholds', () => {
  render(<LateRiskAlerts/>)
  expect(screen.getByText('Thấp · 0%')).toBeVisible()
  expect(screen.getByText('Cao · 100%')).toBeVisible()
  expect(screen.getByText('120 giây')).toBeVisible()
  expect(screen.getByText('-60 giây')).toBeVisible()
  expect(screen.getByText('08:02:00')).toBeVisible()
  expect(screen.getAllByText('— · không có xác suất ML')).toHaveLength(2)
  expect(screen.getByText('Lý do: missing_original_deadline')).toBeVisible()
  expect(screen.getByText(/Quy ước UI, không phải ngưỡng tối ưu/)).toBeVisible()
  expect(screen.getByText(/synthetic/)).toBeVisible()
  expect(riskLevel({ ...fixture().response.tasks[0], late_probability: .3 })).toBe('medium')
  expect(riskLevel({ ...fixture().response.tasks[0], late_probability: .7 })).toBe('high')
})

it('sorts, filters and selects one task to highlight its shop, shipper and trip', () => {
  render(<LateRiskAlerts/>)
  expect(screen.getAllByRole('article')[0]).toHaveAttribute('data-task-id', 'one')
  fireEvent.change(screen.getByLabelText('Sắp xếp xác suất trễ'), { target: { value: 'asc' } })
  expect(screen.getAllByRole('article')[0]).toHaveAttribute('data-task-id', 'zero')
  fireEvent.change(screen.getByLabelText('Lọc nhân viên cảnh báo'), { target: { value: 'shipper_1' } })
  expect(screen.queryByRole('button', { name: 'Xem one trên bản đồ' })).not.toBeInTheDocument()
  fireEvent.change(screen.getByLabelText('Lọc trạng thái cảnh báo'), { target: { value: 'unsupported' } })
  expect(screen.getAllByRole('article')).toHaveLength(1)
  fireEvent.click(screen.getByRole('button', { name: 'Xem unsupported trên bản đồ' }))
  expect(useReplay.getState().selection).toEqual({ kind: 'task', id: 'unsupported' })
  expect(selectedEntities(useReplay.getState().snapshot, useReplay.getState().selection)).toEqual({ tripId: 'trip_1', shipperId: 'shipper_1', shopId: 'shop_3' })
})

it('separates completed forecasts without changing probability or severity', () => {
  const state = useReplay.getState(), snap = structuredClone(state.snapshot!)
  snap.tasks[1].pickup_completed = true; snap.tasks[1].pickup_completed_at = new Date(start + 30_000).toISOString()
  useReplay.setState({ snapshot: snap })
  render(<LateRiskAlerts/>)
  expect(screen.queryByText('Cao · 100%')).not.toBeInTheDocument()
  fireEvent.change(screen.getByLabelText('Lọc tiến độ cảnh báo'), { target: { value: 'historical' } })
  expect(screen.getByText('Cao · 100%')).toBeVisible()
  expect(screen.getByText(/Đã lấy hàng lúc 08:00:30 · Dự báo lịch sử/)).toBeVisible()
  expect(useReplay.getState().risk?.tasks[1].late_probability).toBe(1)
})

it('hides stale/future/uncommitted/unreleased and mismatched-version tasks', () => {
  const { snap, response } = fixture()
  snap.tasks[0].release_time = new Date(cutoff + 1000).toISOString()
  snap.tasks[1].assigned_trip = null
  response.tasks[2].scored_at = new Date(cutoff + 1000).toISOString()
  response.tasks[3].model_version = 'wrong-version'
  expect(visibleRiskRows(response, snap, cutoff)).toEqual([])
  render(<LateRiskAlerts/>)
  act(() => useReplay.setState({ playhead: start }))
  expect(screen.queryAllByRole('article')).toHaveLength(0)
  act(() => useReplay.getState().choose('other'))
  expect(screen.queryAllByRole('article')).toHaveLength(0)
})

it.each(['queued', 'failed', 'evicted'] as const)('explains %s replay and shows no previous alerts', status => {
  useReplay.setState({ job: { ...job, status } })
  render(<LateRiskAlerts/>)
  expect(screen.queryAllByRole('article')).toHaveLength(0)
  expect(within(screen.getByRole('region', { name: 'Cảnh báo pickup trễ' })).getByRole('status')).toBeVisible()
})

it('shows risk API failure without removing the map snapshot', () => {
  useReplay.setState({ risk: null, riskError: 'Backend offline' })
  render(<LateRiskAlerts/>)
  expect(screen.getByRole('alert')).toHaveTextContent('Backend offline')
  expect(useReplay.getState().snapshot).not.toBeNull()
})
