import { act, fireEvent, render, screen, within } from '@testing-library/react'
import { beforeEach, expect, it, vi } from 'vitest'
import { api, type Comparison, type RunResult } from '@/api/client'
import { useReplay } from '@/state/replay'
import { deferred, job, metrics, result, scenario, snapshot, start } from '@/test/fixtures'
import { FinalResults, FleetPanel, LiveMetrics, Timeline } from './ReplayPanels'
import { ComparisonView } from './AnalysisViews'

beforeEach(() => { useReplay.setState(useReplay.getInitialState(), true); vi.restoreAllMocks() })

it('keeps pickup, onboard and depot unload distinct in live KPIs', () => {
  useReplay.setState({ snapshot: snapshot() })
  render(<LiveMetrics/>)
  const metric = (label: string) => screen.getByText(label).closest('article')!
  expect(within(metric('Đã lấy hàng')).getByText('1')).toBeVisible()
  expect(within(metric('Kiện hàng trên xe')).getByText('3')).toBeVisible()
  expect(within(metric('Đã dỡ hàng tại kho')).getByText('0')).toBeVisible()
  expect(screen.queryByText('U thực tế')).not.toBeInTheDocument()
})

it('renders only released task payloads in a shop inspector', () => {
  useReplay.setState({ snapshot: snapshot(), selection: { kind: 'shop', id: 'shop-1' } })
  render(<FleetPanel/>)
  expect(screen.getByText('released-1')).toBeVisible()
  // Catalog says two tasks, but the operational API only released one.
  expect(screen.getByText('chưa dỡ hàng tại kho', { exact: false })).toBeVisible()
  expect(document.querySelectorAll('.task-item')).toHaveLength(1)
  expect(screen.queryByText('future-2')).not.toBeInTheDocument()
})

it('does not request final metrics until explicitly opened', async () => {
  const fetch = vi.spyOn(api, 'result').mockResolvedValue(result)
  useReplay.setState({ snapshot: snapshot() })
  render(<FinalResults scenario={scenario}/>)
  expect(fetch).not.toHaveBeenCalled()
  expect(screen.queryByText('U thực tế')).not.toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: /Kết quả cuối cùng/ }))
  expect(await screen.findByText('U thực tế')).toBeVisible()
  expect(screen.getByText(/tách biệt với chỉ số vận hành/)).toBeVisible()
  expect(fetch).toHaveBeenCalledWith(scenario.scenario_id, 'greedy_fleet_v2', expect.any(AbortSignal))
})

it('opens final analytics at horizon without replacing live accounting', async () => {
  vi.spyOn(api, 'result').mockResolvedValue(result)
  useReplay.setState({ snapshot: { ...snapshot(), finished: true, metrics } })
  render(<><LiveMetrics/><FinalResults scenario={scenario}/></>)
  expect(await screen.findByText('U thực tế')).toBeVisible()
  expect(screen.getByRole('region', { name: 'Chỉ số tại thời điểm đang xem' })).toHaveTextContent('Kiện hàng trên xe3')
  fireEvent.click(screen.getByRole('button', { name: /Kết quả cuối cùng/ }))
  expect(screen.queryByText('U thực tế')).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: /Kết quả cuối cùng/ })).toHaveAttribute('aria-expanded', 'false')
})

it('ignores final results from the previously selected scenario', async () => {
  const slow = deferred<RunResult>()
  vi.spyOn(api, 'result').mockReturnValueOnce(slow.promise).mockResolvedValue({ ...result, metrics: { ...metrics, realized_objective_U_L_T: [8, 0, 60] } })
  useReplay.setState({ finalOpen: true })
  const { rerender } = render(<FinalResults scenario={scenario}/>)
  rerender(<FinalResults scenario={{ ...scenario, scenario_id: 'new' }}/>)
  await screen.findByText('8')
  await act(async () => { slow.resolve(result); await slow.promise })
  expect(screen.getByText('8')).toBeVisible()
})

it('supports play, pause, scrub, restart, speed and event navigation', () => {
  useReplay.setState({ snapshot: snapshot(), job, playhead: start, eventTimes: [start + 5000, start + 10_000] })
  render(<Timeline scenario={scenario}/>)
  fireEvent.click(screen.getByRole('button', { name: 'Bắt đầu phát lại' }))
  expect(useReplay.getState().playing).toBe(true)
  fireEvent.click(screen.getByRole('button', { name: 'Tạm dừng phát lại' }))
  expect(useReplay.getState().playing).toBe(false)
  fireEvent.change(screen.getByLabelText('Tốc độ phát lại'), { target: { value: '5' } })
  expect(useReplay.getState().speed).toBe(5)
  fireEvent.click(screen.getByRole('button', { name: 'Sự kiện tiếp' }))
  expect(useReplay.getState().playhead).toBe(start + 5000)
  fireEvent.change(screen.getByLabelText('Dòng thời gian phát lại'), { target: { value: start + 20_000 } })
  expect(useReplay.getState().playhead).toBe(start + 20_000)
  fireEvent.click(screen.getByRole('button', { name: 'Sự kiện trước' }))
  expect(useReplay.getState().playhead).toBe(start + 10_000)
  fireEvent.click(screen.getByRole('button', { name: 'Phát lại từ đầu' }))
  expect(useReplay.getState().playhead).toBe(start)
})

it('refuses comparison unless the backend confirms matching inputs', async () => {
  vi.spyOn(api, 'comparison').mockResolvedValue({ comparable: false } as Comparison)
  render(<ComparisonView scenario={scenario}/>)
  expect(await screen.findByText(/Backend chưa xác nhận dữ liệu đầu vào trùng khớp/)).toBeVisible()
  expect(screen.queryByText('ALNS xếp trước')).not.toBeInTheDocument()
})

it('displays comparison API failures instead of a fabricated outcome', async () => {
  vi.spyOn(api, 'comparison').mockRejectedValue(new Error('Provenance mismatch'))
  render(<ComparisonView scenario={scenario}/>)
  expect(await screen.findByText('Provenance mismatch')).toBeVisible()
  expect(screen.getByRole('button', { name: 'Thử lại' })).toBeVisible()
})
