import { fireEvent, render, screen, within } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import { liveSession, roadEventResponse, shipperEventResponse, taskEventResponse } from '@/test/live'
import { SandboxTimeline } from './SandboxTimeline'

it('merges event categories by simulation time, with sequence breaking timestamp ties', () => {
  const session = liveSession()
  session.event_schedule = [{ ...taskEventResponse('scheduled').event, sequence: 3, scheduled_at: '2019-03-04T13:05:00Z' }]
  session.road_events = [{ ...roadEventResponse().event, sequence: 2 }]
  session.shipper_events = [{ ...shipperEventResponse().event, sequence: 1 }]
  render(<SandboxTimeline session={session} select={vi.fn()}/>)
  expect(screen.getAllByRole('listitem').map(row => row.dataset.sequence)).toEqual(['1', '2', '3'])
  const future = screen.getAllByRole('listitem')[2]
  expect(within(future).getByText('Đã lên lịch')).toHaveAttribute('data-tone', 'info')
  expect(future).toHaveTextContent('Bắt đầu sau 5 phút')
  expect(future).not.toHaveTextContent('Đã tạo đơn')
})

it('selects the exact directed edge, and never labels expiration as vehicle recovery', () => {
  const session = liveSession(), select = vi.fn()
  session.road_events = [{ ...roadEventResponse().event, edge_id: '20:10:0' }]
  session.shipper_events = [shipperEventResponse('expired').event]
  render(<SandboxTimeline session={session} select={select}/>)
  fireEvent.click(screen.getByRole('button', { name: /Chặn đường/ }))
  expect(select).toHaveBeenCalledWith({ kind: 'road', id: '20:10:0', candidateIds: ['20:10:0'] })
  expect(screen.getByText('Hết hiệu lực')).toHaveAttribute('data-tone', 'neutral')
  expect(screen.queryByText(/Đã phục hồi/)).not.toBeInTheDocument()
})

it('explains the empty timeline without fabricating events', () => {
  render(<SandboxTimeline session={liveSession()} select={vi.fn()}/>)
  expect(screen.getByText(/Chưa có tình huống bổ sung/)).toBeVisible()
  expect(screen.queryByRole('listitem')).not.toBeInTheDocument()
})
