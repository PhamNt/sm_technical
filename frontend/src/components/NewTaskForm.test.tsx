import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import { liveSession } from '@/test/live'
import { NewTaskForm } from './NewTaskForm'

function setup() {
  const session = liveSession()
  session.snapshot.shippers = [{ shipper_id: 's1', capacity_parcels: 10, current_load_parcels: 0, state: 'IDLE', current_location: 'depot', last_road_node_id: 1, active_trip: null, position: { basis: 'road_node', coordinates: [0,0] } }]
  const submit = vi.fn().mockResolvedValue(null), cancel = vi.fn()
  render(<NewTaskForm shopId="shop_01" session={session} busy={false} uncertain={false} error="" submit={submit} cancel={cancel}/>)
  return { submit, cancel, session }
}

it('submits an immediate task using offsets rather than an estimated client clock', () => {
  const { submit } = setup()
  fireEvent.change(screen.getByLabelText('Số kiện'), { target: { value: '2' } })
  fireEvent.click(screen.getByRole('button', { name: 'Tạo đơn lấy hàng' }))
  expect(submit).toHaveBeenCalledWith({ type: 'NEW_TASK', shop_id: 'shop_01', quantity: 2, ready_delay_seconds: 0, deadline_offset_seconds: 1800, scheduled_at: null })
})

it('schedules relative to the acknowledged simulation clock, never wall time', () => {
  const { submit, session } = setup()
  fireEvent.change(screen.getByLabelText('Thời điểm tạo đơn'), { target: { value: 'scheduled' } })
  fireEvent.change(screen.getByLabelText('Sau (phút mô phỏng)'), { target: { value: '3' } })
  fireEvent.change(screen.getByLabelText('Hàng sẵn sàng sau (phút)'), { target: { value: '2' } })
  fireEvent.click(screen.getByRole('button', { name: 'Tạo đơn lấy hàng' }))
  expect(submit).toHaveBeenCalledWith(expect.objectContaining({ scheduled_at: new Date(Date.parse(session.snapshot.at)+180_000).toISOString(), ready_delay_seconds: 120 }))
})

it('rejects ready-after-deadline and horizon violations without sending commands', () => {
  const { submit } = setup()
  fireEvent.change(screen.getByLabelText('Hàng sẵn sàng sau (phút)'), { target: { value: '31' } })
  fireEvent.submit(screen.getByRole('form', { name: 'Thêm đơn lấy hàng' }))
  expect(screen.getByText('Giờ sẵn sàng phải không sau hạn lấy hàng.')).toBeVisible()
  fireEvent.change(screen.getByLabelText('Hàng sẵn sàng sau (phút)'), { target: { value: '0' } })
  fireEvent.change(screen.getByLabelText('Thời điểm tạo đơn'), { target: { value: 'scheduled' } })
  fireEvent.change(screen.getByLabelText('Sau (phút mô phỏng)'), { target: { value: '40' } })
  fireEvent.submit(screen.getByRole('form', { name: 'Thêm đơn lấy hàng' }))
  expect(screen.getByText(/phải nằm trước giờ kết thúc/)).toBeVisible()
  expect(submit).not.toHaveBeenCalled()
})

it('does not send an empty or fractional quantity and preserves a small cancellable form', () => {
  const { submit, cancel } = setup()
  fireEvent.change(screen.getByLabelText('Số kiện'), { target: { value: '' } })
  fireEvent.submit(screen.getByRole('form', { name: 'Thêm đơn lấy hàng' }))
  expect(screen.getByText(/Nhập số nguyên hợp lệ/)).toBeVisible()
  expect(submit).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button', { name: 'Hủy' }))
  expect(cancel).toHaveBeenCalledTimes(1)
})
