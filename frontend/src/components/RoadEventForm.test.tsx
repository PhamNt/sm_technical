import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import { liveSession } from '@/test/live'
import { RoadEventForm } from './RoadEventForm'

it('targets an exact directed edge with immediate bounded duration and no multiplier on blocks',()=>{
  const submit=vi.fn().mockResolvedValue(null)
  render(<RoadEventForm edgeId="1:2:3" type="ROAD_BLOCK" session={liveSession()} busy={false} uncertain={false} error="" submit={submit} cancel={vi.fn()}/>)
  expect(screen.queryByLabelText('Thời gian đi chậm gấp')).not.toBeInTheDocument()
  fireEvent.click(screen.getByRole('button',{name:'Áp dụng sự cố đường'}))
  expect(submit).toHaveBeenCalledWith({type:'ROAD_BLOCK',edge_id:'1:2:3',duration_seconds:300,scheduled_at:null})
})

it('schedules congestion from simulation clock and validates multiplier and horizon',()=>{
  const submit=vi.fn().mockResolvedValue(null)
  render(<RoadEventForm edgeId="2:1:3" type="TRAFFIC_CONGESTION" session={liveSession()} busy={false} uncertain={false} error="" submit={submit} cancel={vi.fn()}/>)
  fireEvent.change(screen.getByLabelText('Thời điểm bắt đầu'),{target:{value:'scheduled'}})
  fireEvent.change(screen.getByLabelText('Thời gian đi chậm gấp'),{target:{value:'3'}})
  fireEvent.click(screen.getByRole('button',{name:'Áp dụng sự cố đường'}))
  expect(submit).toHaveBeenCalledWith({type:'TRAFFIC_CONGESTION',edge_id:'2:1:3',multiplier:3,duration_seconds:300,scheduled_at:'2019-03-04T13:01:00.000Z'})
  submit.mockClear()
  fireEvent.change(screen.getByLabelText('Thời gian đi chậm gấp'),{target:{value:'6'}})
  fireEvent.submit(screen.getByRole('form',{name:'Tạo sự cố đường'}))
  expect(submit).not.toHaveBeenCalled()
  fireEvent.change(screen.getByLabelText('Thời gian đi chậm gấp'),{target:{value:'2'}})
  fireEvent.change(screen.getByLabelText('Thời gian ảnh hưởng (phút)'),{target:{value:'60'}})
  fireEvent.submit(screen.getByRole('form',{name:'Tạo sự cố đường'}))
  expect(screen.getByText(/phải nằm trước giờ kết thúc/)).toBeVisible()
  expect(submit).not.toHaveBeenCalled()
})

it('retries an uncertain command without rebuilding its start time',()=>{
  const submit=vi.fn().mockResolvedValue(null)
  render(<RoadEventForm edgeId="1:2:3" type="ROAD_BLOCK" session={liveSession(4)} busy={false} uncertain={true} error="retry" submit={submit} cancel={vi.fn()}/>)
  fireEvent.click(screen.getByRole('button',{name:'Thử lại cùng yêu cầu'}))
  expect(submit).toHaveBeenCalledWith()
})
