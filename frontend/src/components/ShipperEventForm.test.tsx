import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import { liveSession } from '@/test/live'
import { ShipperEventForm } from './ShipperEventForm'

it('targets the selected session shipper with immediate breakdown',()=>{
  const submit=vi.fn().mockResolvedValue(null)
  render(<ShipperEventForm shipperId="s1" session={liveSession()} busy={false} uncertain={false} error="" submit={submit} cancel={vi.fn()}/>)
  fireEvent.submit(screen.getByRole('form',{name:'Tạo sự cố xe'}))
  expect(submit).toHaveBeenCalledWith({type:'SHIPPER_BREAKDOWN',shipper_id:'s1',duration_seconds:300,scheduled_at:null})
})

it('schedules unavailable using simulation clock and validates start/duration',()=>{
  const submit=vi.fn().mockResolvedValue(null)
  render(<ShipperEventForm shipperId="s2" session={liveSession()} busy={false} uncertain={false} error="" submit={submit} cancel={vi.fn()}/>)
  fireEvent.change(screen.getByLabelText('Loại sự cố xe'),{target:{value:'SHIPPER_UNAVAILABLE'}})
  fireEvent.change(screen.getByLabelText('Thời điểm bắt đầu'),{target:{value:'scheduled'}})
  fireEvent.change(screen.getByLabelText('Thời gian ảnh hưởng (phút)'),{target:{value:'120'}})
  fireEvent.submit(screen.getByRole('form',{name:'Tạo sự cố xe'}))
  expect(submit).toHaveBeenCalledWith({type:'SHIPPER_UNAVAILABLE',shipper_id:'s2',duration_seconds:7200,scheduled_at:'2019-03-04T13:01:00.000Z'})
  submit.mockClear()
  fireEvent.change(screen.getByLabelText('Bắt đầu sau (phút)'),{target:{value:'60'}})
  fireEvent.submit(screen.getByRole('form',{name:'Tạo sự cố xe'}))
  expect(submit).not.toHaveBeenCalled()
  fireEvent.change(screen.getByLabelText('Bắt đầu sau (phút)'),{target:{value:'1'}})
  fireEvent.change(screen.getByLabelText('Thời gian ảnh hưởng (phút)'),{target:{value:'121'}})
  fireEvent.submit(screen.getByRole('form',{name:'Tạo sự cố xe'}))
  expect(submit).not.toHaveBeenCalled()
})

it('retries uncertain commands with the original key and frozen simulation time',()=>{
  const submit=vi.fn().mockResolvedValue(null)
  render(<ShipperEventForm shipperId="s1" session={liveSession(4)} busy={false} uncertain={true} error="uncertain" submit={submit} cancel={vi.fn()}/>)
  expect(screen.getByLabelText('Thời gian ảnh hưởng (phút)')).toBeDisabled()
  fireEvent.submit(screen.getByRole('form',{name:'Tạo sự cố xe'}))
  expect(submit).toHaveBeenCalledWith()
})
