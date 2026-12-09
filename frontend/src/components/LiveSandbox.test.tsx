import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { sandboxApi } from '@/api/sandbox'
import { ApiError } from '@/api/client'
import type { GeoCollection } from '@/api/client'
import type { Selection } from '@/state/replay'
import { geo } from '@/test/fixtures'
import { liveSession, taskEventResponse, roadEventResponse, shipperEventResponse } from '@/test/live'
import { LiveSandbox } from './LiveSandbox'

vi.mock('./OperationsMap', () => ({ OperationsMap: ({ onSelect }: { onSelect?: (selection: Selection) => void }) => <div data-testid="live-map-boundary"><button onClick={() => onSelect?.({ kind: 'shop', id: 'shop_01' })}>Unit shop click</button><button onClick={() => onSelect?.({ kind: 'shop', id: 'depot' })}>Unit depot click</button><button onClick={() => onSelect?.({kind:'road',id:null,candidateIds:['10:20:0','20:10:0']})}>Unit road click</button><button onClick={() => onSelect?.({kind:'shipper',id:'s1'})}>Unit shipper click</button></div> }))
beforeEach(() => {
  vi.spyOn(sandboxApi, 'create').mockResolvedValue(liveSession())
  vi.spyOn(sandboxApi, 'advance').mockResolvedValue(liveSession(1))
  vi.spyOn(sandboxApi, 'get').mockResolvedValue(liveSession(1))
  vi.spyOn(sandboxApi, 'close').mockResolvedValue(undefined)
  vi.spyOn(sandboxApi, 'submitEvent').mockResolvedValue(taskEventResponse())
  vi.spyOn(sandboxApi, 'submitRoadEvent').mockResolvedValue(roadEventResponse())
  vi.spyOn(sandboxApi, 'submitShipperEvent').mockResolvedValue(shipperEventResponse())
})
afterEach(async () => { cleanup(); await Promise.resolve(); await Promise.resolve(); vi.restoreAllMocks() })

it('shows server clock, advances a bounded step and offers no past scrub control', async () => {
  render(<LiveSandbox graph={geo} locations={geo}/>)
  expect(screen.queryByRole('slider')).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'Tiến 60 giây' })).toBeDisabled()
  fireEvent.change(screen.getByLabelText('Thuật toán Live'), { target: { value: 'alns_online_v1' } })
  fireEvent.click(screen.getByRole('button', { name: 'Tạo phiên Live' }))
  await waitFor(() => expect(screen.getByTestId('live-clock')).toHaveTextContent('08:00:00'))
  expect(sandboxApi.create).toHaveBeenCalledWith({ scenario_id: 'load_30', algorithm: 'alns_online_v1', request_id: expect.any(String) })
  fireEvent.click(screen.getByRole('button', { name: 'Tiến 60 giây' }))
  await waitFor(() => expect(screen.getByTestId('live-clock')).toHaveTextContent('08:01:00'))
  expect(screen.queryByRole('slider')).not.toBeInTheDocument()
  expect(screen.queryByText('Kết quả cuối cùng')).not.toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: 'Đóng phiên' }))
  await screen.findByRole('button', { name: 'Tạo phiên Live' })
})

it('renders only released tasks and separates pickup from depot unload', async () => {
  const live = liveSession()
  live.snapshot.tasks = [{ task_id: 'released-only', shop_id: 'shop_01', quantity_parcels: 3, release_time: live.snapshot.at, ready_time: live.snapshot.at, deadline: live.snapshot.horizon,
    status: 'COMPLETED', assigned_trip: 'trip_1', pickup_completed: true, pickup_completed_at: live.snapshot.at, depot_unloaded: false, depot_unloaded_at: null }]
  live.snapshot.metrics = { ...live.snapshot.metrics, released_tasks: 1, pickup_completed_tasks: 1, picked_parcels: 3, onboard_parcels: 3, depot_unloaded_parcels: 0 }
  vi.mocked(sandboxApi.create).mockResolvedValue(live)
  render(<LiveSandbox graph={geo} locations={geo}/>)
  fireEvent.click(screen.getByRole('button', { name: 'Tạo phiên Live' }))
  await screen.findByRole('button', { name: 'Đóng phiên' })
  const metrics = screen.getByRole('region', { name: 'Chỉ số Engine Live' })
  expect(within(metrics).getByText('Kiện trên xe').closest('article')).toHaveTextContent('3')
  expect(within(metrics).getByText('Đã dỡ tại kho').closest('article')).toHaveTextContent('0')
  expect(screen.queryByText('hidden-task')).not.toBeInTheDocument()
})

const locations: GeoCollection = { type: 'FeatureCollection', features: [
  { type: 'Feature', id: 'shop_01', geometry: { type: 'Point', coordinates: [0,0] }, properties: { role: 'shop' } },
  { type: 'Feature', id: 'depot', geometry: { type: 'Point', coordinates: [0,0] }, properties: { role: 'depot' } },
] }
const roads: GeoCollection = { type:'FeatureCollection', features:['10:20:0','20:10:0'].map(id=>({type:'Feature',id,
  geometry:{type:'LineString',coordinates:[[0,0],[1,1]]},properties:{u:Number(id.split(':')[0]),v:Number(id.split(':')[1]),key:0,length_meters:100,highway:'primary'}})) }

async function openDirectedRoad() {
  render(<LiveSandbox graph={roads} locations={locations}/>)
  fireEvent.click(screen.getByRole('button',{name:'T\u1ea1o phiên Live'}))
  fireEvent.click(await screen.findByRole('button',{name:'Unit road click'}))
  expect(screen.queryByRole('button',{name:'Chặn đường'})).not.toBeInTheDocument()
  const candidates=screen.getByRole('group',{name:'Các cạnh đường ứng viên'})
  fireEvent.click(within(candidates).getByText('10:20:0').closest('button')!)
}

it('requires a directed choice, applies a block and shows simulation-time lifetime',async()=>{
  await openDirectedRoad()
  fireEvent.click(screen.getByRole('button',{name:'Chặn đường'}))
  expect(screen.getByRole('button',{name:'Ch\u1ea1y Live'})).toBeDisabled()
  fireEvent.submit(screen.getByRole('form',{name:'Tạo sự cố đường'}))
  await waitFor(()=>expect(screen.queryByRole('form',{name:'Tạo sự cố đường'})).not.toBeInTheDocument())
  expect(sandboxApi.submitRoadEvent).toHaveBeenCalledWith('live-1',expect.objectContaining({type:'ROAD_BLOCK',edge_id:'10:20:0',duration_seconds:300,scheduled_at:null,expected_revision:0}))
  expect(screen.getByRole('status')).toHaveTextContent('Chặn đường')
  expect(screen.getByRole('region',{name:'Lịch tình huống'})).toHaveTextContent('300')
  expect(screen.getByRole('button',{name:'Ch\u1ea1y Live'})).toBeEnabled()
})

it('keeps scheduled congestion out of active effects and submits its factor',async()=>{
  vi.mocked(sandboxApi.submitRoadEvent).mockResolvedValue(roadEventResponse('TRAFFIC_CONGESTION','scheduled'))
  await openDirectedRoad()
  fireEvent.click(screen.getByRole('button',{name:'Gây ùn tắc'}))
  fireEvent.change(screen.getByLabelText('Thời điểm bắt đầu'),{target:{value:'scheduled'}})
  fireEvent.change(screen.getByLabelText('Thời gian đi chậm gấp'),{target:{value:'3'}})
  fireEvent.submit(screen.getByRole('form',{name:'Tạo sự cố đường'}))
  await waitFor(()=>expect(screen.queryByRole('form',{name:'Tạo sự cố đường'})).not.toBeInTheDocument())
  expect(sandboxApi.submitRoadEvent).toHaveBeenCalledWith('live-1',expect.objectContaining({type:'TRAFFIC_CONGESTION',edge_id:'10:20:0',multiplier:3,scheduled_at:new Date(Date.parse(liveSession().snapshot.at)+60000).toISOString()}))
  expect(screen.getByRole('region',{name:'Lịch tình huống'})).toHaveTextContent('Gây ùn tắc')
  expect(screen.getByRole('complementary',{name:'Chi tiết đường'})).not.toHaveTextContent('Congestion 3')
})
async function openShop() {
  const created = liveSession()
  created.snapshot.shippers = [{ shipper_id: 's1', capacity_parcels: 10, current_load_parcels: 0, state: 'IDLE', current_location: 'depot', last_road_node_id: 1, active_trip: null, position: { basis: 'road_node', coordinates: [0,0] } }]
  vi.mocked(sandboxApi.create).mockResolvedValue(created)
  render(<LiveSandbox graph={geo} locations={locations}/>)
  fireEvent.click(screen.getByRole('button', { name: 'Tạo phiên Live' }))
  await screen.findByRole('button', { name: 'Đóng phiên' })
  fireEvent.click(await screen.findByRole('button', { name: 'Unit depot click' }))
  expect(screen.queryByRole('button', { name: 'Thêm đơn lấy hàng' })).not.toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: 'Unit shop click' }))
  fireEvent.click(screen.getByRole('button', { name: 'Thêm đơn lấy hàng' }))
}

it('creates from a shop inspector and shows the acknowledged task and event timeline', async () => {
  await openShop()
  expect(screen.getByRole('button', { name: 'Chạy Live' })).toBeDisabled()
  fireEvent.change(screen.getByLabelText('Số kiện'), { target: { value: '2' } })
  fireEvent.click(screen.getByRole('button', { name: 'Tạo đơn lấy hàng' }))
  await waitFor(() => expect(screen.queryByRole('form', { name: 'Thêm đơn lấy hàng' })).not.toBeInTheDocument())
  expect(screen.getByRole('status')).toHaveTextContent('Đã tạo Đơn bổ sung 0001')
  expect(screen.getByRole('region', { name: 'Lịch tình huống' })).toHaveTextContent('Đã đưa vào mô phỏng')
  expect(sandboxApi.submitEvent).toHaveBeenCalledWith('live-1', expect.objectContaining({ shop_id: 'shop_01', quantity: 2, scheduled_at: null, expected_revision: 0 }))
  expect(screen.getByRole('complementary', { name: 'Chi tiết mô phỏng' })).toHaveTextContent('Chưa lấy hàng')
  expect(screen.getByRole('button', { name: 'Chạy Live' })).toBeEnabled()
})

it('shows a scheduled event without adding a not-yet-released operational task', async () => {
  vi.mocked(sandboxApi.submitEvent).mockResolvedValue(taskEventResponse('scheduled'))
  await openShop()
  fireEvent.change(screen.getByLabelText('Thời điểm tạo đơn'), { target: { value: 'scheduled' } })
  fireEvent.click(screen.getByRole('button', { name: 'Tạo đơn lấy hàng' }))
  await waitFor(() => expect(screen.queryByRole('form', { name: 'Thêm đơn lấy hàng' })).not.toBeInTheDocument())
  expect(screen.getByRole('status')).toHaveTextContent('Đã lên lịch Đơn bổ sung 0001')
  expect(screen.getByRole('region', { name: 'Lịch tình huống' })).toHaveTextContent('08:05:00')
  expect(screen.getByRole('region', { name: 'Lịch tình huống' })).toHaveTextContent('Đã lên lịch')
  expect(document.querySelectorAll('.task-item')).toHaveLength(0)
  const metrics = screen.getByRole('region', { name: 'Chỉ số Engine Live' })
  expect(within(metrics).getByText('Đã công bố').closest('article')).toHaveTextContent('0')
})

async function openShipper() {
  const session=liveSession()
  session.snapshot.shippers=shipperEventResponse('expired').session.snapshot.shippers
  vi.mocked(sandboxApi.create).mockResolvedValue(session)
  render(<LiveSandbox graph={geo} locations={locations}/>)
  fireEvent.click(screen.getByRole('button',{name:'T\u1ea1o phiên Live'}))
  fireEvent.click(await screen.findByRole('button',{name:'Unit shipper click'}))
  fireEvent.click(screen.getByRole('button',{name:'Sự cố xe'}))
}

it('creates a shipper outage contextually and displays the real stopped state and countdown',async()=>{
  await openShipper()
  expect(screen.getByRole('button',{name:'Ch\u1ea1y Live'})).toBeDisabled()
  fireEvent.submit(screen.getByRole('form',{name:'Tạo sự cố xe'}))
  await waitFor(()=>expect(screen.queryByRole('form',{name:'Tạo sự cố xe'})).not.toBeInTheDocument())
  expect(sandboxApi.submitShipperEvent).toHaveBeenCalledWith('live-1',expect.objectContaining({type:'SHIPPER_BREAKDOWN',shipper_id:'s1',duration_seconds:300,scheduled_at:null,expected_revision:0}))
  expect(screen.getByRole('region',{name:'Lịch tình huống'})).toHaveTextContent('Còn 300 giây')
  expect(screen.getByRole('complementary')).toHaveTextContent('300')
  expect(screen.getByRole('button',{name:'Ch\u1ea1y Live'})).toBeEnabled()
})

it('shows scheduled incidents without marking an idle shipper as broken early',async()=>{
  vi.mocked(sandboxApi.submitShipperEvent).mockResolvedValue(shipperEventResponse('scheduled'))
  await openShipper()
  fireEvent.change(screen.getByLabelText('Thời điểm bắt đầu'),{target:{value:'scheduled'}})
  fireEvent.submit(screen.getByRole('form',{name:'Tạo sự cố xe'}))
  await waitFor(()=>expect(screen.queryByRole('form',{name:'Tạo sự cố xe'})).not.toBeInTheDocument())
  expect(screen.getByRole('region',{name:'Lịch tình huống'})).toHaveTextContent('Đã lên lịch')
  expect(document.querySelector('.shipper-incident-status')).toBeNull()
  expect(sandboxApi.submitShipperEvent).toHaveBeenCalledWith('live-1',expect.objectContaining({scheduled_at:'2019-03-04T13:01:00.000Z'}))
})

async function openInjection() {
  const session = liveSession()
  session.snapshot.shippers = shipperEventResponse('expired').session.snapshot.shippers
  vi.mocked(sandboxApi.create).mockResolvedValue(session)
  render(<LiveSandbox graph={roads} locations={locations}/>)
  expect(screen.getByRole('button', { name: 'Tạo tình huống' })).toBeDisabled()
  fireEvent.click(screen.getByRole('button', { name: 'Tạo phiên Live' }))
  await screen.findByRole('button', { name: 'Đóng phiên' })
  fireEvent.click(screen.getByRole('button', { name: 'Chạy Live' }))
  fireEvent.click(screen.getByRole('button', { name: 'Tạo tình huống' }))
  expect(screen.getByRole('button', { name: 'Chạy Live' })).toBeDisabled()
  return screen.getByRole('complementary', { name: 'Tạo tình huống mô phỏng' })
}

it.each([
  ['Thêm đơn lấy hàng', 'Cửa hàng nhận đơn', 'shop_01', 'Tạo đơn lấy hàng', 'NEW_TASK'],
  ['Chặn đường', 'Đoạn đường và chiều đi', '10:20:0', 'Áp dụng sự cố đường', 'ROAD_BLOCK'],
  ['Gây ùn tắc', 'Đoạn đường và chiều đi', '20:10:0', 'Áp dụng sự cố đường', 'TRAFFIC_CONGESTION'],
  ['Xe hỏng', 'Xe áp dụng', 's1', 'Áp dụng sự cố xe', 'SHIPPER_BREAKDOWN'],
  ['Xe tạm nghỉ', 'Xe áp dụng', 's1', 'Áp dụng sự cố xe', 'SHIPPER_UNAVAILABLE'],
])('applies %s from the panel through the existing revision-protected pipeline', async (label, targetLabel, target, action, type) => {
  const panel = await openInjection()
  fireEvent.click(within(panel).getByRole('button', { name: label }))
  expect(within(panel).queryByRole('form')).not.toBeInTheDocument()
  fireEvent.change(within(panel).getByLabelText(targetLabel), { target: { value: target } })
  fireEvent.click(within(panel).getByRole('button', { name: action }))
  await waitFor(() => expect(screen.queryByRole('complementary', { name: 'Tạo tình huống mô phỏng' })).not.toBeInTheDocument())
  const api = type === 'NEW_TASK' ? sandboxApi.submitEvent : type.startsWith('SHIPPER_') ? sandboxApi.submitShipperEvent : sandboxApi.submitRoadEvent
  expect(api).toHaveBeenCalledOnce()
  expect(api).toHaveBeenCalledWith('live-1', expect.objectContaining({ type, expected_revision: 0, request_id: expect.any(String), scheduled_at: null,
    ...(type === 'NEW_TASK' ? { shop_id: target } : type.startsWith('SHIPPER_') ? { shipper_id: target } : { edge_id: target }),
  }))
  expect(screen.getByRole('button', { name: 'Chạy Live' })).toBeEnabled()
  expect(sandboxApi.advance).not.toHaveBeenCalled()
})

it('searches a reverse edge and schedules congestion on simulation time', async () => {
  const panel = await openInjection()
  fireEvent.click(within(panel).getByRole('button', { name: 'Gây ùn tắc' }))
  fireEvent.change(within(panel).getByLabelText('Tìm đoạn đường'), { target: { value: '20:10:0' } })
  expect(within(panel).queryByRole('option', { name: /10 → 20/ })).not.toBeInTheDocument()
  fireEvent.change(within(panel).getByLabelText('Đoạn đường và chiều đi'), { target: { value: '20:10:0' } })
  fireEvent.change(within(panel).getByLabelText('Thời điểm bắt đầu'), { target: { value: 'scheduled' } })
  fireEvent.change(within(panel).getByLabelText('Bắt đầu sau (phút)'), { target: { value: '3' } })
  fireEvent.change(within(panel).getByLabelText('Thời gian đi chậm gấp'), { target: { value: '4' } })
  fireEvent.click(within(panel).getByRole('button', { name: 'Áp dụng sự cố đường' }))
  await waitFor(() => expect(sandboxApi.submitRoadEvent).toHaveBeenCalledWith('live-1', expect.objectContaining({ edge_id: '20:10:0', multiplier: 4, scheduled_at: '2019-03-04T13:03:00.000Z' })))
})

it('freezes the panel after an uncertain response and retries the identical command', async () => {
  vi.mocked(sandboxApi.submitRoadEvent).mockRejectedValueOnce(new ApiError(408, 'timeout', 'Chưa xác nhận được kết quả.'))
  const panel = await openInjection()
  fireEvent.click(within(panel).getByRole('button', { name: 'Chặn đường' }))
  fireEvent.change(within(panel).getByLabelText('Đoạn đường và chiều đi'), { target: { value: '10:20:0' } })
  fireEvent.click(within(panel).getByRole('button', { name: 'Áp dụng sự cố đường' }))
  await within(panel).findByRole('button', { name: 'Thử lại cùng yêu cầu' })
  expect(within(panel).getByLabelText('Đoạn đường và chiều đi')).toBeDisabled()
  expect(within(panel).getByRole('button', { name: 'Xe hỏng' })).toBeDisabled()
  fireEvent.click(within(panel).getByRole('button', { name: 'Thử lại cùng yêu cầu' }))
  await waitFor(() => expect(sandboxApi.submitRoadEvent).toHaveBeenCalledTimes(2))
  expect(vi.mocked(sandboxApi.submitRoadEvent).mock.calls[1]).toEqual(vi.mocked(sandboxApi.submitRoadEvent).mock.calls[0])
})

it('closes the panel with Escape and keeps direct map interaction available', async () => {
  await openInjection()
  fireEvent.keyDown(document, { key: 'Escape' })
  expect(screen.queryByRole('complementary', { name: 'Tạo tình huống mô phỏng' })).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'Chạy Live' })).toBeEnabled()
  fireEvent.click(screen.getByRole('button', { name: 'Unit shop click' }))
  expect(screen.getByRole('button', { name: 'Thêm đơn lấy hàng' })).toBeEnabled()
  expect(sandboxApi.submitEvent).not.toHaveBeenCalled()
})

it('shows a vehicle stopping, stopped and recovered only as acknowledged snapshots change', async () => {
  const stopping = shipperEventResponse().session
  stopping.shipper_overlay.shippers[0].phase = 'stopping_at_node'
  stopping.snapshot.shippers[0].state = 'TRAVELLING'
  const stopped = shipperEventResponse().session
  const recovered = shipperEventResponse('expired').session
  vi.mocked(sandboxApi.create).mockResolvedValue(stopping)
  vi.mocked(sandboxApi.advance).mockResolvedValueOnce(stopped).mockResolvedValueOnce(recovered)
  render(<LiveSandbox graph={roads} locations={locations}/>)
  fireEvent.click(screen.getByRole('button', { name: 'Tạo phiên Live' }))
  await screen.findByRole('button', { name: 'Đóng phiên' })
  fireEvent.click(await screen.findByRole('button', { name: 'Unit shipper click' }))
  expect(screen.getByText('Đang đến điểm dừng an toàn')).toHaveAttribute('data-tone', 'warning')
  fireEvent.click(screen.getByRole('button', { name: 'Tiến 60 giây' }))
  await waitFor(() => expect(screen.getByText('Đã dừng do sự cố')).toHaveAttribute('data-tone', 'danger'))
  fireEvent.click(screen.getByRole('button', { name: 'Tiến 60 giây' }))
  await waitFor(() => expect(screen.queryByText('Đã dừng do sự cố')).not.toBeInTheDocument())
  expect(screen.getByText('Tại kho')).toHaveAttribute('data-tone', 'neutral')
  expect(screen.getByRole('region', { name: 'Lịch tình huống' })).toHaveTextContent('Hết hiệu lực')
})
