import { act, fireEvent, render } from '@testing-library/react'
import { beforeEach, expect, it, vi } from 'vitest'
import type { GeoCollection } from '@/api/client'
import { useReplay } from '@/state/replay'
import { geo, snapshot } from '@/test/fixtures'
import { liveSession } from '@/test/live'
import { OperationsMap } from './OperationsMap'

const h = vi.hoisted(() => ({ handlers: new Map<string, (...args: unknown[]) => void>(), query: vi.fn(), filter: vi.fn(),
  layout: vi.fn(), source: vi.fn(), setData:vi.fn(), easeTo:vi.fn(), markers: [] as HTMLElement[], canvas: { style: { cursor: '' } } }))
vi.mock('maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url', () => ({ default: 'worker-unit-fixture' }))
vi.mock('maplibre-gl', () => ({
  setWorkerUrl: vi.fn(), NavigationControl: class {}, AttributionControl: class {},
  Map: class {
    on(event: string, callback: (...args: unknown[]) => void) { h.handlers.set(event, callback); return this }
    addSource = h.source; addLayer = vi.fn(); addControl = vi.fn(); fitBounds = vi.fn(); resize = vi.fn(); remove = vi.fn()
    getSource() { return { setData: h.setData } }
    easeTo=h.easeTo
    getCanvas() { return h.canvas }
    queryRenderedFeatures = h.query; setFilter = h.filter; setLayoutProperty = h.layout; setPaintProperty = vi.fn()
  },
  Marker: class {
    element: HTMLElement
    constructor({ element }: { element: HTMLElement }) { this.element = element; h.markers.push(element) }
    setLngLat(point:unknown) { this.element.dataset.lngLat=JSON.stringify(point);return this } addTo() { return this } getElement() { return this.element } remove() { this.element.remove() }
  },
}))

const graph: GeoCollection = { type: 'FeatureCollection', features: ['10:20:0', '20:10:0'].map(id => ({
  type: 'Feature', id, geometry: { type: 'LineString', coordinates: [[0, 0], [1, 1]] }, properties: {},
})) }
const road = (id: string) => ({ id, layer: { id: 'road-hit' }, properties: {} })
const trip = { id: 'leg-1', layer: { id: 'route-lines' }, properties: { trip_id: 'trip-1' } }
function mount() {
  const props = { graph, locations: geo, snapshot: null, routes: null }
  const view = render(<OperationsMap {...props} selection={null}/>)
  act(() => h.handlers.get('load')?.())
  return { ...view, updateSelection: () => view.rerender(<OperationsMap {...props} selection={useReplay.getState().selection}/>) }
}
function emit(event: string) { act(() => h.handlers.get(event)?.({ point: { x: 10, y: 10 } })) }
beforeEach(() => {
  useReplay.setState(useReplay.getInitialState(), true)
  h.handlers.clear(); h.markers.length = 0; vi.clearAllMocks(); h.query.mockReturnValue([])
  vi.stubGlobal('ResizeObserver', class { observe = vi.fn(); disconnect = vi.fn() })
})

it('selects the exact edge and highlights only its ID, preserving playback', () => {
  const view = mount(); useReplay.setState({ playing: true, playhead: 1234 })
  // MapLibre may coerce a tile feature ID to a number; the explicit property
  // must still select the complete directed identity.
  h.query.mockReturnValue([{ ...road('20'), properties: { edge_id: '20:10:0' } }]); emit('click'); view.updateSelection()
  expect(useReplay.getState()).toMatchObject({ selection: { kind: 'road', id: '20:10:0', candidateIds: ['20:10:0'] }, playing: true, playhead: 1234 })
  expect(h.filter).toHaveBeenCalledWith('road-selected', ['==', ['get', 'edge_id'], '20:10:0'])
  expect(h.source).toHaveBeenCalledWith('roads', expect.objectContaining({ promoteId: 'edge_id', data: expect.objectContaining({
    features: expect.arrayContaining([expect.objectContaining({ properties: { edge_id: '20:10:0' } })]),
  }) }))
})

it('deduplicates rendered fragments and refuses to guess an overlapping direction', () => {
  const view = mount()
  h.query.mockReturnValue([road('20:10:0'), road('10:20:0'), road('20:10:0')]); emit('click'); view.updateSelection()
  expect(useReplay.getState().selection).toEqual({ kind: 'road', id: null, candidateIds: ['10:20:0', '20:10:0'] })
  expect(h.filter).toHaveBeenLastCalledWith('road-selected', ['==', ['get', 'edge_id'], ''])
})

it('keeps trip clicks ahead of road hits and clears a road inspector on blank map', () => {
  const view = mount(); h.query.mockReturnValue([road('10:20:0'), trip]); emit('click')
  expect(useReplay.getState().selection).toEqual({ kind: 'trip', id: 'trip-1' })
  useReplay.getState().select({ kind: 'road', id: '10:20:0', candidateIds: ['10:20:0'] })
  view.updateSelection()
  h.query.mockReturnValue([]); emit('click')
  expect(useReplay.getState().selection).toBeNull()
})

it('allows Alt+click to inspect an edge under a route without changing normal trip clicks',()=>{
  mount();h.query.mockReturnValue([trip,road('10:20:0')])
  act(()=>h.handlers.get('click')?.({point:{x:10,y:10},originalEvent:{altKey:true}}))
  expect(useReplay.getState().selection).toEqual({kind:'road',id:'10:20:0',candidateIds:['10:20:0']})
})

it('routes live map selection to its owner without changing Replay selection', () => {
  const onSelect = vi.fn()
  useReplay.getState().select({ kind: 'shop', id: 'replay-shop' })
  render(<OperationsMap graph={graph} locations={geo} snapshot={null} routes={null} selection={null} onSelect={onSelect}/>)
  act(() => h.handlers.get('load')?.())
  h.query.mockReturnValue([road('10:20:0')]); emit('click')
  expect(onSelect).toHaveBeenCalledWith({ kind: 'road', id: '10:20:0', candidateIds: ['10:20:0'] })
  expect(useReplay.getState().selection).toEqual({ kind: 'shop', id: 'replay-shop' })
})

it('highlights active blocked/congested directed IDs and clears them on expiration',()=>{
  const props={graph,locations:geo,snapshot:null,routes:null,selection:null}
  const view=render(<OperationsMap {...props} roadEffects={[{edge_id:'10:20:0',blocked:true,multiplier:1},{edge_id:'20:10:0',blocked:false,multiplier:3}]}/>)
  act(()=>h.handlers.get('load')?.())
  expect(h.filter).toHaveBeenCalledWith('road-blocked',['in',['get','edge_id'],['literal',['10:20:0']]])
  expect(h.filter).toHaveBeenCalledWith('road-congested',['in',['get','edge_id'],['literal',['20:10:0']]])
  view.rerender(<OperationsMap {...props} roadEffects={[]}/>)
  expect(h.filter).toHaveBeenCalledWith('road-blocked',['in',['get','edge_id'],['literal',[]]])
})

it('shows a shipper incident icon only from active Engine overlay and restores it on recovery',()=>{
  const state=snapshot()
  state.shippers=[{shipper_id:'s1',capacity_parcels:10,current_load_parcels:2,state:'SHIPPER_UNAVAILABLE',current_location:null,last_road_node_id:10,active_trip:'t1',position:{basis:'road_node',coordinates:[0,0]}}]
  const props={graph,locations:geo,snapshot:state,routes:null,selection:null}
  const view=render(<OperationsMap {...props} shipperEffects={[{shipper_id:'s1',phase:'stopped',ends_at:state.horizon,event_ids:['event-1']}]}/>)
  act(()=>h.handlers.get('load')?.())
  const marker=h.markers.find(e=>e.classList.contains('shipper-marker'))!
  expect(marker).toHaveClass('is-unavailable')
  expect(marker.dataset.incidentPhase).toBe('stopped')
  expect(marker.textContent).toBe('\u26a0')
  fireEvent.click(marker)
  expect(useReplay.getState().selection).toEqual({kind:'shipper',id:'s1'})
  view.rerender(<OperationsMap {...props} shipperEffects={[]}/>)
  expect(marker).not.toHaveClass('is-unavailable')
  expect(marker.textContent).toBe('1')
})

it('hovers candidates without selecting a direction and clears hover when leaving', () => {
  mount(); h.query.mockReturnValue([road('10:20:0'), road('20:10:0')]); emit('mousemove')
  expect(h.canvas.style.cursor).toBe('pointer')
  expect(h.filter).toHaveBeenLastCalledWith('road-hover', ['in', ['id'], ['literal', ['10:20:0', '20:10:0']]])
  expect(useReplay.getState().selection).toBeNull()
  emit('mouseout'); expect(h.canvas.style.cursor).toBe('')
  expect(h.filter).toHaveBeenLastCalledWith('road-hover', ['in', ['id'], ['literal', []]])
})

it('focuses a Live selection once without zooming or following subsequent snapshots',()=>{
  const state=liveSession()
  state.snapshot.shippers=[{shipper_id:'s1',capacity_parcels:10,current_load_parcels:0,state:'IDLE',current_location:'depot',last_road_node_id:1,active_trip:null,position:{basis:'road_node',coordinates:[0,0]}}]
  const selection={kind:'shipper' as const,id:'s1'}
  const props={graph,locations:geo,snapshot:state.snapshot,routes:state.routes,selection,liveSession:state}
  const view=render(<OperationsMap {...props}/>);act(()=>h.handlers.get('load')?.())
  expect(h.easeTo).toHaveBeenCalledOnce()
  expect(h.easeTo.mock.calls[0][0]).toMatchObject({center:[0,0]})
  expect(h.easeTo.mock.calls[0][0]).not.toHaveProperty('zoom')
  const next={...state,revision:1}
  view.rerender(<OperationsMap {...props} liveSession={next}/>)
  expect(h.easeTo).toHaveBeenCalledOnce()
  expect(h.setData).toHaveBeenCalledOnce()
})

it('places the animated clock in the playback toolbar, with no duplicate map clock',()=>{
  const target=document.createElement('div');document.body.append(target)
  const live=liveSession()
  const view=render(<OperationsMap graph={graph} locations={geo} snapshot={live.snapshot} routes={live.routes} selection={null} liveSession={live} clockTarget={target}/>)
  act(()=>h.handlers.get('load')?.())
  expect(target.querySelector('[data-testid=map-simulation-clock]')).not.toBeNull()
  expect(document.querySelectorAll('[data-testid=map-simulation-clock]')).toHaveLength(1)
  view.unmount();target.remove()
})

it('animates only acknowledged geometry and clock, then honors reduced motion',()=>{
  const callbacks:Array<FrameRequestCallback>=[]
  vi.stubGlobal('requestAnimationFrame',vi.fn((cb:FrameRequestCallback)=>{callbacks.push(cb);return callbacks.length}))
  vi.stubGlobal('cancelAnimationFrame',vi.fn())
  vi.spyOn(document,'hidden','get').mockReturnValue(false)
  const media=vi.fn().mockReturnValue({matches:false});vi.stubGlobal('matchMedia',media)
  const before=liveSession(0,0),after=liveSession(1,5)
  const s={shipper_id:'s1',capacity_parcels:10,current_load_parcels:0,state:'TRAVELLING',current_location:null,last_road_node_id:10,active_trip:'t1',position:{basis:'road_node' as const,coordinates:[0,0] as [number,number],edge_id:'10:20:0',fraction:0}}
  before.snapshot.shippers=[s];after.snapshot.shippers=[{...s,position:{...s.position,coordinates:[0.5,0.5],fraction:0.5}}]
  const presenting=vi.fn(),props={graph,locations:geo,routes:null,selection:null,playing:true,onPresentingChange:presenting}
  const view=render(<OperationsMap {...props} snapshot={before.snapshot} liveSession={before}/>);act(()=>h.handlers.get('load')?.())
  const marker=h.markers.find(m=>m.classList.contains('shipper-marker'))!
  view.rerender(<OperationsMap {...props} snapshot={after.snapshot} liveSession={after}/>)
  expect(presenting).toHaveBeenLastCalledWith(true)
  act(()=>callbacks.shift()!(100));act(()=>callbacks.shift()!(200))
  expect(JSON.parse(marker.dataset.lngLat!)).toEqual([0.25,0.25])
  const clock=document.querySelector('[data-testid=map-simulation-clock]') as HTMLElement
  expect(Date.parse(clock.dataset.simulationAt!)).toBe(Date.parse(before.snapshot.at)+2500)
  act(()=>callbacks.shift()!(300))
  expect(JSON.parse(marker.dataset.lngLat!)).toEqual([0.5,0.5]);expect(presenting).toHaveBeenLastCalledWith(false)
  media.mockReturnValue({matches:true})
  view.rerender(<OperationsMap {...props} snapshot={before.snapshot} liveSession={{...before,id:'new-session'}}/>)
  expect(JSON.parse(marker.dataset.lngLat!)).toEqual([0,0]);expect(callbacks).toHaveLength(0)
  vi.restoreAllMocks();vi.unstubAllGlobals()
})

it('retains shop, depot and shipper marker selection', () => {
  const locations: GeoCollection = { type: 'FeatureCollection', features: ['depot', 'shop-1'].map(id => ({
    type: 'Feature', id, geometry: { type: 'Point', coordinates: [0, 0] }, properties: { role: id === 'depot' ? 'depot' : 'shop', name: id },
  })) }
  const state = { ...snapshot(), shippers: [{ shipper_id: 'shipper_1', capacity_parcels: 10, current_load_parcels: 0, state: 'IDLE', current_location: 'depot', last_road_node_id: 10, active_trip: null,
    position: { coordinates: [0, 0] as [number, number], basis: 'road_node' as const } }] }
  render(<OperationsMap graph={graph} locations={locations} snapshot={state} routes={null} selection={null}/>)
  act(() => h.handlers.get('load')?.())
  for (const [index, selection] of [{ kind: 'shop', id: 'depot' }, { kind: 'shop', id: 'shop-1' }, { kind: 'shipper', id: 'shipper_1' }].entries()) {
    fireEvent.click(h.markers[index]); expect(useReplay.getState().selection).toEqual(selection)
  }
})
