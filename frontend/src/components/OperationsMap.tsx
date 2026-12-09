import { memo, useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import * as maplibregl from 'maplibre-gl'
import type { GeoJSONSource, Map as LibreMap } from 'maplibre-gl'
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url'
import type { FeatureCollection, Geometry } from 'geojson'
import { LocateFixed, Layers2 } from 'lucide-react'
import type { GeoCollection } from '@/api/client'
import type { LiveSession, ShipperEffect } from '@/api/sandbox'
import { motionTrack, onRoad, reducedMotion, roadIndex, trackPoint } from '@/lib/liveMotion'
import { cityArea } from '@/lib/cityArea'
import { shipColor, shortId, stateLabel, shipperPhaseLabel, nyTime } from '@/lib/format'
import { sandboxName, shipperStatus } from '@/lib/sandboxLabels'
import { useReplay, selectedEntities, type MapSnapshot, type Selection } from '@/state/replay'

type Props = { graph: GeoCollection; locations: GeoCollection; snapshot: MapSnapshot | null; routes: GeoCollection | null; selection: Selection; onSelect?: (selection: Selection) => void; roadEffects?: { edge_id: string; blocked: boolean; multiplier: number }[]; shipperEffects?:ShipperEffect[]; liveSession?:LiveSession|null; playing?:boolean; onPresentingChange?:(value:boolean)=>void; clockTarget?:HTMLElement|null }
const empty: FeatureCollection = { type: 'FeatureCollection', features: [] }
maplibregl.setWorkerUrl(workerUrl)
function geo(value: GeoCollection): FeatureCollection<Geometry> {
  // API geometry is deliberately a JSON object in OpenAPI. Narrow at the map boundary.
  for (const f of value.features) if (!['Point', 'LineString'].includes(String(f.geometry.type)) || !Array.isArray(f.geometry.coordinates)) throw new Error('Hình học từ API không được hỗ trợ')
  return value as unknown as FeatureCollection<Geometry>
}
export const OperationsMap = memo(function OperationsMap(props: Props) {
  const container = useRef<HTMLDivElement>(null), mapRef = useRef<LibreMap | null>(null)
  const shopMarkers = useRef(new Map<string, maplibregl.Marker>()), shipMarkers = useRef(new Map<string, maplibregl.Marker>())
  const effectMarkers=useRef(new Map<string,maplibregl.Marker>())
  const previousLive=useRef<LiveSession|null>(null), liveClock=useRef<HTMLTimeElement>(null)
  const routeSignature=useRef(''), effectSignature=useRef(''), releasedTasks=useRef<Set<string>|null>(null)
  const [loaded, setLoaded] = useState(false), [error, setError] = useState(''), [network, setNetwork] = useState(true)
  const [contextVisible,setContextVisible]=useState(false)
  const { graph, locations, snapshot, routes, selection, liveSession, playing, onPresentingChange, clockTarget } = props
  const roads=useMemo(()=>roadIndex(graph),[graph]), liveMode=liveSession!==undefined
  const area=useMemo(()=>cityArea(graph,locations),[graph,locations])
  const latest=useRef({snapshot,routes})
  useEffect(()=>{latest.current={snapshot,routes}},[snapshot,routes])
  const select = useRef(props.onSelect ?? useReplay.getState().select), currentSelection = useRef(selection)
  useEffect(() => { select.current = props.onSelect ?? useReplay.getState().select }, [props.onSelect])
  useEffect(() => { currentSelection.current = selection }, [selection])
  useEffect(() => {
    if (!container.current) return
    setLoaded(false); setError('')
    let map: LibreMap
    try {
      map = new maplibregl.Map({ container: container.current, center: [-73.9932, 40.752], zoom: 14.7, locale: { 'NavigationControl.ZoomIn': 'Phóng to', 'NavigationControl.ZoomOut': 'Thu nhỏ', 'AttributionControl.ToggleAttribution': 'Thông tin bản đồ' }, minZoom: 12, maxZoom: 19, pitch: 0,
        style: { version: 8, sources: { osm: { type: 'raster', tiles: ['https://tile.openstreetmap.org/{z}/{x}/{y}.png'], tileSize: 256,
          attribution: '© <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap</a> — những người đóng góp', maxzoom: 19 } },
          layers: [{ id: 'background', type: 'background', paint: { 'background-color': '#eff3ed' } }, { id: 'basemap', type: 'raster', source: 'osm',
            paint: { 'raster-saturation': -0.85, 'raster-contrast': -0.12, 'raster-opacity': 0.85 } }] }, attributionControl: false })
      mapRef.current = map
      map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-right')
      map.addControl(new maplibregl.AttributionControl({ compact: true }), 'bottom-right')
      map.on('error', () => setError('Không tải được bản đồ nền. Hình học mạng đường đã xác minh vẫn hiển thị.'))
      map.on('load', () => {
        if(liveMode&&area.mask){
          map.addSource('city-context',{type:'geojson',data:area.mask})
          map.addLayer({id:'city-context-mask',type:'fill',source:'city-context',paint:{'fill-color':'#dce5df','fill-opacity':0.92}})
        }
        // Preserve composite string IDs through GeoJSON tiling; numeric coercion
        // would otherwise lose the v/key portions of an edge identity.
        map.addSource('roads', { type: 'geojson', promoteId: 'edge_id', data: geo({ ...graph,
          features: graph.features.map(f => ({ ...f, properties: { ...f.properties, edge_id: f.id } })) }) })
        map.addLayer({ id: 'road-lines', type: 'line', source: 'roads', paint: { 'line-color': '#7c9a8b', 'line-width': 1.3, 'line-opacity': 0.42 } })
        map.addLayer({ id: 'road-hit', type: 'line', source: 'roads', paint: { 'line-width': 12, 'line-opacity': 0 } })
        map.addLayer({ id: 'road-congested', type: 'line', source: 'roads', filter: ['in', ['get', 'edge_id'], ['literal', []]], paint: { 'line-color': '#cf8a25', 'line-width': 7, 'line-opacity': 0.75 } })
        map.addLayer({ id: 'road-blocked', type: 'line', source: 'roads', filter: ['in', ['get', 'edge_id'], ['literal', []]], paint: { 'line-color': '#b84943', 'line-width': 7, 'line-opacity': 0.9, 'line-dasharray': [1.5,1.5] } })
        map.addSource('routes', { type: 'geojson', data: empty })
        map.addLayer({ id: 'route-halo', type: 'line', source: 'routes', filter: ['==', '$type', 'LineString'], layout: { 'line-join': 'round', 'line-cap': 'round' }, paint: { 'line-color': '#fff', 'line-width': 7, 'line-opacity': 0.6 } })
        map.addLayer({ id: 'route-lines', type: 'line', source: 'routes', filter: ['==', '$type', 'LineString'], layout: { 'line-join': 'round', 'line-cap': 'round' },
          paint: { 'line-color': ['get', 'color'], 'line-width': ['case', ['get', 'selected'], 5, 3], 'line-opacity': ['get', 'opacity'] } })
        map.addLayer({ id: 'road-hover', type: 'line', source: 'roads', filter: ['in', ['id'], ['literal', []]],
          paint: { 'line-color': '#557d6b', 'line-width': 3, 'line-opacity': 0.5 } })
        map.addLayer({ id: 'road-selected', type: 'line', source: 'roads', filter: ['==', ['get', 'edge_id'], ''],
          paint: { 'line-color': '#3273b5', 'line-width': 5, 'line-opacity': 0.95 } })
        const edgeIds = new Set(graph.features.map(f => f.id))
        const hits = (point: maplibregl.Point) => {
          const features = map.queryRenderedFeatures(point, { layers: ['route-lines', 'road-hit'] })
          const trip = features.find(f => f.layer.id === 'route-lines' && f.properties?.trip_id)?.properties.trip_id
          const roads = [...new Set(features.filter(f => f.layer.id === 'road-hit').map(f => String(f.properties?.edge_id ?? f.id)).filter(id => edgeIds.has(id)))].sort()
          return { trip, roads }
        }
        map.on('click', e => {
          const { trip, roads } = hits(e.point)
          if (trip && !e.originalEvent?.altKey) select.current({ kind: 'trip', id: String(trip) })
          else if (roads.length) select.current({ kind: 'road', id: roads.length === 1 ? roads[0] : null, candidateIds: roads })
          else if (liveMode || currentSelection.current?.kind === 'road') select.current(null)
        })
        map.on('mousemove', e => {
          const { trip, roads } = hits(e.point)
          map.getCanvas().style.cursor = trip || roads.length ? 'pointer' : ''
          map.setFilter('road-hover', ['in', ['id'], ['literal', trip && !e.originalEvent?.altKey ? [] : roads]])
        })
        map.on('mouseout', () => {
          map.getCanvas().style.cursor = ''
          map.setFilter('road-hover', ['in', ['id'], ['literal', []]])
        })
        for (const location of locations.features) {
          const coords = location.geometry.coordinates as number[], isDepot = location.properties.role === 'depot'
          const el = document.createElement('button'); el.className = `location-marker ${isDepot ? 'depot-marker' : 'shop-marker'}`
          el.textContent = isDepot ? 'D' : '·'; el.setAttribute('aria-label', `${isDepot ? 'Kho' : 'Cửa hàng'} ${location.id}`)
          el.title = String(location.properties.name); el.onclick = e => { e.stopPropagation(); select.current({ kind: 'shop', id: location.id }) }
          shopMarkers.current.set(location.id, new maplibregl.Marker({ element: el }).setLngLat([coords[0], coords[1]]).addTo(map))
        }
        map.fitBounds(liveMode?area.bounds:[[-74.011, 40.7385], [-73.9754, 40.7655]], { padding: 44, duration: 0 })
        setLoaded(true)
      })
    } catch { setError('Không thể hiển thị bản đồ. Trình duyệt cần hỗ trợ WebGL để vẽ mạng đường.'); return }
    const observer = new ResizeObserver(() => map.resize()); observer.observe(container.current)
    const shops = shopMarkers.current, ships = shipMarkers.current, effects=effectMarkers.current
    routeSignature.current='';effectSignature.current='';releasedTasks.current=null;previousLive.current=null
    return () => { observer.disconnect(); shops.forEach(m => m.remove()); ships.forEach(m => m.remove()); effects.forEach(m=>m.remove());shops.clear(); ships.clear();effects.clear(); map.remove(); mapRef.current = null }
  }, [graph, locations, liveMode,area])

  useEffect(() => {
    if (!loaded || !mapRef.current) return
    const selected = selectedEntities(snapshot, selection)
    const selectedTrip = snapshot?.trips.find(t => t.trip_id === selected.tripId)
    const selectedShip = selected.shipperId
    const features = (routes?.features ?? []).map(f => {
      const ship = String(f.properties.shipper_id), trip = String(f.properties.trip_id)
      const active = snapshot?.trips.find(t => t.trip_id === trip)?.status !== 'COMPLETED'
      const selected = selectedTrip ? selectedTrip.trip_id === trip : selectedShip ? selectedShip === ship : false
      return { ...f, properties: { ...f.properties, color: shipColor(ship), selected, opacity: (selectedShip || selectedTrip) && !selected ? 0.09 : active ? 0.85 : 0.24 } }
    })
    const signature=JSON.stringify(features)
    if(signature!==routeSignature.current){(mapRef.current.getSource('routes') as GeoJSONSource).setData(geo({ type: 'FeatureCollection', features }));routeSignature.current=signature}
    const newTasks=new Set((snapshot?.tasks??[]).filter(t=>releasedTasks.current&&!releasedTasks.current.has(t.task_id)).map(t=>t.shop_id))
    for (const [id, marker] of shopMarkers.current) {
      const el = marker.getElement(), tasks = snapshot?.tasks.filter(t => t.shop_id === id) ?? []
      const depot = id === 'depot'
      const parked = snapshot?.shippers.filter(s => s.current_location === id).length ?? 0
      const pending = tasks.some(t => t.status === 'PENDING'), assigned = tasks.some(t => t.status === 'ASSIGNED'), picked = tasks.some(t => t.pickup_completed && !t.depot_unloaded)
      el.dataset.status = depot ? 'depot' : pending ? 'pending' : assigned ? 'assigned' : picked ? 'picked' : tasks.length ? 'unloaded' : 'empty'
      el.classList.toggle('is-selected', selected.shopId === id)
      if(liveMode&&newTasks.has(id)&&!reducedMotion())el.animate?.([{outline:'2px solid #327b66',outlineOffset:'1px'},{outline:'2px solid transparent',outlineOffset:'8px'}],{duration:650})
      if (!depot) el.textContent = pending ? '◷' : assigned ? '↗' : picked ? '✓' : tasks.length ? '✓✓' : '·'
      if (depot) el.dataset.parked = String(parked)
      el.setAttribute('aria-label', depot ? `Kho · ${parked} ${liveMode?'xe':'nhân viên'} có mặt` : `${liveMode?sandboxName(id):shortId(id)} · ${tasks.length} ${liveMode?'đơn lấy hàng':'nhiệm vụ'} đã công bố`)
    }
    releasedTasks.current=new Set(snapshot?.tasks.map(t=>t.task_id)??[])
    const present = new Set(snapshot?.shippers.map(s => s.shipper_id) ?? [])
    for (const [id, marker] of shipMarkers.current) if (!present.has(id)) { marker.remove(); shipMarkers.current.delete(id) }
    for (const ship of snapshot?.shippers ?? []) {
      let marker = shipMarkers.current.get(ship.shipper_id)
      if (!marker) {
        const el = document.createElement('button'); el.className = 'shipper-marker'; el.style.setProperty('--ship-color', shipColor(ship.shipper_id))
        el.textContent = ship.shipper_id.match(/\d+$/)?.[0] ?? 'S'
        el.onclick = e => { e.stopPropagation(); select.current({ kind: 'shipper', id: ship.shipper_id }) }
        marker = new maplibregl.Marker({ element: el, subpixelPositioning:liveMode }).setLngLat(ship.position.coordinates).addTo(mapRef.current); shipMarkers.current.set(ship.shipper_id, marker)
      }
      if(!liveMode)marker.setLngLat(ship.position.coordinates)
      const incident=props.shipperEffects?.find(e=>e.shipper_id===ship.shipper_id)
      marker.getElement().textContent=incident?'⚠':ship.shipper_id.match(/\d+$/)?.[0]??'S'
      marker.getElement().classList.toggle('is-unavailable',!!incident)
      marker.getElement().dataset.incidentPhase=incident?.phase??''
      marker.getElement().dataset.shipperId=ship.shipper_id
      marker.getElement().title = `${liveMode?sandboxName(ship.shipper_id):shortId(ship.shipper_id)} · ${liveMode?shipperStatus(ship,incident).label:stateLabel(ship.state)} · ${ship.current_load_parcels}/${ship.capacity_parcels} kiện`
      marker.getElement().setAttribute('aria-label', marker.getElement().title)
      if(incident&&!liveMode){marker.getElement().title+=` · ${shipperPhaseLabel(incident.phase)}`;marker.getElement().setAttribute('aria-label',marker.getElement().title)}
      marker.getElement().classList.toggle('is-selected', selectedShip === ship.shipper_id)
      // Depot-coincident vehicles are represented by a count on the depot pin.
      // Their actual coordinates remain unchanged; fleet cards select each unit.
      marker.getElement().style.display = ship.current_location === 'depot' && selectedShip !== ship.shipper_id ? 'none' : ''
    }
  }, [snapshot, routes, selection, loaded, props.shipperEffects,liveMode])

  useEffect(()=>{
    if(!loaded||!liveMode)return
    const next=liveSession,old=previousLive.current
    previousLive.current=next??null
    if(!next){onPresentingChange?.(false);return}
    const start=old?.snapshot.elapsed_simulation_seconds??0,end=next.snapshot.elapsed_simulation_seconds
    const tracks=old?.id===next.id&&end>start?next.snapshot.shippers.map(ship=>{
      const before=old.snapshot.shippers.find(s=>s.shipper_id===ship.shipper_id)
      return {ship,track:before?motionTrack(before,ship,old,next,roads):null}
    }):[]
    const animate=tracks.length>0&&tracks.every(t=>!!t.track)&&tracks.some(t=>t.track!.segments.length>0)&&!reducedMotion()&&!document.hidden
    let frame=0,origin:number|undefined
    const duration=playing?200:450
    const final=()=>{
      for(const ship of next.snapshot.shippers){const marker=shipMarkers.current.get(ship.shipper_id);if(!marker)continue;marker.setLngLat(ship.position.coordinates)
        marker.getElement().style.display=ship.current_location==='depot'&&currentSelection.current?.id!==ship.shipper_id?'none':''
        const effect=next.shipper_overlay.shippers.find(e=>e.shipper_id===ship.shipper_id)
        marker.getElement().classList.toggle('is-unavailable',!!effect);marker.getElement().textContent=effect?'⚠':ship.shipper_id.match(/\d+$/)?.[0]??'S'
        marker.getElement().dataset.incidentPhase=effect?.phase??''
      }
      if(liveClock.current){liveClock.current.textContent=nyTime(next.snapshot.at);liveClock.current.dataset.presenting='false';liveClock.current.dataset.simulationAt=next.snapshot.at}
      onPresentingChange?.(false)
    }
    if(!animate){final();return}
    if(liveClock.current){liveClock.current.textContent=nyTime(old!.snapshot.at);liveClock.current.dataset.simulationAt=old!.snapshot.at;liveClock.current.dataset.presenting='true'}
    onPresentingChange?.(true)
    const tick=(now:number)=>{
      origin??=now
      const fraction=Math.min(1,(now-origin)/duration),seconds=start+(end-start)*fraction
      const stamp=Date.parse(next.snapshot.at)-(end-seconds)*1000
      for(const {ship,track} of tracks){const marker=shipMarkers.current.get(ship.shipper_id);if(!marker||!track)continue
        marker.setLngLat(trackPoint(track,seconds,roads))
        if(track.segments.length)marker.getElement().style.display=''
        const incident=next.shipper_events.some(e=>e.shipper_id===ship.shipper_id&&e.applied_at&&Date.parse(e.applied_at)<=stamp&&(!e.expired_at||Date.parse(e.expired_at)>stamp))
        marker.getElement().classList.toggle('is-unavailable',incident)
        marker.getElement().textContent=incident?'⚠':ship.shipper_id.match(/\d+$/)?.[0]??'S'
        const lastStop=next.events.filter(e=>e.shipper_id===ship.shipper_id&&e.event==='SHIPPER_STOPPED'&&Number(e.elapsed_seconds)<=seconds).at(-1)
        const lastRecovery=next.events.filter(e=>e.shipper_id===ship.shipper_id&&e.event==='SHIPPER_RECOVERED'&&Number(e.elapsed_seconds)<=seconds).at(-1)
        const moving=track.segments.some(s=>seconds>=s.start&&seconds<s.end)
        const stopped=lastStop&&(!lastRecovery||Number(lastStop.elapsed_seconds)>Number(lastRecovery.elapsed_seconds))
        marker.getElement().dataset.incidentPhase=incident?(moving?'stopping_at_node':stopped?'stopped':'finishing_service'):''
      }
      if(liveClock.current){liveClock.current.textContent=nyTime(stamp);liveClock.current.dataset.presenting='true';liveClock.current.dataset.simulationAt=new Date(stamp).toISOString()}
      if(fraction<1)frame=requestAnimationFrame(tick);else final()
    }
    frame=requestAnimationFrame(tick)
    const finishHidden=()=>{if(document.hidden){cancelAnimationFrame(frame);final()}}
    document.addEventListener('visibilitychange',finishHidden)
    return ()=>{cancelAnimationFrame(frame);document.removeEventListener('visibilitychange',finishHidden)}
  },[liveSession,playing,onPresentingChange,loaded,liveMode,roads])

  useEffect(()=>{
    if(!loaded||!liveMode||!selection?.id||!mapRef.current)return
    const m=mapRef.current,{snapshot,routes}=latest.current
    const point=selection.kind==='shipper'?snapshot?.shippers.find(s=>s.shipper_id===selection.id)?.position.coordinates:
      selection.kind==='shop'?locations.features.find(f=>f.id===selection.id)?.geometry.coordinates:
      selection.kind==='road'?roads.get(selection.id)&&onRoad(roads.get(selection.id)!,0.5):
      selection.kind==='trip'?routes?.features.find(f=>f.properties.trip_id===selection.id)?.geometry.coordinates:undefined
    if(Array.isArray(point)&&typeof point[0]==='number')m.easeTo({center:point as [number,number],duration:reducedMotion()?0:300})
  },[selection,loaded,liveMode,locations,roads])

  useEffect(() => {
    if (loaded) mapRef.current?.setFilter('road-selected', ['==', ['get', 'edge_id'], selection?.kind === 'road' ? selection.id ?? '' : ''])
  }, [selection, loaded])

  useEffect(() => {
    if (!loaded) return
    const signature=JSON.stringify(props.roadEffects??[])
    if(effectSignature.current===signature)return
    effectSignature.current=signature
    mapRef.current?.setFilter('road-blocked', ['in', ['get', 'edge_id'], ['literal', (props.roadEffects ?? []).filter(e => e.blocked).map(e => e.edge_id)]])
    mapRef.current?.setFilter('road-congested', ['in', ['get', 'edge_id'], ['literal', (props.roadEffects ?? []).filter(e => e.multiplier > 1).map(e => e.edge_id)]])
    const active=new Set((props.roadEffects??[]).map(e=>e.edge_id))
    for(const [id,marker] of effectMarkers.current)if(!active.has(id)){marker.remove();effectMarkers.current.delete(id)}
    for(const effect of props.roadEffects??[]){const line=roads.get(effect.edge_id);if(!line)continue
      let marker=effectMarkers.current.get(effect.edge_id)
      if(!marker){const el=document.createElement('span');el.className='road-effect-marker';el.setAttribute('aria-hidden','true');marker=new maplibregl.Marker({element:el,offset:[0,-11]}).setLngLat(onRoad(line,0.5)).addTo(mapRef.current!);effectMarkers.current.set(effect.edge_id,marker)}
      marker.getElement().textContent=effect.blocked?'⊘':'≋';marker.getElement().dataset.effect=effect.blocked?'blocked':'congested'
    }
  }, [props.roadEffects,loaded,roads])

  useEffect(() => {
    if (!loaded) return
    mapRef.current?.setPaintProperty('road-lines', 'line-opacity', network ? 0.42 : 0)
    mapRef.current?.setLayoutProperty('road-hit', 'visibility', network ? 'visible' : 'none')
    mapRef.current?.setFilter('road-hover', ['in', ['id'], ['literal', []]])
  }, [network, loaded])

  useEffect(()=>{
    if(loaded&&liveMode&&area.mask)mapRef.current?.setPaintProperty('city-context-mask','fill-opacity',contextVisible?0:0.92)
  },[contextVisible,loaded,liveMode,area])

  const clock=liveMode?<div className={`live-map-clock ${clockTarget!==undefined?'is-docked':''}`}><span>{liveSession?liveSession.status==='finished'?'Đã kết thúc':liveSession.status==='failed'?'Phiên gặp lỗi':liveSession.status==='resource_limit'?'Đã đạt giới hạn':playing?'Đang chạy':'Tạm dừng':'Đang chuẩn bị'} · New York</span><time ref={liveClock} data-testid="map-simulation-clock">{liveSession?nyTime(liveSession.snapshot.at):'--:--:--'}</time></div>:null

  return <div className="map-shell">
    <div ref={container} className="map-canvas" data-testid="operations-map" data-ready={loaded} aria-label="Bản đồ vận hành Midtown Manhattan" />
    {clockTarget!==undefined?(clockTarget&&clock&&createPortal(clock,clockTarget)):clock}
    <div className="map-top"><div className="map-caption"><span className="status-dot"/> MIDTOWN MANHATTAN <span className="map-caption-small">Mạng đường 2D</span></div>
      <div className="map-buttons">{liveMode&&<button aria-label="Hiện vùng xung quanh" aria-pressed={contextVisible} title="Hiện/ẩn thành phố bên ngoài vùng mô phỏng" className={contextVisible?'':'active'} onClick={()=>setContextVisible(v=>!v)}><span aria-hidden="true">◎</span></button>}<button aria-label="Ẩn/hiện mạng đường" title="Mạng đường làm việc" className={network ? 'active' : ''} onClick={() => setNetwork(v => !v)}><Layers2 size={17}/></button><button aria-label="Xem toàn bộ mạng đường Manhattan" onClick={() => mapRef.current?.fitBounds(liveMode?area.bounds:[[-74.011, 40.7385], [-73.9754, 40.7655]], { padding: 44, ...(liveMode?{duration:reducedMotion()?0:300}:{}) })}><LocateFixed size={17}/></button></div></div>
    {error && <div className="map-notice" role="status">{error}</div>}
    <div className="map-bottom"><span className="map-footnote">{liveMode?'Bấm vào xe, cửa hàng hoặc đường để xem chi tiết.':'Nội suy vị trí trên cạnh đường · không phải GPS'}{props.roadEffects && ' · Alt + bấm để chọn đường dưới tuyến xe'}</span><div className="map-legend"><span><i className="legend-depot">D</i> Kho</span><span><i className="legend-shop">◷</i> {liveMode?'Có đơn lấy hàng':'Nhiệm vụ đã công bố'}</span><span><i className="legend-ship">1</i> {liveMode?'Xe thu gom':'Nhân viên'}</span></div></div>
  </div>
})
