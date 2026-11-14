import { memo, useEffect, useRef, useState } from 'react'
import * as maplibregl from 'maplibre-gl'
import type { GeoJSONSource, Map as LibreMap } from 'maplibre-gl'
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url'
import type { FeatureCollection, Geometry } from 'geojson'
import { LocateFixed, Layers2 } from 'lucide-react'
import type { GeoCollection, Snapshot } from '@/api/client'
import { shipColor, shortId, stateLabel } from '@/lib/format'
import { useReplay, selectedEntities, type Selection } from '@/state/replay'

type Props = { graph: GeoCollection; locations: GeoCollection; snapshot: Snapshot | null; routes: GeoCollection | null; selection: Selection }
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
  const [loaded, setLoaded] = useState(false), [error, setError] = useState(''), [network, setNetwork] = useState(true)
  const { graph, locations, snapshot, routes, selection } = props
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
        map.addSource('roads', { type: 'geojson', data: geo(graph) })
        map.addLayer({ id: 'road-lines', type: 'line', source: 'roads', paint: { 'line-color': '#7c9a8b', 'line-width': 1.3, 'line-opacity': 0.42 } })
        map.addSource('routes', { type: 'geojson', data: empty })
        map.addLayer({ id: 'route-halo', type: 'line', source: 'routes', filter: ['==', '$type', 'LineString'], layout: { 'line-join': 'round', 'line-cap': 'round' }, paint: { 'line-color': '#fff', 'line-width': 7, 'line-opacity': 0.6 } })
        map.addLayer({ id: 'route-lines', type: 'line', source: 'routes', filter: ['==', '$type', 'LineString'], layout: { 'line-join': 'round', 'line-cap': 'round' },
          paint: { 'line-color': ['get', 'color'], 'line-width': ['case', ['get', 'selected'], 5, 3], 'line-opacity': ['get', 'opacity'] } })
        map.on('click', 'route-lines', e => {
          const trip = e.features?.[0]?.properties?.trip_id
          if (trip) useReplay.getState().select({ kind: 'trip', id: String(trip) })
        })
        for (const location of locations.features) {
          const coords = location.geometry.coordinates as number[], isDepot = location.properties.role === 'depot'
          const el = document.createElement('button'); el.className = `location-marker ${isDepot ? 'depot-marker' : 'shop-marker'}`
          el.textContent = isDepot ? 'D' : '·'; el.setAttribute('aria-label', `${isDepot ? 'Kho' : 'Cửa hàng'} ${location.id}`)
          el.title = String(location.properties.name); el.onclick = e => { e.stopPropagation(); useReplay.getState().select({ kind: 'shop', id: location.id }) }
          shopMarkers.current.set(location.id, new maplibregl.Marker({ element: el }).setLngLat([coords[0], coords[1]]).addTo(map))
        }
        map.fitBounds([[-74.011, 40.7385], [-73.9754, 40.7655]], { padding: 44, duration: 0 })
        setLoaded(true)
      })
    } catch { setError('Không thể hiển thị bản đồ. Trình duyệt cần hỗ trợ WebGL để vẽ mạng đường.'); return }
    const observer = new ResizeObserver(() => map.resize()); observer.observe(container.current)
    const shops = shopMarkers.current, ships = shipMarkers.current
    return () => { observer.disconnect(); shops.forEach(m => m.remove()); ships.forEach(m => m.remove()); shops.clear(); ships.clear(); map.remove(); mapRef.current = null }
  }, [graph, locations])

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
    ;(mapRef.current.getSource('routes') as GeoJSONSource).setData(geo({ type: 'FeatureCollection', features }))
    for (const [id, marker] of shopMarkers.current) {
      const el = marker.getElement(), tasks = snapshot?.tasks.filter(t => t.shop_id === id) ?? []
      const depot = id === 'depot'
      const parked = snapshot?.shippers.filter(s => s.current_location === id).length ?? 0
      const pending = tasks.some(t => t.status === 'PENDING'), assigned = tasks.some(t => t.status === 'ASSIGNED'), picked = tasks.some(t => t.pickup_completed && !t.depot_unloaded)
      el.dataset.status = depot ? 'depot' : pending ? 'pending' : assigned ? 'assigned' : picked ? 'picked' : tasks.length ? 'unloaded' : 'empty'
      el.classList.toggle('is-selected', selected.shopId === id)
      if (!depot) el.textContent = pending ? '◷' : assigned ? '↗' : picked ? '✓' : tasks.length ? '✓✓' : '·'
      if (depot) el.dataset.parked = String(parked)
      el.setAttribute('aria-label', depot ? `Kho · ${parked} nhân viên có mặt` : `${shortId(id)} · ${tasks.length} nhiệm vụ đã công bố`)
    }
    const present = new Set(snapshot?.shippers.map(s => s.shipper_id) ?? [])
    for (const [id, marker] of shipMarkers.current) if (!present.has(id)) { marker.remove(); shipMarkers.current.delete(id) }
    for (const ship of snapshot?.shippers ?? []) {
      let marker = shipMarkers.current.get(ship.shipper_id)
      if (!marker) {
        const el = document.createElement('button'); el.className = 'shipper-marker'; el.style.setProperty('--ship-color', shipColor(ship.shipper_id))
        el.textContent = ship.shipper_id.match(/\d+$/)?.[0] ?? 'S'
        el.onclick = e => { e.stopPropagation(); useReplay.getState().select({ kind: 'shipper', id: ship.shipper_id }) }
        marker = new maplibregl.Marker({ element: el }).setLngLat(ship.position.coordinates).addTo(mapRef.current); shipMarkers.current.set(ship.shipper_id, marker)
      }
      marker.setLngLat(ship.position.coordinates)
      marker.getElement().title = `${shortId(ship.shipper_id)} · ${stateLabel(ship.state)} · ${ship.current_load_parcels}/${ship.capacity_parcels} kiện`
      marker.getElement().setAttribute('aria-label', marker.getElement().title)
      marker.getElement().classList.toggle('is-selected', selectedShip === ship.shipper_id)
      // Depot-coincident vehicles are represented by a count on the depot pin.
      // Their actual coordinates remain unchanged; fleet cards select each unit.
      marker.getElement().style.display = ship.current_location === 'depot' && selectedShip !== ship.shipper_id ? 'none' : ''
    }
  }, [snapshot, routes, selection, loaded])

  useEffect(() => { if (loaded) mapRef.current?.setPaintProperty('road-lines', 'line-opacity', network ? 0.42 : 0) }, [network, loaded])

  return <div className="map-shell">
    <div ref={container} className="map-canvas" data-testid="operations-map" data-ready={loaded} aria-label="Bản đồ vận hành Midtown Manhattan" />
    <div className="map-top"><div className="map-caption"><span className="status-dot"/> MIDTOWN MANHATTAN <span className="map-caption-small">Mạng đường 2D</span></div>
      <div className="map-buttons"><button aria-label="Ẩn/hiện mạng đường" title="Mạng đường làm việc" className={network ? 'active' : ''} onClick={() => setNetwork(v => !v)}><Layers2 size={17}/></button><button aria-label="Xem toàn bộ mạng đường Manhattan" onClick={() => mapRef.current?.fitBounds([[-74.011, 40.7385], [-73.9754, 40.7655]], { padding: 44 })}><LocateFixed size={17}/></button></div></div>
    {error && <div className="map-notice" role="status">{error}</div>}
    <div className="map-bottom"><span className="map-footnote">Nội suy vị trí trên cạnh đường · không phải GPS</span><div className="map-legend"><span><i className="legend-depot">D</i> Kho</span><span><i className="legend-shop">◷</i> Nhiệm vụ đã công bố</span><span><i className="legend-ship">1</i> Nhân viên</span></div></div>
  </div>
})
