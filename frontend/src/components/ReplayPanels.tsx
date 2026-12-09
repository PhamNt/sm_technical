import { useEffect, useState } from 'react'
import { ArrowUpRight, Check, ChevronLeft, ChevronRight, Clock3, LoaderCircle, Package, Pause, Play, RotateCcw, Truck, Warehouse, X } from 'lucide-react'
import { api, type GeoCollection, type Metrics, type RunResult, type Scenario } from '@/api/client'
import { RoadInspector } from './RoadInspector'
import { useReplay } from '@/state/replay'
import { duration, number, nyTime, shipColor, shortId, stateLabel, tripStateLabel, eventLabel, provenanceLabel, errorLabel } from '@/lib/format'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'

export function LiveMetrics() {
  const snapshot = useReplay(s => s.snapshot), m = snapshot?.metrics
  const pending = snapshot?.tasks.filter(t => t.status === 'PENDING').length, assigned = snapshot?.tasks.filter(t => t.status === 'ASSIGNED').length
  const items = [
    ['Nhiệm vụ đã công bố', m?.released_tasks, m ? `${pending} chờ xử lý · ${assigned} đã phân công` : 'Tại thời điểm phát lại', Package],
    ['Đã lấy hàng', m?.pickup_completed_tasks, m ? `${m.on_time_pickup_tasks} đúng hạn · ${m.late_pickup_tasks} trễ` : 'Hoàn tất lấy hàng tại cửa hàng', Check],
    ['Kiện hàng trên xe', m?.onboard_parcels, 'Tổng số kiện đang trên đội xe', Truck],
    ['Đã dỡ hàng tại kho', m?.depot_unloaded_parcels, 'Số kiện đã hoàn tất dỡ tại kho', Warehouse],
    ['Độ trễ lấy hàng', m ? duration(m.pickup_lateness_seconds) : null, 'Tích lũy · các lần lấy hàng đã hoàn tất', Clock3],
    ['Di chuyển thực tế', m ? duration(m.executed_travel_seconds) : null, m ? `${number(m.executed_distance_meters / 1000)} km đã đi` : 'Đã thực hiện đến thời điểm đang xem', ArrowUpRight],
  ] as const
  return <section className="metrics-grid" aria-label="Chỉ số tại thời điểm đang xem">{items.map(([title, value, note, Icon]) => <article className="metric-card" key={title}><div className="metric-label">{title}<Icon size={15}/></div><div className="metric-value">{value ?? '—'}</div><div className="metric-note">{note}</div></article>)}</section>
}

export function Timeline({ scenario }: { scenario?: Scenario }) {
  const playhead = useReplay(s => s.playhead), playing = useReplay(s => s.playing), speed = useReplay(s => s.speed)
  const snapshot = useReplay(s => s.snapshot), job = useReplay(s => s.job), busy = useReplay(s => s.busy), times = useReplay(s => s.eventTimes)
  const start = scenario ? Date.parse(scenario.start_time) : 0, end = scenario ? Date.parse(scenario.horizon) : 1
  const ready = job?.status === 'ready' && !!snapshot, current = Math.max(start, Math.min(end, playhead || start))
  const step = (direction: number) => {
    const next = direction > 0 ? times.find(t => t > current + .01) : times.findLast(t => t < current - .01)
    if (next !== undefined) useReplay.getState().seek(next)
  }
  return <section className="timeline" aria-label="Điều khiển phát lại"><div className="timeline-main">
    <Button variant="outline" size="icon" aria-label="Phát lại từ đầu" disabled={!ready} onClick={() => useReplay.getState().seek(start)}><RotateCcw size={16}/></Button>
    <Button className="play-button" size="icon" aria-label={playing ? 'Tạm dừng phát lại' : 'Bắt đầu phát lại'} disabled={!ready || current >= end} onClick={useReplay.getState().togglePlay}>{playing ? <Pause size={17}/> : <Play size={17}/>}</Button>
    <Button variant="ghost" size="icon" aria-label="Sự kiện trước" disabled={!ready || current <= start} onClick={() => step(-1)}><ChevronLeft size={17}/></Button>
    <Button variant="ghost" size="icon" aria-label="Sự kiện tiếp" disabled={!ready || current >= end} onClick={() => step(1)}><ChevronRight size={17}/></Button>
    <div className="time-now"><strong>{scenario ? nyTime(current) : '--:--:--'}</strong><span>New York · 04/03/2019</span></div>
    <div className="timeline-range"><input aria-label="Dòng thời gian phát lại" type="range" min={start} max={end} step={1000} value={current} disabled={!ready} onChange={e => useReplay.getState().seek(Number(e.target.value))}/><div><span>08:00</span><span>11:00</span><span>14:00</span><span>17:00</span></div></div>
    <label className="speed-control"><span>Tốc độ</span><select aria-label="Tốc độ phát lại" value={speed} onChange={e => useReplay.getState().setSpeed(Number(e.target.value))}>{[1, 5, 15, 30].map(x => <option value={x} key={x}>{x}×</option>)}</select></label>
  </div><div className="timeline-foot"><span>{speed} giây mô phỏng / giây thực</span><span>{busy && <LoaderCircle size={12} className="spin"/>}{snapshot ? `Trạng thái ${nyTime(snapshot.at)}${snapshot.finished ? ' · đã đến giờ kết thúc' : ''}` : 'Chuẩn bị dữ liệu đã xác minh để bắt đầu'}</span></div></section>
}

export function FleetPanel({ graph }: { graph?: GeoCollection }) {
  const snapshot = useReplay(s => s.snapshot), selection = useReplay(s => s.selection), events = useReplay(s => s.events), routes = useReplay(s => s.routes)
  const [tab, setTab] = useState<'fleet' | 'trips' | 'events'>('fleet')
  if (selection?.kind === 'road') return <RoadInspector graph={graph ?? { type: 'FeatureCollection', features: [] }} selection={selection}/>
  if (selection && selection.kind !== 'task' && snapshot) {
    const ship = selection.kind === 'shipper' ? snapshot.shippers.find(s => s.shipper_id === selection.id) : undefined
    const trip = selection.kind === 'trip' ? snapshot.trips.find(t => t.trip_id === selection.id) : ship ? snapshot.trips.find(t => t.trip_id === ship.active_trip) : undefined
    const related = selection.kind === 'shop' ? snapshot.tasks.filter(t => t.shop_id === selection.id) : snapshot.tasks.filter(t => trip?.task_ids.includes(t.task_id))
    const isDepot = selection.kind === 'shop' && selection.id === 'depot'
    const parked = snapshot.shippers.filter(s => s.current_location === 'depot')
    const currentLeg = routes?.features.filter(f => f.properties.shipper_id === ship?.shipper_id).at(-1)
    return <aside className="fleet-panel inspector"><div className="panel-heading"><div><span className="eyebrow">CHI TIẾT</span><h3>{shortId(selection.id)}</h3></div><Button variant="ghost" size="icon" aria-label="Đóng chi tiết" onClick={() => useReplay.getState().select(null)}><X size={16}/></Button></div>
      {ship && <><div className="inspector-state"><span style={{ background: shipColor(ship.shipper_id) }}/><strong>{stateLabel(ship.state)}</strong></div><dl className="detail-list"><div><dt>Hàng trên xe</dt><dd>{ship.current_load_parcels} / {ship.capacity_parcels} kiện</dd></div><div><dt>Sức chứa còn lại</dt><dd>{ship.capacity_parcels - ship.current_load_parcels} kiện</dd></div><div><dt>Vị trí hiện tại / điểm đến</dt><dd>{ship.current_location ? shortId(ship.current_location) : currentLeg ? shortId(String(currentLeg.properties.destination_location_id)) : 'Đang trên đường'}</dd></div><div><dt>Cơ sở vị trí</dt><dd>{ship.position.basis === 'road_node' ? 'Nút đường' : 'Nội suy vị trí trên cạnh đường'}</dd></div></dl></>}
      {trip && <div className="selected-trip"><Badge variant="outline">{tripStateLabel(trip.status)}</Badge><h4>{shortId(trip.trip_id)}</h4><p>{number(trip.executed_distance_meters / 1000)} km · {duration(trip.executed_travel_seconds)} di chuyển</p><p>Dự báo dỡ hàng lúc {nyTime(trip.predicted_unloaded_at)}</p></div>}
      {isDepot && <dl className="detail-list"><div><dt>Đã dỡ hàng tại kho</dt><dd>{snapshot.metrics.depot_unloaded_parcels} kiện</dd></div><div><dt>Hàng trên xe tại kho, chưa dỡ</dt><dd>{parked.reduce((q, s) => q + s.current_load_parcels, 0)} kiện</dd></div></dl>}
      <div className="panel-section-title">{isDepot ? 'Xe đang tại kho' : 'Nhiệm vụ đã công bố'} <span>{isDepot ? parked.length : related.length}</span></div>
      <div className="task-list">{isDepot ? parked.map(s => <button className="trip-row" key={s.shipper_id} onClick={() => useReplay.getState().select({ kind: 'shipper', id: s.shipper_id })}><strong>{shortId(s.shipper_id)}</strong><span>{stateLabel(s.state)} · {s.current_load_parcels}/{s.capacity_parcels} kiện</span></button>) : related.length ? related.map(t => <div className="task-item" key={t.task_id}><div><strong>{shortId(t.task_id)}</strong><Badge variant="outline">{t.depot_unloaded ? 'đã dỡ hàng tại kho' : stateLabel(t.status)}</Badge></div><p>{t.quantity_parcels} kiện · {shortId(t.shop_id)}</p><p>Sẵn sàng {nyTime(t.ready_time)} · hạn lấy {nyTime(t.deadline)}</p>{t.pickup_completed && <p className="success-text">Lấy hàng {nyTime(t.pickup_completed_at!)} · {t.depot_unloaded ? 'đã dỡ hàng tại kho' : 'chưa dỡ hàng tại kho'}</p>}</div>) : <div className="empty-small">Chưa có nhiệm vụ được công bố tại vị trí này.</div>}</div>
    </aside>
  }
  return <aside className="fleet-panel"><div className="panel-heading"><h3>Vận hành</h3><Badge variant="outline">{snapshot?.shippers.length ?? '—'} nhân viên</Badge></div><div className="panel-tabs">{(['fleet', 'trips', 'events'] as const).map(t => <button className={tab === t ? 'selected' : ''} key={t} onClick={() => setTab(t)}>{{ fleet: 'Đội xe', trips: 'Chuyến', events: 'Sự kiện' }[t]}</button>)}</div>
    <div className="panel-scroll">{!snapshot ? <div className="empty-panel"><Truck size={30}/><h4>Theo dõi đội xe</h4><p>Chuẩn bị phát lại để xem nhân viên giao nhận và nhiệm vụ đã công bố trên bản đồ.</p></div> : tab === 'fleet' ? <>
      {snapshot.shippers.map(ship => <button className="ship-card" key={ship.shipper_id} onClick={() => useReplay.getState().select({ kind: 'shipper', id: ship.shipper_id })}><div className="ship-card-top"><span className="ship-number" style={{ color: shipColor(ship.shipper_id), background: `${shipColor(ship.shipper_id)}15` }}><Truck size={18}/></span><strong>{shortId(ship.shipper_id)}</strong><ChevronRight size={14}/></div><div className="ship-state"><i style={{ background: shipColor(ship.shipper_id) }}/>{stateLabel(ship.state)}<span>{ship.current_load_parcels}/{ship.capacity_parcels}</span></div><div className="load-track"><i style={{ width: `${ship.current_load_parcels / ship.capacity_parcels * 100}%`, background: shipColor(ship.shipper_id) }}/></div><small>{ship.active_trip ? shortId(ship.active_trip) : 'Sẵn sàng nhận chuyến'}<span>{ship.capacity_parcels - ship.current_load_parcels} còn trống</span></small></button>)}
      <div className="panel-section-title">Tiến độ chuyến</div><div className="trip-summary"><span><b>{snapshot.trips.filter(t => t.status === 'ACTIVE').length}</b> đang chạy</span><span><b>{snapshot.metrics.completed_trips}</b> hoàn tất</span><span><b>{snapshot.trips.filter(t => t.status === 'TRUNCATED_AT_HORIZON').length}</b> dừng tại giờ kết thúc</span></div>
    </> : tab === 'trips' ? snapshot.trips.length ? [...snapshot.trips].reverse().map(t => <button className="trip-row" key={t.trip_id} onClick={() => useReplay.getState().select({ kind: 'trip', id: t.trip_id })}><strong>{shortId(t.trip_id)}<ChevronRight size={13}/></strong><span>{shortId(t.shipper_id)} · {t.task_ids.length} nhiệm vụ</span><Badge variant="outline">{tripStateLabel(t.status)}</Badge></button>) : <div className="empty-small">Chưa có chuyến đã cam kết tại thời điểm này.</div> : events.length ? [...events].reverse().map(e => <div className="event-row" key={e.index}><time>{nyTime(e.time)}</time><div><strong>{eventLabel(e.event)}</strong><span>{shortId(String(e.details.shipper_id ?? e.details.task_id ?? ''))}</span></div></div>) : <div className="empty-small">Chưa có sự kiện tại thời điểm này.</div>}</div>
    <div className="panel-bottom">{snapshot ? `Chỉ nhiệm vụ đã công bố · ${nyTime(snapshot.at)}` : 'Dữ liệu đã xác minh · chỉ đọc'}</div></aside>
}

export function FinalResults({ scenario }: { scenario?: Scenario }) {
  const open = useReplay(s => s.finalOpen), snapshot = useReplay(s => s.snapshot), algorithm = useReplay(s => s.algorithm)
  const [data, setData] = useState<RunResult | null>(null), [error, setError] = useState('')
  const [collapsedRun, setCollapsedRun] = useState<string | null>(null)
  const visible = open || (!!snapshot?.finished && collapsedRun !== snapshot.replay_id)
  useEffect(() => {
    const abort = new AbortController(); setData(null); setError('')
    if (visible && scenario) api.result(scenario.scenario_id, algorithm, abort.signal).then(value => { if (!abort.signal.aborted) setData(value) }).catch(e => { if (!abort.signal.aborted) setError(e.message) })
    return () => abort.abort()
  }, [visible, scenario, algorithm])
  return <section className="final-section"><button className="final-toggle" aria-expanded={visible} onClick={() => { setCollapsedRun(visible ? snapshot?.replay_id ?? null : null); useReplay.setState({ finalOpen: !visible }) }}><span><Clock3 size={16}/> Kết quả cuối cùng <Badge variant="outline">Lịch sử · kết thúc lúc 17:00</Badge></span><ChevronRight size={16} className={visible ? 'rotate' : ''}/></button>
    {visible && <div className="final-body"><p>Phân tích kết quả lịch sử cuối kỳ. Các giá trị này tách biệt với chỉ số vận hành tại thời điểm đang xem.</p>{error ? <p role="alert">{errorLabel(error)}</p> : !data ? <p>Đang tải kết quả cuối cùng đã xác minh…</p> : <><ResultMetrics metrics={data.metrics} runtime={data.runtime_seconds.planner_seconds}/><details><summary>Nguồn gốc mô hình, giao thông và kịch bản</summary><dl className="hash-list">{Object.entries(data.provenance).map(([k, v]) => <div key={k}><dt>{provenanceLabel(k)}</dt><dd>{v}</dd></div>)}</dl></details></>}</div>}
  </section>
}

export function ResultMetrics({ metrics: m, runtime }: { metrics: Metrics; runtime: number }) {
  const values = [['U thực tế', m.realized_objective_U_L_T?.[0], 'Nhiệm vụ chưa lấy hàng'], ['Độ trễ lấy hàng L', duration(m.pickup_lateness_seconds), 'Cộng dồn độ trễ các lần lấy hàng'], ['Di chuyển thực tế T', duration(m.executed_travel_seconds), 'Đã thực hiện đến giờ kết thúc'], ['Di chuyển dự báo', m.predicted_executed_travel_seconds === null ? 'Không có' : duration(m.predicted_executed_travel_seconds), 'Tổng dự báo trên các cạnh đã đi'], ['Quãng đường', `${number(m.executed_distance_meters / 1000)} km`, 'Quãng đường đã đi'], ['Chuyến / chưa hoàn tất', `${m.started_trips} / ${m.unfinished_trips}`, 'Đã khởi hành / chưa dỡ xong'], ['Đúng hạn / trễ', `${m.on_time_pickup_tasks} / ${m.late_pickup_tasks}`, 'Hoàn tất lấy hàng'], ['Đã dỡ / trên xe', `${m.depot_unloaded_parcels} / ${m.onboard_parcels}`, 'kiện hàng'], ['Thời gian lập kế hoạch', duration(runtime), 'Thời gian thực được ghi nhận']]
  return <div className="result-metrics">{values.map(([label, value, note]) => <div key={label}><span>{label}</span><strong>{value ?? '—'}</strong><small>{note}</small></div>)}</div>
}
