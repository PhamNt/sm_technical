import { lazy, Suspense, useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import type { Algorithm, GeoCollection } from '@/api/client'
import type { CreateSession, LiveSession, NewTaskDraft, TaskEvent, RoadEvent, RoadEventDraft, ShipperEvent, ShipperEventDraft } from '@/api/sandbox'
import { useLiveSession } from '@/hooks/useLiveSession'
import type { Selection } from '@/state/replay'
import { algorithms, duration, nyTime, stateLabel, tripStateLabel } from '@/lib/format'
import { sandboxEventNames, sandboxName, shipperStatus, incidentPhaseLabel, sandboxLogLabel } from '@/lib/sandboxLabels'
import { RoadInspector } from './RoadInspector'
import { Button } from './ui/button'
import { NewTaskForm } from './NewTaskForm'
import { RoadEventForm } from './RoadEventForm'
import { ShipperEventForm } from './ShipperEventForm'
import { ScenarioInjection } from './ScenarioInjection'
import { InspectorHeader, StatusBadge } from './InspectorHeader'
import { SandboxTimeline } from './SandboxTimeline'
import { LiveTaskRisk } from './LiveTaskRisk'

const OperationsMap = lazy(() => import('./OperationsMap').then(m => ({ default: m.OperationsMap })))

function LiveInspector({ session, graph, selection, select, taskAction, roadAction, shipperAction }: { session: LiveSession; graph: GeoCollection; selection: Selection; select: (selection: Selection) => void; taskAction?: ReactNode; roadAction?: ReactNode; shipperAction?: ReactNode }) {
  if (selection?.kind === 'road') return <RoadInspector graph={graph} selection={selection} onSelect={select}>{roadAction}</RoadInspector>
  const snapshot = session.snapshot
  const ship = selection?.kind === 'shipper' ? snapshot.shippers.find(s => s.shipper_id === selection.id) : undefined
  const trip = snapshot.trips.find(t => t.trip_id === (selection?.kind === 'trip' ? selection.id : ship?.active_trip))
  const related = snapshot.tasks.filter(t => selection?.kind === 'shop' ? t.shop_id === selection.id : trip?.task_ids.includes(t.task_id))
  const status = ship ? shipperStatus(ship, session.shipper_overlay.shippers.find(e => e.shipper_id === ship.shipper_id)) : null
  const category = !selection ? 'THU GOM TRÊN MANHATTAN' : selection.kind === 'shipper' ? 'CHI TIẾT XE' : selection.kind === 'trip' ? 'CHI TIẾT CHUYẾN' : selection.id === 'depot' ? 'CHI TIẾT KHO' : 'CHI TIẾT CỬA HÀNG'
  return <aside className="fleet-panel live-fleet" aria-label="Chi tiết mô phỏng">
    <InspectorHeader category={category} title={selection ? sandboxName(selection.id ?? '') : 'Đội xe thu gom'} close={selection ? () => select(null) : undefined}/>
    <div className="panel-scroll">{selection ? <>
      {ship && status && <><StatusBadge tone={status.tone}>{status.label}</StatusBadge><dl className="detail-list"><div><dt>Hàng trên xe</dt><dd>{ship.current_load_parcels} / {ship.capacity_parcels} kiện</dd></div><div><dt>Vị trí</dt><dd>{ship.current_location ? sandboxName(ship.current_location) : ship.state === 'TRAVELLING' ? 'Đang trên đường' : 'Điểm dừng trên mạng đường'}</dd></div></dl></>}
      {trip && <p className="road-hint">{sandboxName(trip.trip_id)} · {tripStateLabel(trip.status)} · đã đi {duration(trip.executed_travel_seconds)}</p>}
      {selection.kind === 'shop' && selection.id === 'depot' && <p className="road-hint">{snapshot.shippers.filter(s => s.current_location === 'depot').length} xe tại kho · {snapshot.metrics.depot_unloaded_parcels} kiện đã dỡ</p>}
      {taskAction}
      {shipperAction}
      {related.length > 0 && <h4 className="inspector-section-title">Đơn lấy hàng · {related.length}</h4>}
      {related.map(t => <div className="task-item" key={t.task_id}><strong>{sandboxName(t.task_id)}</strong><p><StatusBadge tone={t.depot_unloaded ? 'success' : t.pickup_completed || t.status === 'ASSIGNED' ? 'info' : 'neutral'}>{t.depot_unloaded ? 'Đã về kho' : t.pickup_completed ? 'Đã lấy hàng' : stateLabel(t.status)}</StatusBadge> · {t.quantity_parcels} kiện</p><p>Sẵn sàng {nyTime(t.ready_time)} · hạn {nyTime(t.deadline)}</p><p>{t.depot_unloaded ? 'Đã dỡ tại kho' : t.pickup_completed ? 'Đã lấy, chưa dỡ tại kho' : 'Chưa lấy hàng'}</p></div>)}
      {!related.length && selection.kind === 'shop' && selection.id !== 'depot' && <p className="inspector-empty">Cửa hàng chưa có đơn được công bố.</p>}
      <LiveTaskRisk session={session} tasks={related}/>
      <details className="inspector-technical"><summary>Thông tin kỹ thuật</summary><dl className="detail-list"><div><dt>Mã đối tượng</dt><dd>{selection.id}</dd></div>{ship && <div><dt>Mã vị trí</dt><dd>{ship.position.edge_id ?? ship.current_location ?? ship.last_road_node_id}</dd></div>}<div><dt>Phiên bản trạng thái</dt><dd>{session.revision}</dd></div></dl></details>
    </> : snapshot.shippers.length ? snapshot.shippers.map(s => {
      const state = shipperStatus(s, session.shipper_overlay.shippers.find(e => e.shipper_id === s.shipper_id))
      return <button className="ship-card" key={s.shipper_id} onClick={() => select({ kind: 'shipper', id: s.shipper_id })}><strong>{sandboxName(s.shipper_id)}</strong><div className="ship-state"><StatusBadge tone={state.tone}>{state.label}</StatusBadge></div><small>{s.current_load_parcels} / {s.capacity_parcels} kiện trên xe</small></button>
    }) : <p className="inspector-empty">Chưa có dữ liệu đội xe.</p>}
    </div><div className="panel-bottom">Chọn đối tượng trên bản đồ để xem chi tiết.</div></aside>
}

export function LiveSandbox({ graph, locations, autoStart=false }: { graph: GeoCollection; locations: GeoCollection; autoStart?:boolean }) {
  const live = useLiveSession()
  const {create:createSession}=live
  const attemptedAutoStart=useRef(false)
  const [clockTarget,setClockTarget]=useState<HTMLDivElement|null>(null)
  useEffect(()=>{
    if(!autoStart||attemptedAutoStart.current)return
    attemptedAutoStart.current=true
    void createSession('load_30','greedy_fleet_v2',true)
  },[autoStart,createSession])
  const [presenting,setPresenting]=useState(false)
  const uiBusy=live.busy||presenting
  const [scenario, setScenario] = useState<CreateSession['scenario_id']>('load_30'), [algorithm, setAlgorithm] = useState<Algorithm>('greedy_fleet_v2')
  const [selection, setSelection] = useState<Selection>(null), [editingShop, setEditingShop] = useState<string | null>(null)
  const [injectionOpen, setInjectionOpen] = useState(false)
  const [notice, setNotice] = useState<TaskEvent | null>(null)
  const [roadNotice,setRoadNotice] = useState<RoadEvent|null>(null), [editingRoad,setEditingRoad] = useState<{type:'ROAD_BLOCK'|'TRAFFIC_CONGESTION';edge_id:string}|null>(null)
  const [shipperNotice,setShipperNotice] = useState<ShipperEvent|null>(null), [editingShipper,setEditingShipper] = useState<string|null>(null)
  const select = useCallback((next: Selection) => { setSelection(next); setEditingShop(null); setEditingRoad(null); setEditingShipper(null); setInjectionOpen(false) }, [])
  useEffect(()=>{
    const close=(event:KeyboardEvent)=>{if(event.key==='Escape')select(null)}
    document.addEventListener('keydown',close)
    return ()=>document.removeEventListener('keydown',close)
  },[select])
  useEffect(()=>{
    if(!notice&&!roadNotice&&!shipperNotice)return
    const timer=setTimeout(()=>{setNotice(null);setRoadNotice(null);setShipperNotice(null)},6000)
    return ()=>clearTimeout(timer)
  },[notice,roadNotice,shipperNotice])
  const latestNotice=[notice,roadNotice,shipperNotice].filter(e=>!!e).sort((a,b)=>b.sequence-a.sequence)[0]
  const session = live.session, snapshot = session?.snapshot
  const locked = live.busy || !!session || live.uncertain
  const metrics = snapshot?.metrics
  const breakdown=session?.shipper_overlay.shippers.length??0, blocked=session?.road_overlay.edges.filter(e=>e.blocked).length??0
  const shop = selection?.kind === 'shop' ? locations.features.find(f => f.id === selection.id && f.properties.role === 'shop') : undefined
  const submitTask = async (draft?: NewTaskDraft) => {
    const event = await live.submitTask(draft)
    if (event) { setNotice(event); setEditingShop(null); setInjectionOpen(false) }
    return event
  }
  const submitRoad = async (draft?: RoadEventDraft) => {
    const event = await live.submitRoad(draft)
    if (event) { setRoadNotice(event); setEditingRoad(null); setInjectionOpen(false) }
    return event
  }
  const selectedRoad = selection?.kind==='road'?selection.id:null
  const submitShipper = async (draft?:ShipperEventDraft)=>{
    const event=await live.submitShipper(draft)
    if(event){setShipperNotice(event);setEditingShipper(null);setInjectionOpen(false)}
    return event
  }
  const selectedShipper=selection?.kind==='shipper'?snapshot?.shippers.find(s=>s.shipper_id===selection.id):undefined
  const shipperEffect=session?.shipper_overlay.shippers.find(e=>e.shipper_id===selectedShipper?.shipper_id)
  const shipperAction=selectedShipper&&session?<div className="shipper-live-actions">
    {shipperEffect&&<p className="shipper-incident-status" data-tone={shipperStatus(selectedShipper,shipperEffect).tone} role="status">⚠ {incidentPhaseLabel(shipperEffect.phase)}{shipperEffect.ends_at&&` · còn ${Math.max(0,Math.ceil((Date.parse(shipperEffect.ends_at)-Date.parse(session.snapshot.at))/1000))} giây mô phỏng`}</p>}
    {session.status==='active'&&(editingShipper===selectedShipper.shipper_id?<ShipperEventForm key={selectedShipper.shipper_id} shipperId={selectedShipper.shipper_id} session={session} busy={uiBusy} uncertain={live.uncertain} error={live.error} submit={submitShipper} cancel={()=>setEditingShipper(null)}/>:<Button className="create-task-action" variant="outline" disabled={uiBusy||live.uncertain} onClick={()=>{live.setPlaying(false);setShipperNotice(null);setEditingShipper(selectedShipper.shipper_id)}}>Sự cố xe</Button>)}
  </div>:undefined
  const activeRoadEvents = session?.road_events.filter(e=>e.edge_id===selectedRoad&&e.status==='active')??[]
  const roadAction = selectedRoad&&session ? <div className="road-live-actions">
    {!activeRoadEvents.length && <StatusBadge>Không có sự cố đang áp dụng</StatusBadge>}
    {activeRoadEvents.map(event=><p className="road-hint" key={event.event_id}><StatusBadge tone={event.type==='ROAD_BLOCK'?'danger':'warning'}>{event.type==='ROAD_BLOCK'?'Đang chặn':`Ùn tắc, chậm ${event.multiplier} lần`}</StatusBadge> · còn {Math.max(0,Math.ceil((Date.parse(event.ends_at)-Date.parse(session.snapshot.at))/1000))} giây mô phỏng</p>)}
    {session.status==='active'&&(editingRoad?.edge_id===selectedRoad?<RoadEventForm edgeId={selectedRoad} type={editingRoad.type} session={session} busy={uiBusy} uncertain={live.uncertain} error={live.error} submit={submitRoad} cancel={()=>setEditingRoad(null)}/>:
      <div className="road-action-buttons">{(['ROAD_BLOCK','TRAFFIC_CONGESTION'] as const).map(type=><Button key={type} variant="outline" disabled={uiBusy||live.uncertain} onClick={()=>{live.setPlaying(false);setNotice(null);setRoadNotice(null);setEditingRoad({type,edge_id:selectedRoad})}}>{type==='ROAD_BLOCK'?'Chặn đường':'Gây ùn tắc'}</Button>)}</div>)}
  </div>:undefined
  const taskAction = shop && session && session.status === 'active' ? editingShop === shop.id ? <NewTaskForm key={shop.id} shopId={shop.id} session={session} busy={uiBusy} uncertain={live.uncertain} error={live.error} submit={submitTask} cancel={() => setEditingShop(null)}/> :
    <Button className="create-task-action" disabled={uiBusy || live.uncertain} onClick={() => { live.setPlaying(false); setNotice(null); setRoadNotice(null); setEditingShop(shop.id) }}>Thêm đơn lấy hàng</Button> : undefined
  return <section className="live-sandbox" aria-label="Live Sandbox">
    <section className="scenario-toolbar sandbox-toolbar" aria-label="Điều khiển mô phỏng">
      <div className="sandbox-identity"><span>MÔ PHỎNG TRỰC TIẾP</span><strong>Midtown Manhattan</strong></div>
      <div className="sandbox-clock" ref={setClockTarget}/>
      <div className="timeline live-controls" aria-label="Điều khiển Live"><Button disabled={!session || session.status !== 'active' || (live.busy && !live.playing) || live.uncertain || injectionOpen || !!editingShop || !!editingRoad || !!editingShipper} onClick={() => live.setPlaying(!live.playing)}>{live.playing ? 'Tạm dừng Live' : 'Chạy Live'}</Button>
        <Button variant="outline" disabled={!session || session.status !== 'active' || uiBusy || live.playing || injectionOpen || !!editingShop || !!editingRoad || !!editingShipper || (live.uncertain && live.pendingAction !== 'advance')} onClick={() => void live.advance(60)}>{live.uncertain && live.pendingAction === 'advance' ? 'Thử lại bước Live' : 'Tiến 60 giây'}</Button>
        <Button variant="outline" aria-expanded={injectionOpen} aria-controls="scenario-injection-panel" disabled={!session || session.status !== 'active' || (uiBusy && !live.playing) || live.uncertain} onClick={() => {
          const opening = !injectionOpen
          select(null); live.setPlaying(false); setInjectionOpen(opening)
        }}>Tạo tình huống</Button>
        <span>{live.busy ? 'Đang xử lý…' : live.playing?'20 giây / bước':'Bấm vào bản đồ để tương tác'}{snapshot?.finished ? ' · đã đến giờ kết thúc' : ''}</span>
      </div>
      <div className="sandbox-session-controls"><label className="scenario-select"><span>KỊCH BẢN LIVE</span><select aria-label="Kịch bản Live" value={session?.scenario_id ?? scenario} disabled={locked} onChange={e => setScenario(e.target.value as CreateSession['scenario_id'])}>{[30, 60, 100].map(n => <option key={n} value={`load_${n}`}>{n} nhiệm vụ · Manhattan gốc</option>)}</select></label>
      <label className="algorithm-select"><span>Thuật toán</span><select aria-label="Thuật toán Live" value={session?.algorithm ?? algorithm} disabled={locked} onChange={e => setAlgorithm(e.target.value as Algorithm)}>{Object.entries(algorithms).map(([id, name]) => <option value={id} key={id}>{name}</option>)}</select></label>
      {!session ? <Button disabled={live.busy} onClick={() => { setNotice(null); setRoadNotice(null); setShipperNotice(null); void live.create(scenario, algorithm, autoStart) }}>{live.busy ? 'Đang tạo…' : live.uncertain ? 'Thử lại tạo phiên' : 'Tạo phiên Live'}</Button> : <Button variant="outline" disabled={live.busy} onClick={() => { select(null); setNotice(null); setRoadNotice(null); setShipperNotice(null); void live.close() }}>Đóng phiên</Button>}
</div> 
    </section>
    {live.error && <div className="error-banner" role="alert">{live.error}{live.uncertain && live.pendingAction === 'event' && <Button disabled={live.busy} onClick={() => void submitTask()}>Thử lại tạo đơn</Button>}</div>}
    {live.uncertain&&live.pendingAction==='road'&&<Button disabled={live.busy} onClick={()=>void submitRoad()}>Thử lại sự cố đường</Button>}
    {live.uncertain&&live.pendingAction==='shipper'&&<Button disabled={live.busy} onClick={()=>void submitShipper()}>Thử lại sự cố xe</Button>}
    {latestNotice&&session&&<div className="task-notice" role="status">{latestNotice.type==='NEW_TASK'?`${latestNotice.status==='applied'?'Đã tạo':'Đã lên lịch'} ${sandboxName(latestNotice.task_id)}`:`${latestNotice.status==='scheduled'?'Đã lên lịch':'Đã áp dụng'}: ${sandboxEventNames[latestNotice.type]} · ${'edge_id' in latestNotice?latestNotice.edge_id:sandboxName(latestNotice.shipper_id)}`}<Button variant="ghost" size="sm" aria-label="Đóng thông báo" onClick={()=>{setNotice(null);setRoadNotice(null);setShipperNotice(null)}}>×</Button></div>}
    <div className="operations-layout"><section className="map-card"><div className="map-card-heading"><h3>Manhattan Sandbox</h3><div className="live-state-tags"><StatusBadge tone={session?.status==='failed'?'danger':live.playing?'success':'neutral'}>{!session?'Chưa có phiên':session.status==='failed'?'Phiên gặp lỗi':session.status==='resource_limit'?'Đã đạt giới hạn':session.status==='finished'?'Đã kết thúc':live.playing?'Đang chạy':'Tạm dừng'}</StatusBadge>{breakdown>0&&<StatusBadge tone="danger">Xe đang gặp sự cố: {breakdown}</StatusBadge>}{blocked>0&&<StatusBadge tone="danger">Đường bị chặn: {blocked}</StatusBadge>}{presenting&&<StatusBadge tone="info">Đang thể hiện bước mô phỏng</StatusBadge>}</div></div>
      <Suspense fallback={<div className="map-shell empty-panel">Đang tải bản đồ…</div>}><OperationsMap graph={graph} locations={locations} snapshot={snapshot ?? null} routes={session?.routes ?? null} selection={selection} onSelect={select} roadEffects={session?.road_overlay.edges} shipperEffects={session?.shipper_overlay.shippers} liveSession={session} playing={live.playing} onPresentingChange={setPresenting} clockTarget={clockTarget}/></Suspense>
</section>
      {session ? injectionOpen ? <ScenarioInjection session={session} graph={graph} locations={locations} busy={uiBusy} uncertain={live.uncertain} error={live.error} select={setSelection} close={() => setInjectionOpen(false)} submitTask={submitTask} submitRoad={submitRoad} submitShipper={submitShipper}/> : <LiveInspector key={selection ? `${selection.kind}:${selection.id}` : 'fleet'} session={session} graph={graph} selection={selection} select={select} taskAction={taskAction} roadAction={roadAction} shipperAction={shipperAction}/> : <aside className="fleet-panel empty-panel">Tạo phiên Live để bắt đầu mô phỏng với Greedy hoặc ALNS.</aside>}
    </div>
    <details className="sandbox-activity"><summary>Hoạt động <span>{(session?.event_schedule.length ?? 0) + (session?.road_events.length ?? 0) + (session?.shipper_events.length ?? 0)} tình huống</span><small>Nhật ký và chỉ số</small></summary><div className="sandbox-activity-content">
    <div className="snapshot-caption"><span data-testid="live-clock">{snapshot ? `${nyTime(snapshot.at)} New York · lần cập nhật ${session?.revision}` : 'Chưa có phiên Live'}</span><span>Thời gian mô phỏng · phiên Live chỉ chạy tiến</span></div>
    {session && <SandboxTimeline session={session} select={select}/>}
    <section className="metrics-grid" aria-label="Chỉ số Engine Live">{[
      ['Đã công bố', metrics?.released_tasks], ['Đã lấy hàng', metrics?.pickup_completed_tasks], ['Kiện trên xe', metrics?.onboard_parcels],
      ['Đã dỡ tại kho', metrics?.depot_unloaded_parcels], ['Chưa lấy hàng', metrics?.unpicked_released_tasks], ['Di chuyển', metrics ? duration(metrics.executed_travel_seconds) : null],
    ].map(([label, value]) => <article className="metric-card" key={String(label)}><div className="metric-label">{label}</div><div className="metric-value">{value ?? '—'}</div></article>)}</section>
    {session && <details className="live-event-feed" aria-label="Nhật ký mô phỏng"><summary>{session.event_count} sự kiện đã xử lý · {session.queue_size} sự kiện đang chờ</summary>
      {session.events.slice(-8).map((e, i) => <div key={String(e.index ?? i)}><time>{nyTime(String(e.time))}</time> {sandboxLogLabel(String(e.event))} · {sandboxName(String(e.shipper_id ?? e.task_id ?? e.edge_id ?? ''))}</div>)}
      {!session.reached_target && <p>Bước chạy đã đạt giới hạn xử lý; mô phỏng dừng ở thời điểm gần nhất đã xử lý xong.</p>}
    </details>}
    </div></details>
  </section>
}
