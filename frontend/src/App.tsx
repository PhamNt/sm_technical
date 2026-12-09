import { lazy, Suspense, useCallback, useEffect, useState } from 'react'
import { Activity, ArrowLeftRight, ChevronRight, FlaskConical, Layers2, LoaderCircle, Map, PanelLeftClose, PanelLeftOpen, Play, RefreshCw, ShieldCheck } from 'lucide-react'
import { loadStatic } from '@/api/client'
import type { Algorithm } from '@/api/client'
import { useReplay, type View } from '@/state/replay'
import { useReplayController } from '@/hooks/useReplayController'
import { algorithms, nyTime, jobLabel, number, errorLabel } from '@/lib/format'
import { FinalResults, FleetPanel, LiveMetrics, Timeline } from '@/components/ReplayPanels'
import { LateRiskAlerts } from '@/components/LateRiskAlerts'
import { DataState } from '@/components/DataState'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { LiveSandbox } from '@/components/LiveSandbox'

const OperationsMap = lazy(() => import('@/components/OperationsMap').then(m => ({ default: m.OperationsMap })))
const ComparisonView = lazy(() => import('@/components/AnalysisViews').then(m => ({ default: m.ComparisonView })))
const ExperimentsView = lazy(() => import('@/components/AnalysisViews').then(m => ({ default: m.ExperimentsView })))

export default function App() {
  const [mode, setMode] = useState<'replay' | 'live'>('live')
  const [data, setData] = useState<Awaited<ReturnType<typeof loadStatic>> | null>(null), [staticError, setStaticError] = useState(''), [collapsed, setCollapsed] = useState(false)
  const view = useReplay(s => s.view), scenarioId = useReplay(s => s.scenarioId), algorithm = useReplay(s => s.algorithm)
  const job = useReplay(s => s.job), snapshot = useReplay(s => s.snapshot), routes = useReplay(s => s.routes), error = useReplay(s => s.error), selection = useReplay(s => s.selection)
  const selected = data?.scenarios.find(s => s.scenario_id === scenarioId)
  const { prepare } = useReplayController(selected)
  const initialize = useCallback(() => {
    setStaticError('')
    return loadStatic().then(next => {
      setData(next)
      if (!next.scenarios.some(s => s.scenario_id === useReplay.getState().scenarioId)) useReplay.getState().choose(next.scenarios[0].scenario_id)
    }).catch(e => setStaticError(e.message))
  }, [])
  useEffect(() => { void initialize() }, [initialize])
  const nav: [View, string, typeof Map][] = [['replay', 'Phát lại vận hành', Map], ['comparison', 'So sánh chiến lược', ArrowLeftRight], ['experiments', 'Thực nghiệm', FlaskConical]]
  const preparing = job?.status === 'preparing' || job?.status === 'queued'
  return <div className={`app-layout ${collapsed ? 'sidebar-collapsed' : ''} ${view==='replay'&&mode==='live'?'living-workspace':''}`}>
    <aside className="sidebar"><a className="brand" href="#" aria-label="Trang chủ SmartLogistics NYC" onClick={e => { e.preventDefault(); useReplay.getState().setView('replay') }}><span className="brand-symbol"><Layers2 size={23}/></span><span className="brand-type">SmartLogistics<small>NEW YORK CITY</small></span></a><div className="workspace-label">KHÔNG GIAN VẬN HÀNH</div><nav>{nav.map(([id, name, Icon]) => <button title={name} aria-label={name} className={view === id ? 'active' : ''} key={id} onClick={() => useReplay.getState().setView(id)}><Icon size={19}/><span>{name}</span>{view === id && <i/>}</button>)}</nav><div className="sidebar-network"><span className="network-icon"><Activity size={20}/></span><div><strong>Mạng đường Manhattan</strong><span>{data ? number(data.graph.features.length) : '—'} cạnh có hướng</span></div></div><div className="sidebar-bottom"><ShieldCheck size={17}/><div>{view === 'replay' && mode === 'live' ? 'Live Engine' : 'Kết quả lịch sử đã xác minh'}<small>{view === 'replay' && mode === 'live' ? 'RAM session' : 'Mô phỏng chỉ đọc'}</small></div></div><button className="collapse-button" aria-label={collapsed ? 'Mở rộng thanh bên' : 'Thu gọn thanh bên'} onClick={() => setCollapsed(v => !v)}>{collapsed ? <PanelLeftOpen size={18}/> : <PanelLeftClose size={18}/>}<span>Thu gọn thanh bên</span></button></aside>
    <div className="main-column"><header className="topbar"><div className="breadcrumb">Không gian làm việc <ChevronRight size={12}/><strong>{view === 'replay' ? 'Phát lại vận hành' : view === 'comparison' ? 'So sánh chiến lược' : 'Thực nghiệm'}</strong></div>{view === 'replay' && <div className="mode-switch" role="group" aria-label="Simulation mode">{(['replay', 'live'] as const).map(next => <button key={next} aria-pressed={mode === next} onClick={() => { useReplay.setState({ playing: false }); setMode(next) }}>{next === 'replay' ? 'Replay' : 'Live Sandbox'}</button>)}</div>}<div className="topbar-right"><span className={`connection ${staticError || error ? 'issue' : ''}`}><i/>{staticError || error ? 'API cần kiểm tra' : data ? 'API sẵn sàng' : 'Đang kết nối API'}</span><span className="local-label">MÔI TRƯỜNG CỤC BỘ</span><div className="workspace-avatar">NY</div></div></header>
    <main><div className="page-intro"><div><div className="eyebrow">SMARTLOGISTICS NYC</div><h1>{view === 'replay' ? 'Vận hành đội xe' : view === 'comparison' ? 'So sánh chiến lược' : 'Kết quả thực nghiệm'}</h1><p>{view === 'replay' ? 'Theo dõi quá trình lấy hàng, di chuyển và trở về kho tại Midtown Manhattan.' : view === 'comparison' ? 'So sánh các chiến lược với cùng nhu cầu và điều kiện giao thông.' : 'Xem toàn bộ kết quả kiểm chứng theo cặp, bao gồm cả những trường hợp thua.'}</p></div><Badge variant="outline" className="traffic-badge"><Activity size={13}/> Giao thông V2 · mô phỏng tổng hợp</Badge></div>
      {staticError || !data ? <DataState error={staticError} retry={() => void initialize()} text="Đang kết nối dữ liệu phát lại đã xác minh…"/> : <>
        {view !== 'experiments' && !(view === 'replay' && mode === 'live') && <section className="scenario-toolbar"><label className="scenario-select"><span>KỊCH BẢN</span><select aria-label="Kịch bản" value={scenarioId} onChange={e => useReplay.getState().choose(e.target.value)}>{data.scenarios.map(s => <option key={s.scenario_id} value={s.scenario_id}>{s.task_count} nhiệm vụ · {s.deadline_minutes} phút · D{s.demand_seed} / T{s.traffic_seed}</option>)}</select></label>
        {view === 'replay' ? <><label className="algorithm-select"><span>CHIẾN LƯỢC</span><select aria-label="Thuật toán" value={algorithm} onChange={e => useReplay.getState().choose(scenarioId, e.target.value as Algorithm)}>{Object.entries(algorithms).map(([id, title]) => <option key={id} value={id}>{title}</option>)}</select></label><div className="prepare-actions"><span className={`job-status ${job?.status ?? ''}`}>{job?.status === 'ready' ? '● Sẵn sàng phát lại' : job ? jobLabel(job.status) : 'Chưa chuẩn bị'}</span><Button disabled={!selected || preparing} onClick={() => void prepare()}>{preparing ? <LoaderCircle size={15} className="spin"/> : <Play size={14}/>} {preparing ? 'Đang chuẩn bị…' : 'Chuẩn bị phát lại'}</Button></div></> : <div className="comparison-context"><ShieldCheck size={16}/> Cùng kịch bản · hai chiến lược</div>}</section>}
        {view === 'replay' ? mode === 'live' ? <LiveSandbox graph={data.graph} locations={data.locations} autoStart/> : <>
          {error && <div className="error-banner" role="alert"><strong>Không thể phát lại</strong><span>{errorLabel(error)}</span><Button variant="outline" size="sm" onClick={() => void prepare()}><RefreshCw size={13}/>Chuẩn bị lại</Button></div>}
          <div className="snapshot-caption"><span><i className="status-dot"/>{snapshot ? `Trạng thái vận hành · ${nyTime(snapshot.at)} New York` : 'Vận hành · chỉ nhiệm vụ đã công bố'}</span><span>Hoàn tất lấy hàng ≠ dỡ hàng tại kho</span></div>
          <LiveMetrics/><div className="operations-layout"><section className="map-card"><div className="map-card-heading"><div><span className="eyebrow">PHÁT LẠI TRÊN BẢN ĐỒ</span><h3>Khu vực thu gom Manhattan</h3></div><Badge variant="outline">{selected?.task_count} nhiệm vụ</Badge></div><Suspense fallback={<div className="map-shell empty-panel" role="status">Đang tải bản đồ…</div>}><OperationsMap graph={data.graph} locations={data.locations} snapshot={snapshot} routes={routes} selection={selection}/></Suspense><Timeline scenario={selected}/></section><FleetPanel graph={data.graph}/></div><LateRiskAlerts key={`${scenarioId}:${algorithm}`}/><FinalResults scenario={selected}/>
        </> : <Suspense fallback={<DataState/>}>{view === 'comparison' ? <ComparisonView scenario={selected}/> : <ExperimentsView/>}</Suspense>}
      </>}
      <footer className="workspace-footer"><span>SmartLogistics NYC <b>·</b> Giao thông độc lập V2</span><span>{view === 'replay' && mode === 'live' ? 'Live Engine - synthetic traffic - RAM session' : 'Phát lại lịch sử · vị trí mô phỏng · không phải GPS'}</span></footer>
    </main></div>
  </div>
}
