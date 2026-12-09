import { useMemo, useState } from 'react'
import { PackagePlus, Ban, TrafficCone, Wrench, Coffee } from 'lucide-react'
import type { GeoCollection } from '@/api/client'
import type { LiveSession, NewTaskDraft, RoadEventDraft, ShipperEventDraft } from '@/api/sandbox'
import type { Selection } from '@/state/replay'
import { sandboxEventNames, sandboxName, shipperStatus } from '@/lib/sandboxLabels'
import { InspectorHeader } from './InspectorHeader'
import { NewTaskForm } from './NewTaskForm'
import { RoadEventForm } from './RoadEventForm'
import { ShipperEventForm } from './ShipperEventForm'

type EventType = keyof typeof sandboxEventNames
const choices = [
  { type: 'NEW_TASK', icon: PackagePlus, description: 'Thêm hàng cần thu gom tại cửa hàng.' },
  { type: 'ROAD_BLOCK', icon: Ban, description: 'Tạm chặn một chiều của đoạn đường.' },
  { type: 'TRAFFIC_CONGESTION', icon: TrafficCone, description: 'Tăng thời gian xe đi qua đoạn đường.' },
  { type: 'SHIPPER_BREAKDOWN', icon: Wrench, description: 'Xe dừng ở điểm an toàn rồi chờ sửa xong.' },
  { type: 'SHIPPER_UNAVAILABLE', icon: Coffee, description: 'Tạm ngừng hoạt động, giữ nguyên chuyến và hàng.' },
] as const

type Props = {
  session: LiveSession; graph: GeoCollection; locations: GeoCollection
  busy: boolean; uncertain: boolean; error: string
  select: (selection: Selection) => void; close: () => void
  submitTask: (draft?: NewTaskDraft) => Promise<unknown>
  submitRoad: (draft?: RoadEventDraft) => Promise<unknown>
  submitShipper: (draft?: ShipperEventDraft) => Promise<unknown>
}

export function ScenarioInjection({ session, graph, locations, busy, uncertain, error, select, close, submitTask, submitRoad, submitShipper }: Props) {
  const [type, setType] = useState<EventType>('NEW_TASK')
  const [target, setTarget] = useState(''), [query, setQuery] = useState('')
  const isRoad = type === 'ROAD_BLOCK' || type === 'TRAFFIC_CONGESTION'
  const targets = useMemo(() => {
    if (isRoad) return graph.features.filter(f => f.geometry.type === 'LineString').map(f => ({
      id: f.id, label: `${f.properties.name ? `${String(f.properties.name)} · ` : ''}${f.properties.u ?? f.id.split(':')[0]} → ${f.properties.v ?? f.id.split(':')[1]} · ${f.id}`,
    }))
    if (type === 'NEW_TASK') return locations.features.filter(f => f.properties.role === 'shop').map(f => ({ id: f.id, label: sandboxName(f.id) }))
    return session.snapshot.shippers.map(s => ({ id: s.shipper_id, label: `${sandboxName(s.shipper_id)} · ${shipperStatus(s, session.shipper_overlay.shippers.find(e => e.shipper_id === s.shipper_id)).label}` }))
  }, [graph, locations, session.snapshot.shippers, session.shipper_overlay.shippers, type, isRoad])
  const matches = useMemo(() => targets.filter(t => t.label.toLocaleLowerCase('vi').includes(query.trim().toLocaleLowerCase('vi'))), [targets, query])
  const options = matches.slice(0, 60)
  const selected = targets.find(t => t.id === target)
  if (selected && !options.some(t => t.id === selected.id)) options.unshift(selected)
  const targetLabel = type === 'NEW_TASK' ? 'Cửa hàng nhận đơn' : isRoad ? 'Đoạn đường và chiều đi' : 'Xe áp dụng'
  const common = { session, busy, uncertain, error, cancel: close }
  return <aside id="scenario-injection-panel" className="fleet-panel scenario-injection" aria-label="Tạo tình huống mô phỏng">
    <InspectorHeader category="THỬ MỘT TÌNH HUỐNG" title="Tạo tình huống" close={close} closeLabel="Đóng bảng tình huống" busy={busy}/>
    <div className="panel-scroll">
      <p className="injection-intro">Chọn tình huống, chọn nơi áp dụng rồi xác nhận. Mô phỏng đang tạm dừng.</p>
      <div className="injection-choices" role="group" aria-label="Loại tình huống">{choices.map(({ type: next, icon: Icon }) =>
        <button key={next} type="button" aria-pressed={type === next} disabled={busy || uncertain} onClick={() => { setType(next); setTarget(''); setQuery(''); select(null) }}>
          <Icon size={16}/><span>{sandboxEventNames[next]}</span>
        </button>)}</div>
      <p className="injection-description">{choices.find(c => c.type === type)?.description}</p>
      <fieldset className="injection-target" disabled={busy || uncertain}>
        {isRoad && <label>Tìm đoạn đường<input type="search" placeholder="Nhập tên đường hoặc mã đoạn…" value={query} onChange={e => setQuery(e.target.value)}/></label>}
        <label>{targetLabel}<select value={target} onChange={e => {
          const id = e.target.value
          setTarget(id)
          select(!id ? null : isRoad ? { kind: 'road', id, candidateIds: [id] } : { kind: type === 'NEW_TASK' ? 'shop' : 'shipper', id })
        }}><option value="">Chọn {isRoad ? 'đoạn đường' : type === 'NEW_TASK' ? 'cửa hàng' : 'xe'}…</option>
          {options.map(t => <option key={t.id} value={t.id}>{t.label}</option>)}
        </select></label>
      </fieldset>
      {matches.length > 60 && <p className="injection-description">Hiển thị 60 kết quả đầu. Nhập thêm để thu hẹp danh sách.</p>}
      {!matches.length && <p className="injection-description">Không tìm thấy đối tượng phù hợp.</p>}
      {isRoad && <p className="injection-description">Mỗi lựa chọn là một chiều riêng. Chiều ngược lại không bị tác động.</p>}
      {target && selected && (type === 'NEW_TASK'
        ? <NewTaskForm key={`${type}:${target}`} {...common} shopId={target} submit={submitTask}/>
        : isRoad ? <RoadEventForm key={`${type}:${target}`} {...common} edgeId={target} type={type as 'ROAD_BLOCK' | 'TRAFFIC_CONGESTION'} submit={submitRoad}/>
          : <ShipperEventForm key={`${type}:${target}`} {...common} shipperId={target} initialType={type as 'SHIPPER_BREAKDOWN' | 'SHIPPER_UNAVAILABLE'} submit={submitShipper}/>)}
    </div>
    <div className="panel-bottom">Thời gian tính theo mô phỏng. Bấm Chạy Live để tiếp tục sau khi áp dụng.</div>
  </aside>
}
