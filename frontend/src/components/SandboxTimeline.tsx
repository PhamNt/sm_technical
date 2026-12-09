import type { LiveSession } from '@/api/sandbox'
import type { Selection } from '@/state/replay'
import { duration, nyTime } from '@/lib/format'
import { sandboxEventNames, sandboxName } from '@/lib/sandboxLabels'
import { StatusBadge } from './InspectorHeader'

export function SandboxTimeline({ session, select }: { session: LiveSession; select: (selection: Selection) => void }) {
  const events = [...session.event_schedule, ...session.road_events, ...session.shipper_events]
    .sort((a, b) => Date.parse(a.scheduled_at) - Date.parse(b.scheduled_at) || a.sequence - b.sequence || a.event_id.localeCompare(b.event_id))
  const now = Date.parse(session.snapshot.at)
  return <section className="sandbox-event-timeline" aria-label="Lịch tình huống">
    <div className="timeline-heading"><strong>Lịch tình huống</strong><small>Theo giờ mô phỏng · New York</small></div>
    {!events.length ? <p className="inspector-empty">Chưa có tình huống bổ sung. Chọn “Tạo tình huống” hoặc bấm vào đối tượng trên bản đồ.</p>
      : <ol>{events.map(event => {
        const scheduled = event.status === 'scheduled', expired = event.status === 'expired', task = event.type === 'NEW_TASK'
        const target = 'edge_id' in event ? event.edge_id : 'shop_id' in event ? sandboxName(event.shop_id) : sandboxName(event.shipper_id)
        const tone = scheduled ? 'info' : expired ? 'neutral' : task ? 'success'
          : event.type === 'ROAD_BLOCK' || event.type === 'SHIPPER_BREAKDOWN' ? 'danger' : 'warning'
        const remaining = 'ends_at' in event ? Math.max(0, (Date.parse(event.ends_at) - now) / 1000) : 0
        const when = scheduled ? `Bắt đầu sau ${duration(Math.max(0, (Date.parse(event.scheduled_at) - now) / 1000))}`
          : expired ? 'Đã hết hiệu lực' : task ? 'Đã đưa vào mô phỏng' : `Còn ${Math.ceil(remaining)} giây mô phỏng`
        return <li key={event.event_id} data-sequence={event.sequence} data-event-status={event.status}>
          <time>{nyTime(event.scheduled_at)}{'ends_at' in event && <small>đến {nyTime(event.ends_at)}</small>}</time>
          <button className="timeline-event-target" onClick={() => select('edge_id' in event ? { kind: 'road', id: event.edge_id, candidateIds: [event.edge_id] }
            : 'shop_id' in event ? { kind: 'shop', id: event.shop_id } : { kind: 'shipper', id: event.shipper_id })}>
            <strong>{sandboxEventNames[event.type]}</strong><span>{target}{task ? ` · ${event.quantity} kiện` : event.type === 'TRAFFIC_CONGESTION' ? ` · chậm ${event.multiplier} lần` : ''}</span>
          </button>
          <div className="timeline-event-state"><StatusBadge tone={tone}>{scheduled ? 'Đã lên lịch' : expired ? 'Hết hiệu lực' : task ? 'Đã tạo đơn' : 'Đang có hiệu lực'}</StatusBadge><small>{when}</small></div>
        </li>
      })}</ol>}
  </section>
}
