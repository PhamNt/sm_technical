import { useState, type FormEvent } from 'react'
import type { LiveSession, RoadEventDraft } from '@/api/sandbox'
import { nyTime } from '@/lib/format'
import { Button } from './ui/button'

type Props = { edgeId: string; type: 'ROAD_BLOCK' | 'TRAFFIC_CONGESTION'; session: LiveSession; busy: boolean; uncertain: boolean; error: string;
  submit: (draft?: RoadEventDraft) => Promise<unknown>; cancel: () => void }

export function RoadEventForm({ edgeId, type, session, busy, uncertain, error, submit, cancel }: Props) {
  const [scheduled,setScheduled] = useState(false), [after,setAfter] = useState(1), [duration,setDuration] = useState(5), [multiplier,setMultiplier] = useState(2), [invalid,setInvalid] = useState('')
  const start = Date.parse(session.snapshot.at)+(scheduled?after*60_000:0), end = start+duration*60_000
  const send = (e: FormEvent) => {
    e.preventDefault(); setInvalid('')
    if (uncertain) { void submit(); return }
    if (!Number.isInteger(duration) || duration<1 || duration>120 || (scheduled&&(!Number.isInteger(after)||after<1)) || !Number.isFinite(multiplier) || multiplier<=1 || multiplier>5) { setInvalid('Thời gian ảnh hưởng từ 1 đến 120 phút; hệ số chậm lớn hơn 1 và tối đa 5 lần.'); return }
    if (!Number.isFinite(end) || end>Date.parse(session.snapshot.horizon)) { setInvalid('Thời điểm bắt đầu và kết thúc phải nằm trước giờ kết thúc mô phỏng.'); return }
    const base = { edge_id: edgeId, duration_seconds: duration*60, scheduled_at: scheduled?new Date(start).toISOString():null }
    void submit(type==='ROAD_BLOCK'?{...base,type}:{...base,type,multiplier})
  }
  return <form className="new-task-form road-event-form" aria-label="Tạo sự cố đường" onSubmit={send}>
    <strong>{type==='ROAD_BLOCK'?'Chặn đường':'Gây ùn tắc'}</strong><code className="road-event-target">{edgeId}</code>
    <fieldset disabled={busy||uncertain}>
      <label>Thời điểm bắt đầu<select aria-label="Thời điểm bắt đầu" value={scheduled?'scheduled':'immediate'} onChange={e=>setScheduled(e.target.value==='scheduled')}><option value="immediate">Ngay lúc này</option><option value="scheduled">Lên lịch</option></select></label>
      {scheduled&&<label>Sau (phút)<input aria-label="Bắt đầu sau (phút)" type="number" required min={1} max={540} step={1} value={Number.isFinite(after)?after:''} onChange={e=>setAfter(e.target.valueAsNumber)}/></label>}
      <label>Thời gian ảnh hưởng (phút)<input aria-label="Thời gian ảnh hưởng (phút)" type="number" required min={1} max={120} step={1} value={Number.isFinite(duration)?duration:''} onChange={e=>setDuration(e.target.valueAsNumber)}/></label>
      {type==='TRAFFIC_CONGESTION'&&<label>Thời gian đi chậm gấp<input aria-label="Thời gian đi chậm gấp" type="number" required min={1.01} max={5} step="any" value={Number.isFinite(multiplier)?multiplier:''} onChange={e=>setMultiplier(e.target.valueAsNumber)}/></label>}
    </fieldset>
    <p>{Number.isFinite(start)?nyTime(start):'—'} → {Number.isFinite(end)?nyTime(end):'—'} New York</p><p>Xe đã vào đường được đi hết đoạn. Nếu có nhiều đợt ùn tắc, áp dụng mức chậm cao nhất.</p>
    {(invalid||error)&&<p className="task-form-error">{invalid||error}</p>}
    <div className="task-form-actions"><Button type="submit" disabled={busy}>{busy?'Đang gửi…':uncertain?'Thử lại cùng yêu cầu':'Áp dụng sự cố đường'}</Button><Button type="button" variant="ghost" disabled={busy} onClick={cancel}>Hủy</Button></div>
  </form>
}
