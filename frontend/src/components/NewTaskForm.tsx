import { useState, type FormEvent } from 'react'
import type { LiveSession, NewTaskDraft } from '@/api/sandbox'
import { nyTime } from '@/lib/format'
import { Button } from './ui/button'

type Props = { shopId: string; session: LiveSession; busy: boolean; uncertain: boolean; error: string;
  submit: (draft?: NewTaskDraft) => Promise<unknown>; cancel: () => void }

export function NewTaskForm({ shopId, session, busy, uncertain, error, submit, cancel }: Props) {
  const [quantity, setQuantity] = useState(1), [ready, setReady] = useState(0), [deadline, setDeadline] = useState(30)
  const [scheduled, setScheduled] = useState(false), [after, setAfter] = useState(5), [localError, setLocalError] = useState('')
  const release = Date.parse(session.snapshot.at) + (scheduled ? after * 60_000 : 0)
  const maxQuantity = Math.min(10, Math.max(...session.snapshot.shippers.map(s => s.capacity_parcels)))
  const send = (event: FormEvent) => {
    event.preventDefault(); setLocalError('')
    if (uncertain) { void submit(); return }
    if (![quantity, ready, deadline, ...(scheduled ? [after] : [])].every(Number.isInteger) || quantity < 1 || quantity > maxQuantity || ready < 0 || deadline < 1 || (scheduled && after < 1)) {
      setLocalError('Nhập số nguyên hợp lệ cho số kiện và thời gian.'); return
    }
    if (ready > deadline) { setLocalError('Giờ sẵn sàng phải không sau hạn lấy hàng.'); return }
    if (!Number.isFinite(release) || release + deadline * 60_000 > Date.parse(session.snapshot.horizon)) {
      setLocalError('Thời điểm tạo đơn và hạn lấy hàng phải nằm trước giờ kết thúc mô phỏng.'); return
    }
    void submit({ type: 'NEW_TASK', shop_id: shopId, quantity, ready_delay_seconds: ready * 60,
      deadline_offset_seconds: deadline * 60, scheduled_at: scheduled ? new Date(release).toISOString() : null })
  }
  return <form className="new-task-form" aria-label="Thêm đơn lấy hàng" onSubmit={send}>
    <strong>Thêm đơn lấy hàng</strong>
    <fieldset disabled={busy || uncertain}>
      <label>Số kiện<input aria-label="Số kiện" type="number" required min={1} max={maxQuantity} step={1} value={Number.isFinite(quantity) ? quantity : ''} onChange={e => setQuantity(e.target.valueAsNumber)}/></label>
      <label>Hàng sẵn sàng sau (phút)<input aria-label="Hàng sẵn sàng sau (phút)" type="number" required min={0} max={540} step={1} value={Number.isFinite(ready) ? ready : ''} onChange={e => setReady(e.target.valueAsNumber)}/></label>
      <label>Hạn lấy hàng sau (phút)<input aria-label="Hạn lấy hàng sau (phút)" type="number" required min={1} max={540} step={1} value={Number.isFinite(deadline) ? deadline : ''} onChange={e => setDeadline(e.target.valueAsNumber)}/></label>
      <label>Thời điểm tạo<select aria-label="Thời điểm tạo đơn" value={scheduled ? 'scheduled' : 'immediate'} onChange={e => setScheduled(e.target.value === 'scheduled')}><option value="immediate">Ngay lúc này</option><option value="scheduled">Lên lịch trước</option></select></label>
      {scheduled && <label>Sau (phút mô phỏng)<input aria-label="Sau (phút mô phỏng)" type="number" required min={1} max={540} step={1} value={Number.isFinite(after) ? after : ''} onChange={e => setAfter(e.target.valueAsNumber)}/></label>}
    </fieldset>
    <p>Tạo lúc {Number.isFinite(release) ? nyTime(release) : '—'} (giờ New York). Thời gian chuẩn bị và hạn lấy hàng tính từ lúc tạo đơn.</p>
    {(localError || error) && <p className="task-form-error">{localError || error}</p>}
    <div className="task-form-actions"><Button type="submit" disabled={busy}>{busy ? 'Đang gửi…' : uncertain ? 'Thử lại cùng yêu cầu' : 'Tạo đơn lấy hàng'}</Button><Button type="button" variant="ghost" disabled={busy} onClick={cancel}>Hủy</Button></div>
  </form>
}
