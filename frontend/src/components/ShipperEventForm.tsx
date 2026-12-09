import { useState, type FormEvent } from 'react'
import type { LiveSession, ShipperEventDraft } from '@/api/sandbox'
import { nyTime } from '@/lib/format'
import { sandboxName } from '@/lib/sandboxLabels'
import { Button } from './ui/button'

type Props = { shipperId:string; initialType?:ShipperEventDraft['type']; session:LiveSession; busy:boolean; uncertain:boolean; error:string;
  submit:(draft?:ShipperEventDraft)=>Promise<unknown>; cancel:()=>void }

export function ShipperEventForm({shipperId,initialType,session,busy,uncertain,error,submit,cancel}:Props) {
  const [type,setType]=useState<ShipperEventDraft['type']>(initialType ?? 'SHIPPER_BREAKDOWN'), [scheduled,setScheduled]=useState(false)
  const [after,setAfter]=useState(1), [duration,setDuration]=useState(5), [invalid,setInvalid]=useState('')
  const start=Date.parse(session.snapshot.at)+(scheduled?after*60000:0), end=start+duration*60000
  const send=(e:FormEvent)=>{
    e.preventDefault();setInvalid('')
    if(uncertain){void submit();return}
    if(!Number.isInteger(duration)||duration<1||duration>120||(scheduled&&(!Number.isInteger(after)||after<1))||!Number.isFinite(start)||start>=Date.parse(session.snapshot.horizon)){
      setInvalid('Thời gian ảnh hưởng từ 1 đến 120 phút; sự cố phải bắt đầu trước giờ kết thúc mô phỏng.');return
    }
    void submit({type,shipper_id:shipperId,duration_seconds:duration*60,scheduled_at:scheduled?new Date(start).toISOString():null})
  }
  return <form className="new-task-form shipper-event-form" aria-label="Tạo sự cố xe" onSubmit={send}>
    <strong>Sự cố xe · {sandboxName(shipperId)}</strong><fieldset disabled={busy||uncertain}>
      {!initialType && <label>Loại sự cố xe<select aria-label="Loại sự cố xe" value={type} onChange={e=>setType(e.target.value as ShipperEventDraft['type'])}><option value="SHIPPER_BREAKDOWN">Xe hỏng</option><option value="SHIPPER_UNAVAILABLE">Xe tạm nghỉ</option></select></label>}
      <label>Thời điểm bắt đầu<select aria-label="Thời điểm bắt đầu" value={scheduled?'scheduled':'immediate'} onChange={e=>setScheduled(e.target.value==='scheduled')}><option value="immediate">Ngay lúc này</option><option value="scheduled">Lên lịch</option></select></label>
      {scheduled&&<label>Sau (phút)<input aria-label="Bắt đầu sau (phút)" type="number" required min={1} step={1} value={Number.isFinite(after)?after:''} onChange={e=>setAfter(e.target.valueAsNumber)}/></label>}
      <label>Thời gian ảnh hưởng (phút)<input aria-label="Thời gian ảnh hưởng (phút)" type="number" required min={1} max={120} step={1} value={Number.isFinite(duration)?duration:''} onChange={e=>setDuration(e.target.valueAsNumber)}/></label>
    </fieldset><p>{Number.isFinite(start)?nyTime(start):'—'} → {Number.isFinite(end)?nyTime(end):'—'} New York</p>
    <p>Xe đi hết đoạn đường hiện tại rồi dừng ở nút giao. Nếu đang lấy hoặc dỡ hàng, xe hoàn tất thao tác rồi dừng. Chuyến và hàng được giữ nguyên.</p>
    {end>Date.parse(session.snapshot.horizon)&&<p>Sự cố kéo dài quá giờ kết thúc: mô phỏng ghi nhận xe và hàng còn lại thực tế.</p>}
    {(invalid||error)&&<p className="task-form-error">{invalid||error}</p>}
    <div className="task-form-actions"><Button type="submit" disabled={busy}>{busy?'Đang gửi…':uncertain?'Thử lại cùng yêu cầu':'Áp dụng sự cố xe'}</Button><Button type="button" variant="ghost" disabled={busy} onClick={cancel}>Hủy</Button></div>
  </form>
}
