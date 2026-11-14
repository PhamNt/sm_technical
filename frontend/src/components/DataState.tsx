import { AlertTriangle, FlaskConical, RefreshCw, ShieldCheck } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { errorLabel } from '@/lib/format'
export function DataState({ error, retry, text = 'Đang tải dữ liệu đã xác minh…' }: { error?: string; retry?: () => void; text?: string }) {
  return <div className={`data-state ${error ? 'is-error' : ''}`} role={error ? 'alert' : 'status'}>{error ? <AlertTriangle size={24}/> : <FlaskConical size={24}/>}<h3>{error ? 'Không có dữ liệu' : text}</h3>{error && <><p>{errorLabel(error)}</p><Button variant="outline" onClick={retry}><RefreshCw size={14}/>Thử lại</Button></>}</div>
}
export function SimulationNote() {
  return <div className="simulation-note"><ShieldCheck size={17}/><p>Giao thông V2 là <strong>mô phỏng tổng hợp có tham khảo dữ liệu</strong>. Các chiến lược dùng chung kịch bản và điều kiện giao thông. Kết quả này chưa chứng minh hiệu quả trong giao thông Manhattan thực tế.</p></div>
}
