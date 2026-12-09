import { useEffect, useState } from 'react'
import type { Task } from '@/api/client'
import { sandboxApi, type LiveSession, type LiveRiskResponse } from '@/api/sandbox'
import { number, nyTime } from '@/lib/format'
import { sandboxName } from '@/lib/sandboxLabels'
import { riskLevel } from './LateRiskAlerts'
import { StatusBadge } from './InspectorHeader'
import { Button } from './ui/button'

export function LiveTaskRisk({ session, tasks }: { session: LiveSession; tasks: Task[] }) {
  const [result, setResult] = useState<{ key: string; data?: LiveRiskResponse; error?: string } | null>(null)
  const [retry, setRetry] = useState(0)
  const key = `${session.id}:${session.revision}:${session.snapshot.at}`
  const assigned = tasks.some(t => t.assigned_trip)
  useEffect(() => {
    if (!assigned) return
    let ignore = false
    void sandboxApi.risk(session.id).then(data => { if (!ignore) setResult({ key, data }) })
      .catch(() => { if (!ignore) setResult({ key, error: 'Chưa tải được dự báo. Bạn vẫn có thể tiếp tục mô phỏng.' }) })
    return () => { ignore = true }
  }, [session.id, key, assigned, retry])
  if (!tasks.length) return null
  const response = result?.key === key ? result.data : undefined
  const synchronized = response?.session_id === session.id && response.revision === session.revision && response.at === session.snapshot.at
  const rows = synchronized ? response.tasks : []
  const error = result?.key === key ? result.error : null
  return <section className="live-risk-summary" aria-label="Dự báo trễ ban đầu">
    <h4 className="inspector-section-title">Dự báo ban đầu · CatBoost</h4>
    <p className="road-hint">Tính lúc xe nhận chuyến; chưa cập nhật theo chặn đường, ùn tắc hoặc sự cố xe.</p>
    {error ? <p className="road-hint">{error} <Button variant="ghost" size="sm" onClick={() => setRetry(n => n + 1)}>Thử lại dự báo</Button></p>
      : assigned && !response ? <p className="road-hint">Đang tải dự báo…</p>
        : assigned && !synchronized ? <p className="road-hint">Dự báo đang đồng bộ. Tạm dừng mô phỏng để xem rõ hơn.</p>
          : tasks.map(task => {
            const row = rows.find(r => r.task_id === task.task_id && r.trip_id === task.assigned_trip && r.model_version === response?.model_version
              && Date.parse(r.scored_at) <= Date.parse(session.snapshot.at))
            const level = row ? riskLevel(row) : null
            return <div className="live-risk-row" key={task.task_id}><strong>{sandboxName(task.task_id)}</strong>
              {!task.assigned_trip ? <p>Chưa nhận chuyến nên chưa có dự báo.</p>
                : row && level ? <><p><StatusBadge tone={level === 'high' ? 'danger' : level === 'medium' ? 'warning' : 'success'}>Nguy cơ trễ: {number(row.late_probability! * 100)}%</StatusBadge></p>
                  <p>Tính lúc {nyTime(row.scored_at)}{row.predicted_pickup_completion && ` · dự kiến lấy xong ${nyTime(row.predicted_pickup_completion)}`}</p>
                  {task.pickup_completed && <p>Đã lấy hàng · đây là dự báo lịch sử.</p>}</>
                  : <p>{row?.status === 'overdue_at_commit' ? 'Đã quá hạn khi nhận chuyến; không tính xác suất.'
                    : row?.reason?.startsWith('outside_train_range') ? 'Ngoài phạm vi dữ liệu huấn luyện; không hiển thị phần trăm.' : 'Chưa đủ dữ liệu phù hợp để tính xác suất.'}</p>}
            </div>
          })}
    <p className="road-hint">Mô hình nghiên cứu trên dữ liệu mô phỏng; chưa kiểm chứng riêng cho các tình huống can thiệp.</p>
  </section>
}
