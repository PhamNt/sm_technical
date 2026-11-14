import { useState } from 'react'
import type { LateRiskResponse, LateRiskTask, Snapshot } from '@/api/client'
import { useReplay } from '@/state/replay'
import { nyTime, number, shortId, errorLabel, jobLabel } from '@/lib/format'
import { Badge } from '@/components/ui/badge'

// Display conventions only; not tuned clinical/business decision thresholds.
export function riskLevel(row: LateRiskTask) {
  if (row.status !== 'scored' || row.late_probability === null) return null
  return row.late_probability >= .7 ? 'high' : row.late_probability >= .3 ? 'medium' : 'low'
}
const levelLabels = { high: 'Cao', medium: 'Trung bình', low: 'Thấp' }
const statuses = { scored: 'Đã chấm', overdue_at_commit: 'Đã quá hạn khi nhận chuyến', unsupported: 'Không hỗ trợ' }

export function visibleRiskRows(risk: LateRiskResponse, snapshot: Snapshot, playhead: number) {
  if (risk.replay_id !== snapshot.replay_id || risk.at !== snapshot.at) return []
  const cutoff = Math.min(Date.parse(snapshot.at), playhead)
  return risk.tasks.filter(row => {
    const task = snapshot.tasks.find(t => t.task_id === row.task_id)
    const trip = snapshot.trips.find(t => t.trip_id === row.trip_id)
    return task && trip && task.assigned_trip === row.trip_id && trip.shipper_id === row.shipper_id && trip.task_ids.includes(row.task_id)
      && Date.parse(task.release_time) <= cutoff && Date.parse(trip.submitted_at) <= cutoff && Date.parse(row.scored_at) <= cutoff
      && row.model_version === risk.model_version
  })
}

export function LateRiskAlerts() {
  const { risk, riskError, snapshot, job, playhead, playing, selection } = useReplay()
  const [shipper, setShipper] = useState('all'), [status, setStatus] = useState('all'), [sort, setSort] = useState('desc')
  const [progress, setProgress] = useState('active')
  const synchronized = job?.status === 'ready' && risk && snapshot && risk.replay_id === job.replay_id && snapshot.replay_id === job.replay_id
    && risk.at === snapshot.at && Date.parse(risk.at) <= playhead && (playing || Date.parse(risk.at) === playhead)
  const rows = synchronized ? visibleRiskRows(risk, snapshot, playhead) : []
  const taskLookup = new Map(snapshot?.tasks.map(t => [t.task_id, t]) ?? [])
  const completed = (row: LateRiskTask) => {
    const task = taskLookup.get(row.task_id)
    return !!task?.pickup_completed && !!task.pickup_completed_at && Date.parse(task.pickup_completed_at) <= Math.min(playhead, Date.parse(snapshot!.at))
  }
  const filtered = rows.filter(r => (shipper === 'all' || r.shipper_id === shipper) && (status === 'all' || r.status === status)
    && (progress === 'all' || completed(r) === (progress === 'historical'))).sort((a, b) => {
    // Null probabilities remain last in either direction; overdue is a rule, not 100% ML.
    if (a.late_probability === null && b.late_probability !== null) return 1
    if (b.late_probability === null && a.late_probability !== null) return -1
    return (sort === 'desc' ? -1 : 1) * ((a.late_probability ?? 0) - (b.late_probability ?? 0)) || a.task_id.localeCompare(b.task_id)
  })
  let message = ''
  if (!job) message = 'Chuẩn bị phát lại để xem cảnh báo từ các chuyến đã cam kết.'
  else if (job.status !== 'ready') message = `${jobLabel(job.status)}. ${job.status === 'failed' || job.status === 'evicted' ? 'Hãy chuẩn bị phát lại lần nữa.' : 'Chờ dữ liệu phát lại sẵn sàng.'}`
  else if (riskError) message = `Không tải được cảnh báo: ${errorLabel(riskError)}. Thử lại bằng cách di chuyển playhead hoặc chuẩn bị lại.`
  else if (!synchronized) message = 'Đang đồng bộ cảnh báo với thời điểm đang xem…'
  else if (!rows.length) message = 'Chưa có Task thuộc chuyến đã cam kết tại thời điểm này.'
  else if (!filtered.length) message = 'Không có Task khớp bộ lọc. Có thể chọn tất cả hoặc xem dự báo lịch sử.'
  return <section className="risk-panel" aria-label="Cảnh báo pickup trễ">
    <div className="risk-heading"><div><span className="eyebrow">LATE RISK ALERTS</span><h3>Cảnh báo lấy hàng trễ</h3></div><Badge variant="outline">CatBoost · chỉ hiển thị</Badge></div>
    <p className="risk-note">Dự báo tại lúc nhận chuyến, không cập nhật ETA theo playhead. Traffic V2 là giao thông tổng hợp (synthetic); mới kiểm chứng trên dữ liệu phát triển (development validation), chưa xác nhận bằng seed mới. Không thay đổi điều phối.</p>
    <p className="risk-thresholds">Quy ước UI, không phải ngưỡng tối ưu: thấp &lt;30% · trung bình 30–&lt;70% · cao ≥70%. Quá hạn tại commit là trạng thái theo quy tắc, không phải xác suất 100%.</p>
    <div className="risk-filters">
      <label>Nhân viên<select aria-label="Lọc nhân viên cảnh báo" value={shipper} onChange={e => setShipper(e.target.value)}><option value="all">Tất cả nhân viên</option>{snapshot?.shippers.map(s => <option key={s.shipper_id} value={s.shipper_id}>{shortId(s.shipper_id)}</option>)}</select></label>
      <label>Trạng thái<select aria-label="Lọc trạng thái cảnh báo" value={status} onChange={e => setStatus(e.target.value)}><option value="all">Tất cả trạng thái</option>{Object.entries(statuses).map(([id, text]) => <option key={id} value={id}>{text}</option>)}</select></label>
      <label>Tiến độ<select aria-label="Lọc tiến độ cảnh báo" value={progress} onChange={e => setProgress(e.target.value)}><option value="active">Chưa lấy xong</option><option value="historical">Đã lấy · dự báo lịch sử</option><option value="all">Tất cả tiến độ</option></select></label>
      <label>Sắp xếp<select aria-label="Sắp xếp xác suất trễ" value={sort} onChange={e => setSort(e.target.value)}><option value="desc">Xác suất cao trước</option><option value="asc">Xác suất thấp trước</option></select></label>
    </div>
    {message ? <p className="risk-empty" role={riskError ? 'alert' : 'status'}>{message}</p> : <>
      <p className="risk-count">{filtered.length} Task · {rows.filter(r => !completed(r)).length} chưa lấy xong · {rows.filter(completed).length} dự báo lịch sử · {nyTime(risk!.at)} New York</p>
      <div className="risk-list">{filtered.map(row => {
        const level = riskLevel(row), historical = completed(row)
        return <article key={row.task_id} className={`risk-item ${historical ? 'risk-historical' : ''}`} data-task-id={row.task_id}>
          <div className="risk-item-heading"><button className="risk-task-link" aria-label={`Xem ${row.task_id} trên bản đồ`} aria-pressed={selection?.kind === 'task' && selection.id === row.task_id} onClick={() => useReplay.getState().select({ kind: 'task', id: row.task_id })}>{shortId(row.task_id)}</button>
            <span className={`risk-level ${level ?? 'unavailable'}`}>{level ? `${levelLabels[level]} · ${number(row.late_probability! * 100)}%` : '— · không có xác suất ML'}</span></div>
          <p>{row.shipper_id ? shortId(row.shipper_id) : 'Thiếu nhân viên'} · {row.trip_id ? shortId(row.trip_id) : 'Thiếu chuyến'} · {statuses[row.status]} <code>{row.status}</code></p>
          <dl><div><dt>ETA lấy hàng gốc</dt><dd>{row.predicted_pickup_completion ? nyTime(row.predicted_pickup_completion) : 'Không có dữ liệu'}</dd></div><div><dt>Hạn lấy hàng</dt><dd>{row.deadline ? nyTime(row.deadline) : 'Không có dữ liệu'}</dd></div><div><dt>Slack gốc</dt><dd>{row.slack_seconds === null ? 'Không có dữ liệu' : `${number(row.slack_seconds)} giây`}</dd></div><div><dt>Dự báo tại commit</dt><dd>{nyTime(row.scored_at)} New York</dd></div></dl>
          {row.reason && <p className="risk-reason">Lý do: {row.reason}</p>}
          <p className="risk-progress">{historical ? `Đã lấy hàng lúc ${nyTime(taskLookup.get(row.task_id)!.pickup_completed_at!)} · Dự báo lịch sử, không phải cảnh báo đang chờ` : 'Chưa lấy xong tại playhead · cảnh báo đang theo dõi'}</p>
        </article>
      })}</div>
    </>}
    {synchronized && <details className="risk-provenance"><summary>Phiên bản mô hình và nguồn dự báo</summary><p>{risk.model_version}</p><p>{risk.support_scope}</p>{Object.entries(risk.provenance).map(([k, v]) => <p key={k}>{k}: {v}</p>)}</details>}
  </section>
}
