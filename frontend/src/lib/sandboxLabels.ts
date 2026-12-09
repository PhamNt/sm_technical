import type { Shipper } from '@/api/client'
import type { ShipperEffect } from '@/api/sandbox'
import { eventLabel, stateLabel } from './format'

export const sandboxEventNames = {
  NEW_TASK: 'Thêm đơn lấy hàng',
  ROAD_BLOCK: 'Chặn đường',
  TRAFFIC_CONGESTION: 'Gây ùn tắc',
  SHIPPER_BREAKDOWN: 'Xe hỏng',
  SHIPPER_UNAVAILABLE: 'Xe tạm nghỉ',
} as const

export const sandboxName = (id: string) => {
  if (id === 'depot') return 'Kho trung tâm'
  if (id.startsWith('shop_')) return `Cửa hàng ${id.slice(5)}`
  if (id.startsWith('shipper_')) return `Xe ${id.slice(8)}`
  if (id.startsWith('trip_')) return `Chuyến ${id.slice(5)}`
  if (id.startsWith('live_task_')) return `Đơn bổ sung ${id.slice(10)}`
  if (id.startsWith('task_')) return `Đơn ${id.slice(5)}`
  return id
}
export const incidentPhaseLabel = (phase: string) => ({
  stopping_at_node: 'Đang đến điểm dừng an toàn', finishing_service: 'Hoàn tất lấy / dỡ hàng rồi dừng',
  stopped: 'Đã dừng do sự cố', horizon_stopped: 'Chưa phục hồi khi mô phỏng kết thúc',
}[phase] ?? 'Đang gặp sự cố')

export function sandboxLogLabel(event: string): string {
  const labels: Record<string, string> = {
    NEW_TASK_APPLIED: 'Đã thêm đơn lấy hàng', SHIPPER_STOPPED: 'Xe đã dừng do sự cố',
    SHIPPER_RECOVERED: 'Xe đã phục hồi', ROAD_WAITING: 'Xe đang chờ đường mở',
    ROAD_RESUMED: 'Xe tiếp tục di chuyển', ROAD_REROUTED: 'Xe đã đổi tuyến',
  }
  if (labels[event]) return labels[event]
  for (const [type, name] of Object.entries(sandboxEventNames)) {
    if (event === `${type}_SCHEDULED`) return `Đã lên lịch: ${name}`
    if (event === `${type}_STARTED`) return `Bắt đầu: ${name}`
    if (event === `${type}_EXPIRED`) return `Hết hiệu lực: ${name}`
  }
  return eventLabel(event)
}

export function shipperStatus(ship: Shipper, effect?: ShipperEffect): {
  label: string; tone: 'neutral' | 'success' | 'info' | 'warning' | 'danger'
} {
  if (effect) return { label: incidentPhaseLabel(effect.phase), tone: ['stopped', 'horizon_stopped'].includes(effect.phase) ? 'danger' : 'warning' }
  return { label: stateLabel(ship.state), tone: ship.state === 'WAITING_ROAD' ? 'danger'
    : ship.state === 'SHIPPER_UNAVAILABLE' ? 'warning' : ship.state === 'IDLE' ? 'neutral'
      : ship.state === 'WAITING' ? 'warning' : 'info' }
}

export const roadTypeLabel = (value: unknown): string => {
  if (Array.isArray(value)) return value.map(roadTypeLabel).join(', ')
  const name = String(value ?? '')
  return ({ motorway: 'Đường cao tốc', trunk: 'Đường trục', primary: 'Đường chính', secondary: 'Đường liên khu',
    tertiary: 'Đường khu vực', residential: 'Đường dân cư', service: 'Đường phục vụ', unclassified: 'Đường địa phương',
    living_street: 'Đường khu dân cư', pedestrian: 'Phố đi bộ', footway: 'Lối đi bộ', cycleway: 'Đường xe đạp',
    primary_link: 'Nhánh đường chính', secondary_link: 'Nhánh đường liên khu', trunk_link: 'Nhánh đường trục',
  }[name] ?? (name || 'Chưa có thông tin'))
}

export const sandboxErrorLabel = (message: string) => ({
  'Choose an existing shop; the depot cannot receive pickup tasks': 'Hãy chọn một cửa hàng trong mô phỏng. Kho không nhận đơn lấy hàng.',
  'Whole task quantity exceeds available shipper capacity': 'Số kiện vượt sức chứa của xe. Hãy giảm số kiện trong đơn.',
  'Release must be at or after the current simulation clock and before horizon': 'Thời điểm tạo đơn phải từ hiện tại đến trước giờ kết thúc mô phỏng.',
  'Require release <= ready_time <= deadline <= horizon': 'Hàng phải sẵn sàng trước hạn lấy hàng; hạn lấy hàng không vượt giờ kết thúc mô phỏng.',
  'Choose a shipper belonging to this session': 'Hãy chọn một xe thuộc phiên mô phỏng hiện tại.',
  'Require current clock <= start < horizon and a positive duration': 'Sự cố phải bắt đầu từ hiện tại đến trước giờ kết thúc, với thời gian ảnh hưởng lớn hơn 0.',
  'Unknown directed edge; use its exact u:v:key ID': 'Không tìm thấy đoạn đường theo chiều đã chọn. Hãy chọn lại đoạn đường.',
  'Require current clock <= start < end <= horizon': 'Thời gian bắt đầu và kết thúc sự cố phải nằm trong thời gian mô phỏng còn lại.',
  'Event time is outside simulation horizon': 'Thời điểm áp dụng nằm ngoài thời gian mô phỏng.',
  'Session revision changed; refresh before submitting': 'Mô phỏng vừa cập nhật. Hãy kiểm tra thông tin rồi áp dụng lại.',
  'Task ID already exists, including unreleased tasks': 'Mã đơn đã tồn tại. Đơn mới chưa được tạo.',
  'Session is already at its horizon': 'Mô phỏng đã đến giờ kết thúc. Hãy tạo phiên mới để thử tiếp.',
  'Session NEW_TASK budget exhausted': 'Phiên này đã đạt giới hạn tạo đơn. Hãy tạo phiên mới để thử tiếp.',
  'Session road event budget exhausted': 'Phiên này đã đạt giới hạn sự cố đường. Hãy tạo phiên mới để thử tiếp.',
  'Session shipper event budget exhausted': 'Phiên này đã đạt giới hạn sự cố xe. Hãy tạo phiên mới để thử tiếp.',
  'Insufficient queue or event log capacity': 'Phiên này đã đạt giới hạn lưu sự kiện. Hãy tạo phiên mới để thử tiếp.',
}[message] ?? message)

