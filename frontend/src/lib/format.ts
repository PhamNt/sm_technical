import type { Algorithm } from '@/api/client'
export const algorithms: Record<Algorithm, string> = { greedy_fleet_v2: 'Greedy Fleet V2', alns_online_v1: 'ALNS Online V1' }
export const colors = ['#16816b', '#4879c8', '#cb8a2e', '#9a63bd']
export const shipColor = (id: string) => colors[(Number(id.match(/\d+$/)?.[0] ?? 1) - 1) % colors.length]
export const number = (n: number) => new Intl.NumberFormat('vi-VN', { maximumFractionDigits: 1 }).format(n)
export function duration(seconds: number) {
  if (seconds < 60) return `${number(seconds)} giây`
  if (seconds < 3600) return `${number(seconds / 60)} phút`
  return `${number(seconds / 3600)} giờ`
}
export const nyTime = (value: string | number) => new Intl.DateTimeFormat('vi-VN', { timeZone: 'America/New_York', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false }).format(new Date(value))
export const stateLabel = (state: string) => ({ SHIPPER_UNAVAILABLE: 'Không khả dụng', WAITING_ROAD: 'Chờ đường mở', IDLE: 'Tại kho', TRAVELLING: 'Đang di chuyển', WAITING: 'Chờ hàng sẵn sàng', PICKING: 'Đang lấy hàng', UNLOADING: 'Đang dỡ hàng', COMPLETED: 'Đã lấy hàng', PENDING: 'Chờ xử lý', ASSIGNED: 'Đã phân công', TRUNCATED_AT_HORIZON: 'Dừng tại giờ kết thúc', ACTIVE: 'Đang thực hiện', RESERVED: 'Đã nhận chuyến', HORIZON_STOPPED: 'Dừng tại giờ kết thúc', READY_TO_DEPART: 'Sẵn sàng khởi hành' }[state] ?? state)
export const tripStateLabel = (state: string) => state === 'COMPLETED' ? 'Đã về kho và dỡ xong' : stateLabel(state)
export const jobLabel = (state: string) => ({ queued: 'Đang chờ', preparing: 'Đang chuẩn bị', ready: 'Sẵn sàng', failed: 'Thất bại', evicted: 'Đã giải phóng bộ nhớ' }[state] ?? state)
export const shortId = (id: string) => id === 'depot' ? 'Kho' : id.replace('shipper_', 'Nhân viên ').replace('trip_', 'Chuyến ').replace('shop_', 'Cửa hàng ').replace('task_', 'Nhiệm vụ ')
export const eventLabel = (event: string) => ({
  TASK_RELEASED: 'Công bố nhiệm vụ', TASK_ASSIGNED: 'Phân công nhiệm vụ',
  TRIP_STARTED: 'Bắt đầu chuyến', TRIP_COMPLETED: 'Hoàn tất chuyến',
  SHIPPER_DEPARTED: 'Nhân viên khởi hành', SHIPPER_ARRIVED: 'Nhân viên đến nơi',
  EDGE_ARRIVED: 'Đi hết cạnh đường', PICKUP_STARTED: 'Bắt đầu lấy hàng',
  PICKUP_COMPLETED: 'Hoàn tất lấy hàng', UNLOAD_STARTED: 'Bắt đầu dỡ hàng',
  UNLOAD_COMPLETED: 'Hoàn tất dỡ hàng', TRIP_TRUNCATED: 'Chuyến dừng tại giờ kết thúc',
  TRIP_TRUNCATED_AT_HORIZON: 'Chuyến dừng tại giờ kết thúc',
  SIMULATION_FINISHED: 'Kết thúc mô phỏng', DEPOT_ARRIVED: 'Về đến kho',
}[event] ?? event)
export const provenanceLabel = (key: string) => ({
  model_sha256: 'SHA256 mô hình', graph_sha256: 'SHA256 mạng đường',
  calibration_sha256: 'SHA256 hiệu chỉnh giao thông', scenario_sha256: 'SHA256 kịch bản',
  traffic_realization_id: 'Mã hiện thực giao thông', traffic_seed: 'Seed giao thông',
  demand_seed: 'Seed nhu cầu', scenario_seed: 'Seed kịch bản',
  objective_contract: 'Quy ước mục tiêu', traffic_version: 'Phiên bản giao thông',
  algorithm: 'Thuật toán', algorithm_version: 'Phiên bản thuật toán',
  artifact_sha256: 'SHA256 tệp kết quả',
  traffic_implementation: 'Bản triển khai giao thông',
}[key] ?? key)
export const errorLabel = (message: string) => ({
  'Use an ISO 8601 timestamp with UTC offset': 'Thời gian cần đúng định dạng ISO 8601 và có múi giờ.',
  'Unknown allowed scenario ID': 'Không tìm thấy kịch bản được phép xem.',
  'Replay time must lie within scenario start and horizon': 'Thời điểm phát lại phải nằm trong khoảng mô phỏng.',
  'Unsupported algorithm': 'Thuật toán không được hỗ trợ.',
  'Replay preparation is closed': 'Dịch vụ chuẩn bị phát lại đã đóng.',
  'At most two replay preparation jobs may be outstanding': 'Chỉ được chuẩn bị tối đa hai lượt phát lại cùng lúc. Hãy chờ rồi thử lại.',
  'Replay job registry full': 'Danh sách phát lại đã đầy. Hãy chờ rồi thử lại.',
  'Unknown replay job': 'Không tìm thấy lượt phát lại.',
  'Prepare a ready replay before requesting timeline data': 'Hãy chuẩn bị lượt phát lại trước khi xem dòng thời gian.',
  'Artifact or replay reconstruction failed verification': 'Tệp kết quả hoặc dữ liệu phát lại không vượt qua kiểm tra xác minh.',
  'Invalid dashboard request': 'Yêu cầu bảng điều khiển không hợp lệ.',
  'Verified dashboard data unavailable': 'Không truy cập được dữ liệu bảng điều khiển đã xác minh.',
  'Runs do not have matching scenario/traffic/model inputs': 'Các lượt chạy không có cùng đầu vào kịch bản, giao thông và mô hình.',
}[message] ?? message)

export const shipperPhaseLabel = (phase:string) => ({ stopping_at_node:'Dừng tại node kế tiếp', finishing_service:'Hoàn tất pickup/unload rồi dừng', stopped:'Đã dừng do sự cố', horizon_stopped:'Dừng tại horizon' }[phase] ?? phase)
