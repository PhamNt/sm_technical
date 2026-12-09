import { useEffect, useRef, type ReactNode } from 'react'
import type { GeoCollection } from '@/api/client'
import { useReplay, type Selection } from '@/state/replay'
import { number } from '@/lib/format'
import { InspectorHeader } from './InspectorHeader'
import { roadTypeLabel } from '@/lib/sandboxLabels'

type Props = { graph: GeoCollection; selection: Extract<Selection, { kind: 'road' }>; onSelect?: (selection: Selection) => void; children?: ReactNode }

export function RoadInspector({ graph, selection, onSelect = useReplay.getState().select, children }: Props) {
  const panel = useRef<HTMLElement>(null)
  const candidates = graph.features.filter(f => selection.candidateIds.includes(f.id))
  const edge = candidates.find(f => f.id === selection.id)
  useEffect(() => {
    const closeOutside = (event: PointerEvent) => {
      if (event.target instanceof Node && !panel.current?.contains(event.target)) onSelect(null)
    }
    const closeEscape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onSelect(null)
    }
    document.addEventListener('pointerdown', closeOutside)
    document.addEventListener('keydown', closeEscape)
    return () => {
      document.removeEventListener('pointerdown', closeOutside)
      document.removeEventListener('keydown', closeEscape)
    }
  }, [onSelect])
  return <aside ref={panel} className="fleet-panel inspector road-inspector" aria-label="Chi tiết đường">
    <InspectorHeader category="CHI TIẾT ĐƯỜNG" title="Đoạn đường" close={() => onSelect(null)} closeLabel="Đóng chi tiết đường"/>
    <div className="panel-scroll">
    {candidates.length > 1 && <div className="road-candidates"><p>Có nhiều chiều đi tại vị trí này. Chọn chiều cần xem.</p>
      <div role="group" aria-label="Các cạnh đường ứng viên">{candidates.map(f => <button key={f.id} aria-pressed={selection.id === f.id}
        onClick={() => onSelect({ ...selection, id: f.id })}>
        <strong>{String(f.properties.u)} → {String(f.properties.v)}</strong><code>{f.id}</code>
      </button>)}</div></div>}
    {edge ? <dl className="detail-list">
      <div><dt>Mã đoạn đường</dt><dd><code>{edge.id}</code></dd></div>
      <div><dt>Chiều đi</dt><dd>{String(edge.properties.u)} → {String(edge.properties.v)}</dd></div>
      <div><dt>Chiều dài</dt><dd>{number(Number(edge.properties.length_meters))} m</dd></div>
      <div><dt>Loại đường</dt><dd>{roadTypeLabel(edge.properties.highway)}</dd></div>
    </dl> : <p className="road-hint">{candidates.length ? 'Chọn chiều đi để xem thông tin và làm nổi bật đoạn đường.' : 'Không tìm thấy đoạn đường trong mạng hiện tại.'}</p>}
    {edge && <details className="inspector-technical"><summary>Thông tin kỹ thuật</summary><dl className="detail-list"><div><dt>Khóa cạnh đường</dt><dd>{String(edge.properties.key)}</dd></div></dl></details>}
    {edge && children}
    </div><div className="panel-bottom">Chỉ áp dụng cho chiều đã chọn · Esc để đóng</div>
  </aside>
}
