import { X } from 'lucide-react'
import type { ReactNode } from 'react'
import { Button } from './ui/button'

export function InspectorHeader({ category, title, close, closeLabel = 'Đóng chi tiết', busy = false }: {
  category: string; title: string; close?: () => void; closeLabel?: string; busy?: boolean
}) {
  return <div className="panel-heading inspector-heading"><div><span className="eyebrow">{category}</span><h3>{title}</h3></div>
    {close && <Button variant="ghost" size="icon" aria-label={closeLabel} disabled={busy} onClick={close}><X size={16}/></Button>}
  </div>
}

export function StatusBadge({ tone = 'neutral', children }: {
  tone?: 'neutral' | 'success' | 'info' | 'warning' | 'danger'; children: ReactNode
}) {
  return <span className="sandbox-status" data-tone={tone}>{children}</span>
}
