import { fireEvent, render, screen, within } from '@testing-library/react'
import { beforeEach, expect, it } from 'vitest'
import type { GeoCollection } from '@/api/client'
import { useReplay } from '@/state/replay'
import { FleetPanel } from './ReplayPanels'

const graph: GeoCollection = { type: 'FeatureCollection', features: [
  { type: 'Feature', id: '10:20:0', geometry: { type: 'LineString', coordinates: [[0, 0], [1, 1]] }, properties: { u: 10, v: 20, key: 0, length_meters: 125.5, highway: 'primary' } },
  { type: 'Feature', id: '20:10:1', geometry: { type: 'LineString', coordinates: [[1, 1], [0, 0]] }, properties: { u: 20, v: 10, key: 1, length_meters: 125.5, highway: ['primary', 'residential'] } },
] }
beforeEach(() => useReplay.setState(useReplay.getInitialState(), true))

it('inspects a road before replay preparation without changing playback state', () => {
  useReplay.setState({ selection: { kind: 'road', id: '10:20:0', candidateIds: ['10:20:0'] }, playing: true, playhead: 1234 })
  render(<FleetPanel graph={graph}/>)
  const panel = screen.getByRole('complementary', { name: 'Chi tiết đường' })
  expect(within(panel).getByText('10:20:0')).toBeVisible()
  expect(within(panel).getByText('10 → 20')).toBeVisible()
  expect(within(panel).getByText('0')).not.toBeVisible()
  expect(within(panel).getByText('125,5 m')).toBeVisible()
  expect(within(panel).getByText('Đường chính')).toBeVisible()
  expect(useReplay.getState()).toMatchObject({ snapshot: null, playing: true, playhead: 1234 })
})

it('requires an explicit choice between coincident directed edges and allows changing direction', () => {
  useReplay.setState({ selection: { kind: 'road', id: null, candidateIds: graph.features.map(f => f.id) } })
  render(<FleetPanel graph={graph}/>)
  const group = screen.getByRole('group', { name: 'Các cạnh đường ứng viên' })
  expect(within(group).getAllByRole('button', { pressed: false })).toHaveLength(2)
  expect(screen.queryByText('Mã đoạn đường')).not.toBeInTheDocument()
  fireEvent.click(within(group).getByRole('button', { name: /20 → 10/ }))
  expect(useReplay.getState().selection?.id).toBe('20:10:1')
  expect(screen.getByText('Đường chính, Đường dân cư')).toBeVisible()
  fireEvent.click(within(group).getByRole('button', { name: /10 → 20/ }))
  expect(useReplay.getState().selection?.id).toBe('10:20:0')
})

it.each(['escape', 'outside', 'button'])('closes via %s without pausing replay', method => {
  useReplay.setState({ selection: { kind: 'road', id: '10:20:0', candidateIds: ['10:20:0'] }, playing: true })
  render(<FleetPanel graph={graph}/>)
  if (method === 'escape') fireEvent.keyDown(document, { key: 'Escape' })
  if (method === 'outside') fireEvent.pointerDown(document.body)
  if (method === 'button') fireEvent.click(screen.getByRole('button', { name: 'Đóng chi tiết đường' }))
  expect(screen.queryByRole('complementary', { name: 'Chi tiết đường' })).not.toBeInTheDocument()
  expect(useReplay.getState()).toMatchObject({ selection: null, playing: true })
})

it('does not close when using the candidate controls inside the inspector', () => {
  useReplay.setState({ selection: { kind: 'road', id: null, candidateIds: graph.features.map(f => f.id) } })
  render(<FleetPanel graph={graph}/>)
  fireEvent.pointerDown(screen.getByRole('group', { name: 'Các cạnh đường ứng viên' }))
  expect(screen.getByRole('complementary', { name: 'Chi tiết đường' })).toBeVisible()
})
