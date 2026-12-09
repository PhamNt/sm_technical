import { render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { sandboxApi, type LiveRiskResponse } from '@/api/sandbox'
import { liveSession } from '@/test/live'
import { snapshot } from '@/test/fixtures'
import { LiveTaskRisk } from './LiveTaskRisk'

afterEach(() => vi.restoreAllMocks())

function fixture() {
  const session = liveSession()
  const task = { ...snapshot().tasks[0], task_id: 'task_1', assigned_trip: 'trip_1', pickup_completed: false }
  const data: LiveRiskResponse = { session_id: session.id, revision: session.revision, at: session.snapshot.at,
    model_version: 'catboost:test', support_scope: 'original_commit_only', provenance: {}, warnings: [], tasks: [{
      task_id: task.task_id, trip_id: 'trip_1', shipper_id: 's1', scored_at: session.snapshot.at,
      predicted_pickup_completion: task.deadline, deadline: task.deadline, slack_seconds: 0,
      late_probability: .73, status: 'scored', reason: null, model_version: 'catboost:test', source: 'live_original_committed_decision',
    }] }
  return { session, task, data }
}

it('shows an at-commit CatBoost probability with an explicit intervention limitation', async () => {
  const { session, task, data } = fixture()
  vi.spyOn(sandboxApi, 'risk').mockResolvedValue(data)
  render(<LiveTaskRisk session={session} tasks={[task]}/>)
  expect(await screen.findByText('Nguy cơ trễ: 73%')).toHaveAttribute('data-tone', 'danger')
  expect(screen.getByText(/chưa cập nhật theo chặn đường/)).toBeVisible()
  expect(sandboxApi.risk).toHaveBeenCalledWith(session.id)
})

it('does not request or invent a probability for an unassigned task', () => {
  const { session, task } = fixture()
  const request = vi.spyOn(sandboxApi, 'risk')
  render(<LiveTaskRisk session={session} tasks={[{ ...task, assigned_trip: null }]}/>)
  expect(screen.getByText('Chưa nhận chuyến nên chưa có dự báo.')).toBeVisible()
  expect(request).not.toHaveBeenCalled()
})

it('hides an out-of-range probability instead of showing zero risk', async () => {
  const { session, task, data } = fixture()
  data.tasks[0] = { ...data.tasks[0], status: 'unsupported', late_probability: null, reason: 'outside_train_range:task_quantity' }
  vi.spyOn(sandboxApi, 'risk').mockResolvedValue(data)
  render(<LiveTaskRisk session={session} tasks={[task]}/>)
  expect(await screen.findByText(/Ngoài phạm vi dữ liệu huấn luyện/)).toBeVisible()
  expect(screen.queryByText(/Nguy cơ trễ:/)).not.toBeInTheDocument()
})

it('does not display a probability from a different session revision', async () => {
  const { session, task, data } = fixture()
  data.revision += 1
  vi.spyOn(sandboxApi, 'risk').mockResolvedValue(data)
  render(<LiveTaskRisk session={session} tasks={[task]}/>)
  expect(await screen.findByText(/Dự báo đang đồng bộ/)).toBeVisible()
  expect(screen.queryByText(/Nguy cơ trễ:/)).not.toBeInTheDocument()
})
