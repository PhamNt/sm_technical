import type { EventPage, GeoCollection, Metrics, ReplayJob, RunResult, Scenario, Snapshot, LateRiskResponse } from '@/api/client'

// Small unit fixtures, never used by the application or its production data path.
export const start = Date.parse('2019-03-04T13:00:00Z')
export const scenario: Scenario = {
  scope: 'experiment_catalog_metadata', scenario_id: 'fixture', task_count: 2, total_parcels: 7,
  deadline_minutes: 30, demand_seed: 11001, traffic_seed: 7301, start_time: new Date(start).toISOString(),
  horizon: '2019-03-04T22:00:00Z', service_seconds: {}, shippers: [],
  algorithms: ['greedy_fleet_v2', 'alns_online_v1'], provenance: {},
}
export const job: ReplayJob = { replay_id: 'fixture__greedy_fleet_v2', scenario_id: 'fixture', algorithm: 'greedy_fleet_v2', status: 'ready' }
export const geo: GeoCollection = { type: 'FeatureCollection', features: [] }
export const risk = (time = start): LateRiskResponse => ({ replay_id: job.replay_id, at: new Date(time).toISOString(),
  model_version: 'catboost:unit-fixture', tasks: [], provenance: { model_sha256: 'unit-fixture' }, support_scope: 'original_commit_only', warnings: [] })
export const metrics: Metrics = {
  released_tasks: 1, pickup_completed_tasks: 1, unpicked_released_tasks: 0, realized_objective_U_L_T: null,
  on_time_pickup_tasks: 1, late_pickup_tasks: 0, pickup_lateness_seconds: 0, executed_travel_seconds: 60,
  executed_distance_meters: 400, picked_parcels: 3, depot_unloaded_parcels: 0, onboard_parcels: 3,
  started_trips: 1, completed_trips: 0, unfinished_trips: 1, committed_predicted_leg_seconds: 120,
  predicted_executed_travel_seconds: null,
}
export const snapshot = (time = start): Snapshot => ({
  api_version: 'dashboard-v1', replay_id: job.replay_id, at: new Date(time).toISOString(),
  elapsed_simulation_seconds: (time - start) / 1000, horizon: scenario.horizon, finished: false,
  objective_contract: 'released-fleet-v1', metrics, shippers: [], trips: [], tasks: [{
    task_id: 'released-1', shop_id: 'shop-1', quantity_parcels: 3, release_time: scenario.start_time,
    ready_time: scenario.start_time, deadline: '2019-03-04T13:30:00Z', status: 'COMPLETED',
    assigned_trip: 'trip-1', pickup_completed: true, pickup_completed_at: scenario.start_time,
    depot_unloaded: false, depot_unloaded_at: null,
  }],
})
export const eventPage: EventPage = { replay_id: job.replay_id, until: scenario.start_time, events: [], next_after_index: -1, has_more: false }
export const result: RunResult = {
  replay_id: job.replay_id, scenario_id: scenario.scenario_id, algorithm: job.algorithm, horizon: scenario.horizon,
  metrics: { ...metrics, released_tasks: 2, realized_objective_U_L_T: [1, 0, 999], executed_travel_seconds: 999 },
  simulated_horizon_seconds: 32400, runtime_seconds: { planner_seconds: 5 }, execution_counts: {}, provenance: {},
  operational_sha256: 'unit-fixture', scope: 'verified_final_historical_result',
}
export function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>(done => { resolve = done })
  return { promise, resolve }
}
