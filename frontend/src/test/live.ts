import type { LiveSession, TaskEvent, TaskEventResponse, RoadEventResponse, ShipperEventResponse } from '@/api/sandbox'
import { metrics, start } from './fixtures'

export function liveSession(revision = 0, seconds = revision * 60): LiveSession {
  return { id: 'live-1', scenario_id: 'load_30', algorithm: 'greedy_fleet_v2', revision, status: 'active',
    snapshot: { session_id: 'live-1', at: new Date(start + seconds * 1000).toISOString(), horizon: new Date(start+3600_000).toISOString(),
      elapsed_simulation_seconds: seconds, finished: false, objective_contract: 'released-fleet-v1',
      tasks: [], shippers: [], trips: [], metrics: { ...metrics, released_tasks: 0, pickup_completed_tasks: 0, picked_parcels: 0, onboard_parcels: 0 } },
    routes: { type: 'FeatureCollection', features: [] }, events: [], event_schedule: [], road_events: [], road_overlay: { revision: 0, edges: [], policy: 'unit-fixture' }, shipper_events:[], shipper_overlay:{revision:0,shippers:[],policy:'unit-fixture'}, event_count: 0, queue_size: 1,
    requested_until: new Date(start+seconds*1000).toISOString(), reached_target: true, limits: { max_advance_seconds: 300 },
  }
}

export function shipperEventResponse(status:'active'|'scheduled'|'expired'='active'):ShipperEventResponse {
  const session=liveSession(1,0)
  const event={event_id:'shipper-event-1',type:'SHIPPER_BREAKDOWN' as const,shipper_id:'s1',sequence:1,
    source:status==='scheduled'?'scenario' as const:'sandbox' as const,accepted_at:session.snapshot.at,
    scheduled_at:new Date(start+(status==='scheduled'?60000:0)).toISOString(),ends_at:new Date(start+300000).toISOString(),
    status,applied_at:status==='scheduled'?null:session.snapshot.at,expired_at:status==='expired'?session.snapshot.at:null}
  session.shipper_events=[event]
  session.snapshot.shippers=[{shipper_id:'s1',capacity_parcels:10,current_load_parcels:0,state:status==='active'?'SHIPPER_UNAVAILABLE':'IDLE',current_location:'depot',last_road_node_id:1,active_trip:null,position:{basis:'road_node',coordinates:[0,0]}}]
  if(status==='active')session.shipper_overlay={revision:1,shippers:[{shipper_id:'s1',phase:'stopped',event_ids:[event.event_id],ends_at:event.ends_at}],policy:'unit-fixture'}
  return {session,event}
}

export function taskEventResponse(status: 'applied' | 'scheduled' = 'applied'): TaskEventResponse {
  const session = liveSession(1, 0)
  const release = start + (status === 'scheduled' ? 300_000 : 0)
  const event: TaskEvent = { event_id: 'event-1', type: 'NEW_TASK', sequence: 1, source: status === 'scheduled' ? 'scenario' : 'sandbox',
    task_id: 'live_task_0001', shop_id: 'shop_01', quantity: 2, accepted_at: session.snapshot.at,
    scheduled_at: new Date(release).toISOString(), ready_time: new Date(release).toISOString(), deadline: new Date(release + 1800_000).toISOString(),
    status, applied_at: status === 'applied' ? session.snapshot.at : null }
  session.event_schedule = [event]
  if (status === 'applied') {
    session.snapshot.tasks = [{ task_id: event.task_id, shop_id: event.shop_id, quantity_parcels: event.quantity, release_time: event.scheduled_at,
      ready_time: event.ready_time, deadline: event.deadline, status: 'PENDING', assigned_trip: null, pickup_completed: false, pickup_completed_at: null,
      depot_unloaded: false, depot_unloaded_at: null }]
    session.snapshot.metrics = { ...session.snapshot.metrics, released_tasks: 1, unpicked_released_tasks: 1 }
  }
  return { session, event }
}

export function roadEventResponse(type:'ROAD_BLOCK'|'TRAFFIC_CONGESTION'='ROAD_BLOCK',status:'active'|'scheduled'|'expired'='active'): RoadEventResponse {
  const session=liveSession(1,0)
  const event={event_id:'road-1',type,edge_id:'10:20:0',sequence:1,source:status==='scheduled'?'scenario' as const:'sandbox' as const,
    multiplier:type==='ROAD_BLOCK'?1:3,accepted_at:session.snapshot.at,scheduled_at:session.snapshot.at,ends_at:new Date(start+300000).toISOString(),
    status,applied_at:status==='scheduled'?null:session.snapshot.at,expired_at:status==='expired'?session.snapshot.at:null}
  session.road_events=[event]
  if(status==='active')session.road_overlay={revision:1,edges:[{edge_id:event.edge_id,blocked:type==='ROAD_BLOCK',multiplier:event.multiplier}],policy:'unit-fixture'}
  return {session,event}
}
