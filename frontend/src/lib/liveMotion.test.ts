import { expect, it } from 'vitest'
import type { GeoCollection } from '@/api/client'
import { liveSession } from '@/test/live'
import { motionTrack, onRoad, roadIndex, trackPoint } from './liveMotion'

const graph:GeoCollection={type:'FeatureCollection',features:[
  {type:'Feature',id:'1:2:0',geometry:{type:'LineString',coordinates:[[0,0],[1,0],[1,1]]},properties:{}},
  {type:'Feature',id:'2:3:0',geometry:{type:'LineString',coordinates:[[1,1],[2,1]]},properties:{}},
  {type:'Feature',id:'2:4:0',geometry:{type:'LineString',coordinates:[[1,1],[1,2]]},properties:{}},
]}
const roads=roadIndex(graph)
const ship=(edge:string|null,fraction=0)=>({shipper_id:'s1',capacity_parcels:10,current_load_parcels:2,state:'TRAVELLING',current_location:null,last_road_node_id:1,active_trip:'t1',
  position:{basis:'road_node' as const,coordinates:edge?onRoad(roads.get(edge)!,fraction):[1,1] as [number,number],edge_id:edge,fraction}})

it('follows bends in actual geometry rather than cutting across the block',()=>{
  const track=motionTrack(ship('1:2:0'),ship('1:2:0',1),liveSession(0,0),liveSession(1,10),roads)!
  expect(trackPoint(track,2.5,roads)[1]).toBe(0)
  expect(trackPoint(track,7.5,roads)[0]).toBe(1)
  expect(trackPoint(track,100,roads)).toEqual([1,1]) // Never extrapolate past the acknowledgement.
})

it('uses logged edge arrivals for a directed node crossing, independent of forecast routes',()=>{
  const next=liveSession(1,15)
  next.events=[{event:'EDGE_ARRIVED',shipper_id:'s1',edge:[1,2,0],elapsed_seconds:10,actual_travel_seconds:10}]
  next.routes={type:'FeatureCollection',features:[]} // Forecast route is deliberately unavailable.
  const track=motionTrack(ship('1:2:0'),ship('2:3:0',0.5),liveSession(0,0),next,roads)!
  expect(trackPoint(track,10,roads)).toEqual([1,1])
  expect(trackPoint(track,12.5,roads)).toEqual([1.25,1])
})

it('holds at the safe node after breakdown and never invents later movement',()=>{
  const next=liveSession(1,30)
  next.events=[{event:'EDGE_ARRIVED',shipper_id:'s1',edge:[1,2,0],elapsed_seconds:10,actual_travel_seconds:10},
    {event:'SHIPPER_STOPPED',shipper_id:'s1',elapsed_seconds:10}]
  const track=motionTrack(ship('1:2:0'),ship(null),liveSession(0,0),next,roads)!
  expect(trackPoint(track,15,roads)).toEqual([1,1])
  expect(trackPoint(track,29,roads)).toEqual([1,1])
})

it('respects a recorded recovery gap and the actual rerouted edge',()=>{
  const next=liveSession(1,30)
  next.events=[{event:'SHIPPER_RECOVERED',shipper_id:'s1',elapsed_seconds:25},
    {event:'ROAD_REROUTED',shipper_id:'s1',elapsed_seconds:25,edge_ids:['2:4:0']}]
  const track=motionTrack(ship(null),ship('2:4:0',0.5),liveSession(0,20),next,roads)!
  expect(trackPoint(track,24,roads)).toEqual([1,1])
  expect(trackPoint(track,27.5,roads)).toEqual([1,1.25])
})

it('refuses to interpolate across missing, disconnected or truncated evidence',()=>{
  expect(motionTrack(ship('1:2:0'),ship('2:3:0',0.5),liveSession(0,0),liveSession(1,15),roads)).toBeNull()
  const next=liveSession(1,15)
  next.events=[{event:'EDGE_ARRIVED',shipper_id:'s1',edge:[9,2,0],elapsed_seconds:10,actual_travel_seconds:10}]
  expect(motionTrack(ship('1:2:0'),ship('2:3:0',0.5),liveSession(0,0),next,roads)).toBeNull()
})

it('keeps stationary vehicles still and supports partial traffic-congested traversals',()=>{
  const stationary=motionTrack(ship(null),ship(null),liveSession(0,0),liveSession(1,5),roads)!
  expect(trackPoint(stationary,2,roads)).toEqual([1,1])
  const partial=motionTrack(ship('1:2:0',0.2),ship('1:2:0',0.3),liveSession(0,20),liveSession(1,25),roads)!
  expect(trackPoint(partial,22.5,roads)).toEqual(onRoad(roads.get('1:2:0')!,0.25))
})
