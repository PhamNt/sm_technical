import type { GeoCollection } from '@/api/client'
import type { LiveSession } from '@/api/sandbox'

export type Point = [number, number]
export type RoadLine = { points:Point[]; cumulative:number[]; length:number }
type Segment = { start:number; end:number; edge:string; from:number; to:number }
type Ship = LiveSession['snapshot']['shippers'][number]
export type MotionTrack = { segments:Segment[]; origin:Point; target:Point }
const close = (a:Point,b:Point) => Math.abs(a[0]-b[0])+Math.abs(a[1]-b[1])<0.000002
export const reducedMotion = () => window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false

export function roadIndex(graph:GeoCollection):Map<string,RoadLine> {
  const roads=new Map<string,RoadLine>()
  for(const feature of graph.features) {
    if(feature.geometry.type!=='LineString')continue
    const points=feature.geometry.coordinates as Point[], cumulative=[0]
    for(let i=1;i<points.length;i++) {
      const [a,b]=[points[i-1],points[i]], lat=(a[1]+b[1])*Math.PI/360
      cumulative.push(cumulative[i-1]+Math.hypot((b[0]-a[0])*Math.cos(lat),b[1]-a[1]))
    }
    roads.set(feature.id,{points,cumulative,length:cumulative.at(-1)??0})
  }
  return roads
}

export function onRoad(line:RoadLine,fraction:number):Point {
  const distance=Math.max(0,Math.min(1,fraction))*line.length
  for(let i=1;i<line.points.length;i++)if(line.cumulative[i]>=distance) {
    const part=(distance-line.cumulative[i-1])/(line.cumulative[i]-line.cumulative[i-1]||1)
    return [line.points[i-1][0]+part*(line.points[i][0]-line.points[i-1][0]),line.points[i-1][1]+part*(line.points[i][1]-line.points[i-1][1])]
  }
  return line.points.at(-1)??[0,0]
}

// Reconstruct only acknowledged traversals, never a forecast route. Geometry
// fractions are visual interpolation between verified samples, not GPS/speed truth.
export function motionTrack(before:Ship,after:Ship,old:LiveSession,next:LiveSession,roads:Map<string,RoadLine>):MotionTrack|null {
  const start=old.snapshot.elapsed_simulation_seconds,end=next.snapshot.elapsed_simulation_seconds
  const origin=before.position.coordinates as Point,target=after.position.coordinates as Point
  const events=next.events.filter(e=>e.shipper_id===after.shipper_id&&Number(e.elapsed_seconds)>start&&Number(e.elapsed_seconds)<=end)
  const segments:Segment[]=[]
  let cursor=start,point=origin
  for(const event of events.filter(e=>e.event==='EDGE_ARRIVED')) {
    const edge=Array.isArray(event.edge)?event.edge.join(':'):''
    const line=roads.get(edge),arrival=Number(event.elapsed_seconds),entered=arrival-Number(event.actual_travel_seconds)
    if(!line||!Number.isFinite(entered)||arrival<=cursor||entered>arrival)return null
    const from=entered<start?before.position.edge_id===edge?Number(before.position.fraction):NaN:0
    if(!Number.isFinite(from)||!close(point,onRoad(line,from))||entered>cursor+0.00001&&from!==0)return null
    segments.push({start:Math.max(cursor,entered),end:arrival,edge,from,to:1})
    cursor=arrival;point=onRoad(line,1)
  }
  if(after.position.edge_id) {
    const edge=after.position.edge_id,line=roads.get(edge),to=Number(after.position.fraction)
    if(!line||!Number.isFinite(to))return null
    const same=segments.length===0&&before.position.edge_id===edge
    const from=same?Number(before.position.fraction):0
    // Departure/recovery timestamps account for service/outage gaps at nodes.
    const entries=events.filter(e=>['SHIPPER_DEPARTED','SHIPPER_RECOVERED','ROAD_RESUMED'].includes(String(e.event)))
      .map(e=>Number(e.elapsed_seconds)).filter(t=>t>=cursor)
    const entered=same?start:Math.max(cursor,...entries)
    if(to<from||!close(point,onRoad(line,from))||!close(target,onRoad(line,to)))return null
    if(entered<end)segments.push({start:entered,end,edge,from,to})
    point=onRoad(line,to)
  }
  if(!close(point,target))return null // Missing/truncated log: synchronize, do not invent a route.
  return {segments,origin,target}
}

export function trackPoint(track:MotionTrack,seconds:number,roads:Map<string,RoadLine>):Point {
  let point=track.origin
  for(const segment of track.segments) {
    if(seconds<segment.start)return point // Real service/wait/outage gap.
    const line=roads.get(segment.edge)!
    if(seconds<=segment.end) return onRoad(line,segment.from+(segment.to-segment.from)*(seconds-segment.start)/(segment.end-segment.start))
    point=onRoad(line,segment.to)
  }
  return point
}
