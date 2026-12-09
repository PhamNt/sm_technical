import type { GeoCollection } from '@/api/client'

type Point = [number,number]
const cross = (a:Point,b:Point,c:Point) => (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
const defaultBounds:[[number,number],[number,number]]=[[-74.011,40.7385],[-73.9754,40.7655]]

// Presentation only. Include every graph vertex and location so unused roads
// remain available for rerouting and no valid simulation geometry is masked.
export function cityArea(graph:GeoCollection,locations:GeoCollection) {
  const points:Point[]=[]
  for(const f of [...graph.features,...locations.features]) {
    const cs=f.geometry.type==='Point'?[f.geometry.coordinates]:f.geometry.type==='LineString'?f.geometry.coordinates:[]
    for(const p of cs as Point[])if(Number.isFinite(p[0])&&Number.isFinite(p[1]))points.push([p[0],p[1]])
  }
  const sorted=[...new Map(points.map(p=>[p.join(','),p])).values()].sort((a,b)=>a[0]-b[0]||a[1]-b[1])
  if(sorted.length<3)return {bounds:defaultBounds,mask:null}
  const half=(items:Point[])=>{
    const h:Point[]=[]
    for(const p of items){while(h.length>=2&&cross(h[h.length-2],h[h.length-1],p)<=0)h.pop();h.push(p)}
    return h.slice(0,-1)
  }
  const hull=[...half(sorted),...half([...sorted].reverse())]
  if(hull.length<3)return {bounds:defaultBounds,mask:null}
  const center:Point=[hull.reduce((s,p)=>s+p[0],0)/hull.length,hull.reduce((s,p)=>s+p[1],0)/hull.length]
  const padded=hull.map(p=>[center[0]+(p[0]-center[0])*1.08,center[1]+(p[1]-center[1])*1.08] as Point)
  const hole=[...padded].reverse();hole.push(hole[0])
  const bounds:[[number,number],[number,number]]=[
    [Math.min(...padded.map(p=>p[0])),Math.min(...padded.map(p=>p[1]))],
    [Math.max(...padded.map(p=>p[0])),Math.max(...padded.map(p=>p[1]))],
  ]
  const mask={type:'Feature' as const,properties:{},geometry:{type:'Polygon' as const,
    coordinates:[[[-180,-85],[180,-85],[180,85],[-180,85],[-180,-85]],hole]}}
  return {bounds,mask}
}
