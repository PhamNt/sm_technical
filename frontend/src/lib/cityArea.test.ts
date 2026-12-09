import { expect, it } from 'vitest'
import type { GeoCollection } from '@/api/client'
import { cityArea } from './cityArea'

const graph:GeoCollection={type:'FeatureCollection',features:[
  {type:'Feature',id:'1:2:0',properties:{},geometry:{type:'LineString',coordinates:[[0,0],[2,0],[2,2],[0,2]]}},
]}
const shops:GeoCollection={type:'FeatureCollection',features:[
  {type:'Feature',id:'shop-outside-roads',properties:{},geometry:{type:'Point',coordinates:[3,1]}},
]}
function inside(point:number[],ring:number[][]) {
  let result=false
  for(let i=0,j=ring.length-1;i<ring.length;j=i++){
    const [a,b]=[ring[i],ring[j]]
    if((a[1]>point[1])!==(b[1]>point[1])&&point[0]<(b[0]-a[0])*(point[1]-a[1])/(b[1]-a[1])+a[0])result=!result
  }
  return result
}

it('keeps all road vertices and shops inside the clear area without editing graph data',()=>{
  const before=JSON.stringify([graph,shops]),area=cityArea(graph,shops)
  const hole=area.mask!.geometry.coordinates[1]
  for(const p of [[0,0],[2,0],[2,2],[0,2],[3,1]])expect(inside(p,hole)).toBe(true)
  expect(inside([4,4],hole)).toBe(false)
  expect(hole[0]).toEqual(hole.at(-1))
  expect(area.bounds[1][0]).toBeGreaterThan(3)
  expect(JSON.stringify([graph,shops])).toBe(before)
})

it('does not mask incomplete or collinear geometry',()=>{
  const empty:GeoCollection={type:'FeatureCollection',features:[]}
  expect(cityArea(empty,empty).mask).toBeNull()
  const line:GeoCollection={type:'FeatureCollection',features:[{type:'Feature',id:'line',properties:{},geometry:{type:'LineString',coordinates:[[0,0],[1,1],[2,2]]}}]}
  expect(cityArea(line,empty).mask).toBeNull()
})
