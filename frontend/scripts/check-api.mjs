import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
const root = resolve('..')
const python = resolve(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python')
const actual = JSON.parse(execFileSync(python, ['-B', '-c', 'import json; from backend.app.main import app; print(json.dumps(app.openapi()))'], { cwd: root, encoding: 'utf8' }))
const expected = JSON.parse(readFileSync('openapi.json', 'utf8'))
const canonical = value => Array.isArray(value) ? value.map(canonical) : value && typeof value === 'object' ? Object.fromEntries(Object.keys(value).sort().map(k => [k, canonical(value[k])])) : value
if (JSON.stringify(canonical(actual)) !== JSON.stringify(canonical(expected))) throw new Error('Backend OpenAPI changed. Export schema and run npm run generate:api.')
console.log('Checked-in OpenAPI matches the backend.')
