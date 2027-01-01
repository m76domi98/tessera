import assert from 'node:assert/strict'
import { test } from 'node:test'
import { changedProperties, createNotion, toProperties } from './notion.mjs'

const item = {
  number: 57,
  title: 'Reject bad headers',
  type: 'Issue',
  status: 'Ready',
  area: ['tests', 'backend'],
  size: 's',
  goal: 'Refuse a bad mesh.',
  dependsOn: '',
  closes: '',
  dependencyBump: false,
  opened: '2026-12-05T05:15:49Z',
  finished: null,
  link: 'https://github.com/o/r/issues/57',
}

// The same values in the shape Notion returns them.
const stored = () => ({
  Title: { title: [{ plain_text: 'Reject ' }, { plain_text: 'bad headers' }] },
  Number: { number: 57 },
  Type: { select: { name: 'Issue' } },
  Status: { status: { name: 'Ready' } },
  Area: { multi_select: [{ name: 'backend' }, { name: 'tests' }] },
  Size: { select: { name: 's' } },
  Goal: { rich_text: [{ plain_text: 'Refuse a bad mesh.' }] },
  'Depends on': { rich_text: [] },
  Closes: { rich_text: [] },
  'Dependency bump': { checkbox: false },
  Opened: { date: { start: '2026-12-05T05:15:00.000+00:00' } },
  Finished: { date: null },
  Link: { url: 'https://github.com/o/r/issues/57' },
  Focus: { select: { name: 'Now' } },
  Notes: { rich_text: [{ plain_text: 'mine' }] },
})

const reply = (status, body = {}, headers = {}) =>
  new Response(JSON.stringify(body), { status, headers })

function fakeFetch(...replies) {
  const calls = []
  const fetch = async (url, init) => {
    calls.push({ url, method: init.method, body: JSON.parse(init.body), headers: init.headers })
    return replies.shift()
  }
  return { fetch, calls }
}

const client = (fetch, sleep = async () => {}) =>
  createNotion({ token: 'test-token', dataSourceId: 'ds', fetch, sleep })

test('never writes the columns edited by hand', () => {
  const names = Object.keys(toProperties(item))
  for (const name of ['Phase', 'Focus', 'Notes']) assert.ok(!names.includes(name))
})

test('an unchanged row needs no update', () => {
  assert.deepEqual(changedProperties(item, stored()), {})
})

test('sends only the properties that changed', () => {
  const next = { ...item, status: 'Done', finished: '2026-12-31T10:00:00Z', size: null }
  assert.deepEqual(changedProperties(next, stored()), {
    Status: { status: { name: 'Done' } },
    Finished: { date: { start: '2026-12-31T10:00:00Z' } },
    Size: { select: null },
  })
})

test('cuts long text to what Notion accepts, and then sees no change', () => {
  const long = { ...item, goal: 'x'.repeat(5000) }
  const content = toProperties(long).Goal.rich_text[0].text.content
  assert.equal(content.length, 2000)
  const saved = { ...stored(), Goal: { rich_text: [{ plain_text: content }] } }
  assert.deepEqual(changedProperties(long, saved), {})
})

test('does not cut an emoji in half', () => {
  const goal = `${'x'.repeat(1999)}\u{1F9CA}`
  assert.equal(toProperties({ ...item, goal }).Goal.rich_text[0].text.content, 'x'.repeat(1999))
})

test('lists every page of rows', async () => {
  const { fetch, calls } = fakeFetch(
    reply(200, { results: [{ id: 'a' }], has_more: true, next_cursor: 'c1' }),
    reply(200, { results: [{ id: 'b' }], has_more: false, next_cursor: null }),
  )
  const rows = await client(fetch).listRows()
  assert.deepEqual(rows, [{ id: 'a' }, { id: 'b' }])
  assert.equal(calls[0].url, 'https://api.notion.com/v1/data_sources/ds/query')
  assert.equal(calls[1].body.start_cursor, 'c1')
  assert.equal(calls[0].headers.Authorization, 'Bearer test-token')
})

test('creates and updates rows', async () => {
  const { fetch, calls } = fakeFetch(reply(200), reply(200))
  const notion = client(fetch)
  await notion.createRow({ a: 1 })
  await notion.updateRow('page', { b: 2 })
  assert.deepEqual(calls[0].body.parent, { type: 'data_source_id', data_source_id: 'ds' })
  assert.equal(calls[1].method, 'PATCH')
  assert.equal(calls[1].url, 'https://api.notion.com/v1/pages/page')
})

test('waits as long as Notion asks when rate limited', async () => {
  const { fetch } = fakeFetch(reply(429, {}, { 'retry-after': '3' }), reply(200))
  const waits = []
  await client(fetch, async (ms) => waits.push(ms)).updateRow('page', {})
  assert.ok(waits.includes(3000))
})

test('gives up after repeated rate limits', async () => {
  const { fetch } = fakeFetch(...Array.from({ length: 10 }, () => reply(429)))
  await assert.rejects(client(fetch).updateRow('page', {}), /429/)
})

test('an error names the status and code, not the response message', async () => {
  const { fetch } = fakeFetch(reply(400, { code: 'validation_error', message: 'private text' }))
  await assert.rejects(client(fetch).updateRow('page', {}), (error) => {
    assert.match(error.message, /400 validation_error/)
    assert.doesNotMatch(error.message, /private text/)
    return true
  })
})
