import assert from 'node:assert/strict'
import { test } from 'node:test'
import { toProperties } from './notion.mjs'
import { sync } from './sync.mjs'

const row = (id, number, title) => ({
  id,
  properties: { Number: { number }, Title: { title: [{ plain_text: title }] } },
})

function fakeNotion(rows) {
  const created = []
  const updated = []
  return {
    created,
    updated,
    listRows: async () => rows,
    createRow: async (properties) => created.push(properties),
    updateRow: async (id, properties) => updated.push({ id, properties }),
  }
}

const item = (number, title) => ({
  number,
  title,
  area: [],
  goal: '',
  dependsOn: '',
  closes: '',
  dependencyBump: false,
  link: 'https://github.com/o/r/issues/1',
})

test('creates missing rows and updates rows by number', async () => {
  const notion = fakeNotion([row('p1', 1, 'Old title')])
  const counts = await sync([item(1, 'New title'), item(2, 'Second')], notion)
  assert.deepEqual(counts, { created: 1, updated: 1, unchanged: 0, failures: [] })
  assert.equal(notion.updated[0].id, 'p1')
  assert.equal(notion.updated[0].properties.Title.title[0].text.content, 'New title')
  assert.equal(notion.created[0].Number.number, 2)
})

test('a second run changes nothing', async () => {
  const saved = {
    ...toProperties(item(1, 'Same')),
    Title: { title: [{ plain_text: 'Same' }] },
  }
  const notion = fakeNotion([{ id: 'p1', properties: saved }])
  assert.deepEqual(await sync([item(1, 'Same')], notion), {
    created: 0,
    updated: 0,
    unchanged: 1,
    failures: [],
  })
})

test('leaves rows without a matching number alone', async () => {
  const notion = fakeNotion([row('mine', null, 'My own row')])
  await sync([], notion)
  assert.deepEqual([notion.created, notion.updated], [[], []])
})

test('reports a row that fails and carries on with the rest', async () => {
  const notion = fakeNotion([])
  const createRow = async (properties) => {
    if (properties.Number.number === 1) throw new Error('rejected')
    return notion.createRow(properties)
  }
  const result = await sync([item(1, 'Bad'), item(2, 'Good')], { ...notion, createRow })
  assert.deepEqual(result, { created: 1, updated: 0, unchanged: 0, failures: ['#1: rejected'] })
})

test('stops when two rows share a number instead of picking one', async () => {
  const notion = fakeNotion([row('a', 1, 'x'), row('b', 1, 'x')])
  await assert.rejects(sync([item(1, 'x')], notion), /#1/)
  assert.deepEqual(notion.updated, [])
})
