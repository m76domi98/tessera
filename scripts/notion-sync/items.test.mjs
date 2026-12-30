import assert from 'node:assert/strict'
import { test } from 'node:test'
import { issueToItem, prToItem, section, toItems } from './items.mjs'

const issue = (over = {}) => ({
  number: 57,
  title: 'Reject bad headers',
  state: 'OPEN',
  stateReason: '',
  labels: [{ name: 'backend' }, { name: 'ready' }, { name: 's' }],
  body: '## Goal\r\nRefuse a bad mesh.\r\n\r\n## Context\nx\n\n## Depends on\n#32\n\n## Size check\ny',
  url: 'https://github.com/o/r/issues/57',
  createdAt: '2026-12-05T05:15:49Z',
  closedAt: null,
  ...over,
})

const pr = (over = {}) => ({
  number: 65,
  title: 'Audit dependencies',
  state: 'OPEN',
  isDraft: false,
  author: { login: 'someone', is_bot: false },
  labels: [],
  url: 'https://github.com/o/r/pull/65',
  createdAt: '2026-12-05T20:00:00Z',
  closedAt: null,
  mergedAt: null,
  closingIssuesReferences: [],
  ...over,
})

const ref = (number, repo = 'o/r') => ({
  number,
  url: `https://github.com/${repo}/issues/${number}`,
})

const labels = (...names) => names.map((name) => ({ name }))

test('reads a section from the task template, with either line ending', () => {
  assert.equal(section(issue().body, 'Goal'), 'Refuse a bad mesh.')
  assert.equal(section(issue().body, 'Depends on'), '#32')
})

test('returns an empty string for a missing section or body', () => {
  assert.equal(section('no headings', 'Goal'), '')
  assert.equal(section(null, 'Goal'), '')
})

test('maps an issue to an item', () => {
  assert.deepEqual(issueToItem(issue()), {
    number: 57,
    title: 'Reject bad headers',
    type: 'Issue',
    status: 'Ready',
    area: ['backend'],
    size: 's',
    goal: 'Refuse a bad mesh.',
    dependsOn: '#32',
    closes: '',
    dependencyBump: false,
    opened: '2026-12-05T05:15:49Z',
    finished: null,
    link: 'https://github.com/o/r/issues/57',
  })
})

test('treats "none" as no dependency', () => {
  assert.equal(issueToItem(issue({ body: '## Depends on\nNone.' })).dependsOn, '')
})

test('picks the issue status from its labels, a decision first', () => {
  const status = (...names) => issueToItem(issue({ labels: labels(...names) })).status
  assert.equal(status('blocked', 'needs-human'), 'Needs decision')
  assert.equal(status('blocked'), 'Blocked')
  assert.equal(status('ready'), 'Ready')
  assert.equal(status('bug'), 'Open')
})

test('a closed issue is Done, or Closed when it was not planned', () => {
  const closed = { state: 'CLOSED', closedAt: '2026-12-06T00:00:00Z' }
  assert.equal(issueToItem(issue({ ...closed, stateReason: 'COMPLETED' })).status, 'Done')
  assert.equal(issueToItem(issue({ ...closed, stateReason: 'NOT_PLANNED' })).status, 'Closed')
  assert.equal(issueToItem(issue({ ...closed, stateReason: 'DUPLICATE' })).status, 'Closed')
})

test('picks the pull request status from its state', () => {
  assert.equal(prToItem(pr()).status, 'In review')
  assert.equal(prToItem(pr({ isDraft: true })).status, 'Draft')
  assert.equal(prToItem(pr({ state: 'MERGED' })).status, 'Merged')
  assert.equal(prToItem(pr({ state: 'CLOSED', isDraft: true })).status, 'Closed')
})

test('flags dependency bumps from bots and from Snyk', () => {
  assert.equal(prToItem(pr()).dependencyBump, false)
  assert.equal(prToItem(pr({ author: { login: 'app/dependabot' } })).dependencyBump, true)
  assert.equal(prToItem(pr({ title: '[Snyk] Security upgrade' })).dependencyBump, true)
})

test('an issue with an open pull request that closes it is In review', () => {
  const closing = pr({ closingIssuesReferences: [ref(57)] })
  const [item, prItem] = toItems([issue()], [closing])
  assert.equal(item.status, 'In review')
  assert.equal(prItem.closes, '#57')
})

test('ignores issues that a pull request closes in another repo', () => {
  const closing = pr({ closingIssuesReferences: [ref(57, 'o/other')] })
  const [item, prItem] = toItems([issue()], [closing])
  assert.equal(item.status, 'Ready')
  assert.equal(prItem.closes, '')
})

test('a merged or draft pull request does not put its issue in review', () => {
  for (const over of [{ state: 'MERGED' }, { isDraft: true }]) {
    const closing = pr({ ...over, closingIssuesReferences: [ref(57)] })
    assert.equal(toItems([issue()], [closing])[0].status, 'Ready')
  }
})
