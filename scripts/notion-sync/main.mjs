// Copies this repo's issues and pull requests into a Notion database.
// Needs the gh CLI signed in, plus NOTION_TOKEN and NOTION_DATA_SOURCE_ID.
// Usage: node scripts/notion-sync/main.mjs
import { execFileSync } from 'node:child_process'
import { toItems } from './items.mjs'
import { createNotion } from './notion.mjs'
import { sync } from './sync.mjs'

const LIST_LIMIT = 1000
const MAX_OUTPUT_BYTES = 64 * 1024 * 1024
const SHARED_FIELDS = 'number,title,state,labels,url,createdAt,closedAt'

function requiredEnv(name) {
  const value = process.env[name]
  if (!value) throw new Error(`Set ${name}`)
  return value
}

function list(kind, fields) {
  const args = [kind, 'list', '--state', 'all', '--limit', String(LIST_LIMIT)]
  const output = execFileSync('gh', [...args, '--json', `${SHARED_FIELDS},${fields}`], {
    encoding: 'utf8',
    maxBuffer: MAX_OUTPUT_BYTES,
  })
  const found = JSON.parse(output)
  if (found.length === LIST_LIMIT)
    throw new Error(`More than ${LIST_LIMIT} ${kind}s: raise LIST_LIMIT`)
  return found
}

try {
  const notion = createNotion({
    token: requiredEnv('NOTION_TOKEN'),
    dataSourceId: requiredEnv('NOTION_DATA_SOURCE_ID'),
  })
  const issues = list('issue', 'stateReason,body')
  const prs = list('pr', 'isDraft,author,closingIssuesReferences')
  const { created, updated, unchanged, failures } = await sync(toItems(issues, prs), notion)
  console.log(`${created} created, ${updated} updated, ${unchanged} unchanged`)
  if (failures.length > 0) throw new Error(`Failed rows:\n${failures.join('\n')}`)
} catch (error) {
  console.error(error.message)
  process.exitCode = 1
}
