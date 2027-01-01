// The Notion side: how an item maps to columns, and a small API client.

const API_URL = 'https://api.notion.com/v1'
// Newer versions return only the title from a query unless told otherwise.
const API_VERSION = '2026-03-11'
const MAX_TEXT_LENGTH = 2000
const PAGE_SIZE = 100
const MAX_ATTEMPTS = 5
const DEFAULT_RETRY_SECONDS = 5
// Notion allows about 3 requests a second.
const REQUEST_GAP_MS = 350
const REQUEST_TIMEOUT_MS = 30_000
const RETRY_STATUSES = new Set([429, 529])

const text = (value) => {
  // Cutting can leave half an emoji at the end; drop it.
  const content = value.slice(0, MAX_TEXT_LENGTH).replace(/[\uD800-\uDBFF]$/, '')
  return content ? [{ text: { content } }] : []
}
const option = (name) => (name ? { name } : null)
const date = (start) => (start ? { start } : null)

/** The synced columns. Phase, Focus and Notes are edited by hand: keep them out. */
export function toProperties(item) {
  return {
    Title: { title: text(item.title) },
    Number: { number: item.number },
    Type: { select: option(item.type) },
    Status: { status: option(item.status) },
    Area: { multi_select: item.area.map(option) },
    Size: { select: option(item.size) },
    Goal: { rich_text: text(item.goal) },
    'Depends on': { rich_text: text(item.dependsOn) },
    Closes: { rich_text: text(item.closes) },
    'Dependency bump': { checkbox: item.dependencyBump },
    Opened: { date: date(item.opened) },
    Finished: { date: date(item.finished) },
    Link: { url: item.link },
  }
}

const plainText = (parts) => parts.map((part) => part.plain_text ?? part.text.content).join('')
const optionName = (value) => value?.name ?? null
// Notion drops the seconds and writes the offset differently.
const minute = (value) => (value ? Math.floor(Date.parse(value.start) / 60_000) : null)

// One comparable value per column type, for both what we send and what Notion returns.
const COMPARABLE = {
  title: plainText,
  rich_text: plainText,
  select: optionName,
  status: optionName,
  multi_select: (values) => values.map(optionName).sort().join(),
  date: minute,
  number: (value) => value,
  checkbox: (value) => value,
  url: (value) => value,
}

function isSame(wanted, saved) {
  const [type] = Object.keys(wanted)
  if (saved?.[type] === undefined) return false
  return COMPARABLE[type](wanted[type]) === COMPARABLE[type](saved[type])
}

export function changedProperties(item, saved) {
  return Object.fromEntries(
    Object.entries(toProperties(item)).filter(([name, value]) => !isSame(value, saved[name])),
  )
}

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

export function createNotion({ token, dataSourceId, fetch = globalThis.fetch, sleep = wait }) {
  async function request(method, path, body) {
    for (let attempt = 1; ; attempt++) {
      await sleep(REQUEST_GAP_MS)
      const response = await fetch(`${API_URL}${path}`, {
        method,
        headers: {
          Authorization: `Bearer ${token}`,
          'Notion-Version': API_VERSION,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
      })
      if (response.ok) return response.json()
      if (RETRY_STATUSES.has(response.status) && attempt < MAX_ATTEMPTS) {
        const seconds = Number(response.headers.get('retry-after')) || DEFAULT_RETRY_SECONDS
        await sleep(seconds * 1000)
        continue
      }
      // Only the code: the message can quote page content, and CI logs are public.
      const { code = 'unknown_error' } = await response.json().catch(() => ({}))
      throw new Error(`Notion ${method} failed: ${response.status} ${code}`)
    }
  }

  async function listRows() {
    const rows = []
    let cursor
    do {
      const page = await request('POST', `/data_sources/${dataSourceId}/query`, {
        page_size: PAGE_SIZE,
        ...(cursor && { start_cursor: cursor }),
      })
      if (page.request_status?.type === 'incomplete') {
        throw new Error('Notion returned an incomplete list of rows')
      }
      rows.push(...page.results)
      cursor = page.has_more ? page.next_cursor : undefined
    } while (cursor)
    return rows
  }

  return {
    listRows,
    createRow: (properties) =>
      request('POST', '/pages', {
        parent: { type: 'data_source_id', data_source_id: dataSourceId },
        properties,
      }),
    updateRow: (id, properties) => request('PATCH', `/pages/${id}`, { properties }),
  }
}
