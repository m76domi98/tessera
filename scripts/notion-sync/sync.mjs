import { changedProperties, toProperties } from './notion.mjs'

function rowsByNumber(rows) {
  const byNumber = new Map()
  for (const row of rows) {
    const number = row.properties.Number?.number
    if (typeof number !== 'number') continue
    if (byNumber.has(number)) throw new Error(`Two Notion rows have number #${number}; delete one`)
    byNumber.set(number, row)
  }
  return byNumber
}

async function syncItem(item, row, notion) {
  if (!row) {
    await notion.createRow(toProperties(item))
    return 'created'
  }
  const changes = changedProperties(item, row.properties)
  if (Object.keys(changes).length === 0) return 'unchanged'
  await notion.updateRow(row.id, changes)
  return 'updated'
}

/** Makes the Notion rows match the items. Never deletes a row. */
export async function sync(items, notion) {
  const existing = rowsByNumber(await notion.listRows())
  const counts = { created: 0, updated: 0, unchanged: 0 }
  const failures = []
  for (const item of items) {
    try {
      counts[await syncItem(item, existing.get(item.number), notion)]++
    } catch (error) {
      // One bad row must not hold up the rest; the caller reports it.
      failures.push(`#${item.number}: ${error.message}`)
    }
  }
  return { ...counts, failures }
}
