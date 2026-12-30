// Turns issues and pull requests, as `gh ... --json` prints them, into one
// flat item shape. Pure functions: nothing here talks to GitHub or Notion.

const AREAS = new Set(['backend', 'frontend', 'geometry', 'tests', 'ci', 'docs'])
const SIZES = new Set(['s', 'm'])
const NOT_DONE_REASONS = new Set(['NOT_PLANNED', 'DUPLICATE'])

// The first match wins: an issue that needs a decision is often blocked too.
const STATUS_BY_LABEL = [
  ['needs-human', 'Needs decision'],
  ['blocked', 'Blocked'],
  ['ready', 'Ready'],
]

/** The text under a `## Heading` of the task template, or ''. */
export function section(body, heading) {
  const lines = (body ?? '').split(/\r?\n/)
  const start = lines.findIndex((line) => line.trim() === `## ${heading}`)
  if (start === -1) return ''
  const rest = lines.slice(start + 1)
  const end = rest.findIndex((line) => line.startsWith('## '))
  return (end === -1 ? rest : rest.slice(0, end)).join('\n').trim()
}

const labelNames = ({ labels }) => labels.map(({ name }) => name)

function issueStatus(issue) {
  if (issue.state === 'CLOSED') {
    return NOT_DONE_REASONS.has(issue.stateReason) ? 'Closed' : 'Done'
  }
  const names = labelNames(issue)
  return STATUS_BY_LABEL.find(([label]) => names.includes(label))?.[1] ?? 'Open'
}

function prStatus({ state, isDraft }) {
  if (state === 'MERGED') return 'Merged'
  if (state === 'CLOSED') return 'Closed'
  return isDraft ? 'Draft' : 'In review'
}

function commonFields(source) {
  const names = labelNames(source)
  return {
    number: source.number,
    title: source.title,
    area: names.filter((name) => AREAS.has(name)),
    size: names.find((name) => SIZES.has(name)) ?? null,
    opened: source.createdAt,
    finished: source.closedAt || null,
    link: source.url,
  }
}

export function issueToItem(issue) {
  const dependsOn = section(issue.body, 'Depends on')
  return {
    ...commonFields(issue),
    type: 'Issue',
    status: issueStatus(issue),
    goal: section(issue.body, 'Goal'),
    dependsOn: /^none\.?$/i.test(dependsOn) ? '' : dependsOn,
    closes: '',
    dependencyBump: false,
  }
}

// A pull request can also close issues in other repos; those aren't ours to show.
function closedIssueNumbers(pr) {
  const issuesUrl = pr.url.replace(/\/pull\/\d+$/, '/issues/')
  return pr.closingIssuesReferences
    .filter(({ url }) => url.startsWith(issuesUrl))
    .map(({ number }) => number)
}

export function prToItem(pr) {
  // Snyk opens its pull requests from the owner's account, so check the title.
  const fromBot = pr.author?.login === 'app/dependabot' || pr.title.startsWith('[Snyk]')
  return {
    ...commonFields(pr),
    type: 'PR',
    status: prStatus(pr),
    goal: '',
    dependsOn: '',
    closes: closedIssueNumbers(pr)
      .map((number) => `#${number}`)
      .join(', '),
    dependencyBump: fromBot,
  }
}

export function toItems(issues, prs) {
  const underReview = new Set(
    prs.filter((pr) => prStatus(pr) === 'In review').flatMap(closedIssueNumbers),
  )
  const issueItems = issues.map((issue) => {
    const item = issueToItem(issue)
    const inReview = issue.state === 'OPEN' && underReview.has(issue.number)
    return inReview ? { ...item, status: 'In review' } : item
  })
  return [...issueItems, ...prs.map(prToItem)]
}
