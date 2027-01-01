# Notion sync

Copies this repo's issues and pull requests into a Notion database. It runs from
`.github/workflows/notion-sync.yml` when an issue or pull request changes, once a day, and by hand
from the Actions tab. It only goes one way: nothing in Notion changes GitHub.

Rows are matched by `Number` and never deleted. The sync overwrites every column except `Phase`,
`Focus` and `Notes`, which are edited by hand.

## Status

| GitHub | Notion |
|---|---|
| Open issue labelled `needs-human`, `blocked` or `ready` | Needs decision, Blocked, Ready (first match wins) |
| Open issue with none of those labels | Open |
| Open issue with an open, non-draft pull request that closes it | In review |
| Closed issue | Done, or Closed if it wasn't planned or is a duplicate |
| Pull request | Draft, In review, Merged or Closed |

## Setup

1. In Notion's [developer portal](https://app.notion.com/developers/connections), create a
   connection with an API token that can read, insert and update content.
2. Give the connection access to the page that holds the database, and to nothing else.
3. Save the token and the database's data source ID in the repo:

   ```sh
   gh secret set NOTION_TOKEN
   gh variable set NOTION_DATA_SOURCE_ID --body <data source id>
   ```

Don't run `main.mjs` by hand while the Action is running: both could create the same row.

The job is skipped until `NOTION_DATA_SOURCE_ID` is set. `toProperties` in `notion.mjs` lists the
columns the database needs.

Test with `pnpm test:scripts`.
