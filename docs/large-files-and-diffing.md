# Large File Storage & Diffing — Design Notes

Status: **not implemented**. This is the plan for two related gaps in the current system:
1. Large STL files break the GitHub mirror silently.
2. Geometry diffing (`/diff`) is a 501 stub.

Written for whoever picks these up next.

---

## 1. Large file storage

### Current state
- Uploads are accepted up to 500MB (`multer`, `packages/backend/src/features/commits/commits.routes.ts`), with a limit of 10 uploads per minute per user.
- Cleaned STL bytes are written to a **Docker volume** (`packages/backend/src/shared/storage.ts`), keyed by `<project_id>/<mesh_id>.stl`. Ids must be canonical UUIDs, and files are write-once.
- Postgres never stores geometry — the `meshes` table is `(id, file_size, vertex_count, face_count, created_at)`. Storage backend can change without touching the schema.
- If a project is linked to GitHub, each commit is also mirrored to that repo through the after-commit hook (`commit-events.ts`), via `octokit.git.createBlob()` — the raw bytes, base64-encoded, committed directly into the repo's git history.

### The actual problem
`createBlob()` has no size guard. GitHub's Git Data API blob limit is ~100MB. The mirror runs as an after-commit listener, after the response has been sent, and the event bus only logs listener failures:

```ts
.catch((err: unknown) => log('[commit-events] listener failed', err))
```

A large mesh commits fine into Tessera's own storage, then fails to mirror to GitHub — **silently**, logged server-side only. The user gets no signal their GitHub copy is out of sync.

### Target design

**Storage backend**: replace the Docker volume with S3-compatible object storage.
- Add an S3 implementation of the existing `MeshStorage` interface (`store`, `read`, `remove`). The commits service already depends on the interface, not on the volume.
- `store(projectId, meshId, data)` → `s3.putObject({ Bucket, Key: '<project_id>/<mesh_id>.stl', Body })`
- `read(projectId, meshId)` → stream from S3, or better: issue a pre-signed URL and let the client fetch directly, bypassing the Node process for large transfers.
- No schema change — `mesh_id` is already the pointer; it just resolves to an S3 key instead of a volume path.
- Multer should move off `memoryStorage()` (full 500MB buffered in RAM per upload, flagged with a `NOTE:` comment in `commits.routes.ts`) once uploads route to S3 — stream-to-S3 instead of buffer-then-forward. Check project ownership before accepting the upload body.

**GitHub mirror**: stop pretending every commit can go to GitHub.
- Check size before calling `createBlob()`. Under the cap (leave headroom, e.g. 90MB): mirror as today.
- Over the cap: **skip and surface it**. The mirror runs after the response is sent, so record the outcome on the commit (e.g. a `github_sync` column: `synced`, `skipped_too_large`, `failed`) and show it in the history view instead of only logging it.
- If full-history-on-GitHub for large meshes actually becomes a requirement: implement real Git LFS — commit a pointer file (`oid` + `size`) via the same Git Data API calls, upload the real bytes to the repo's LFS storage via the LFS batch API. Don't build this speculatively; only do it if a real use case needs meshes >100MB to have GitHub history, not just a Tessera copy.

**Delta storage** (from the PRD, "planned," not started): storing a full STL per commit is wasteful once diffing exists — a commit that only moves a few vertices doesn't need a full duplicate copy. This depends on §2 being built first (you need vertex-level diffs before you can store just the delta). Not worth designing further until diff is real and its output shape is known.

---

## 2. Diffing

### Current state
`POST /diff` in `packages/geometry/src/main.py` and `GET /api/diff` in `packages/backend/src/features/diff/diff.routes.ts` both return 501. Nothing calls them.

### Decision (January 1, 2027)
The diff uses **MeshGit** (Denning & Pellacini, [*MeshGit: Diffing and Merging Meshes for Polygonal Modeling*](https://gfx.cse.taylor.edu/projects/meshgit/meshgit-s13.pdf), SIGGRAPH 2013), followed by a **cleanup pass** of our own. This replaces the December 30 choice of a plain surface-distance diff for v0.1.

- **Why MeshGit:** it matches elements between the two versions, so it can say a region moved instead of calling it deleted and re-added. Merge needs the same matching.
- **Why the cleanup pass:** MeshGit compares connectivity as well as shape. STL exporters often split the same flat face into different triangles, and MeshGit reports that as a change. The paper names remeshed models as a case where its output is less informative (section 4.3).

### Pipeline

1. **Load and weld.** STL stores no shared vertices, so merge identical ones on load. Without this there is no adjacency to compare.
2. **Match identical triangles.** Same three corners within the tolerance, in the same winding order. These start out matched, so the search spends its time on the region that changed.
3. **MeshGit matching** on the rest (below).
4. **Cleanup pass** on the faces MeshGit reports as changed (below).
5. **Output:** triangles to draw, the matching, and summary numbers.

### MeshGit matching

A diff is the partial matching between the vertices and faces of the two meshes that minimises the **mesh edit distance**, a sum of three costs:

- **Unmatched:** 1 for every unmatched vertex or face, in either mesh.
- **Geometric:** for each matched pair, `d / (d + 1) + (1 - n · n')`, where `d` is the distance between the two elements and `n`, `n'` are their normals. Lengths are first scaled so the average edge across both meshes is 1.
- **Adjacency:** for neighbouring elements whose matches aren't neighbours (or that aren't matched), plus a smaller cost when matched neighbours end up a different distance apart. Both are divided by the number of neighbours, so high-valence vertices don't dominate.

The exact minimum is intractable, so the paper approximates it:

1. **Initialise:** match each element to its nearest neighbour if the geometric distance is under 0.1.
2. **Greedy step:** repeatedly make the single change (add or remove a match) that lowers the cost most, until no change helps. Candidates are the 10 nearest neighbours plus elements within 2 hops, including around the matches of adjacent elements. Then drop ill-formed matches, such as a face whose vertices match in the wrong order.
3. **Backtracking step:** unmatch small matched regions, under 8% of their connected component by face count. They are usually bad early guesses.
4. Run steps 2 and 3 **four times in total**. After each round, reduce the geometric cost by a quarter and halve the 8% threshold.

The matching then reads as edits:

| Result | Meaning |
|---|---|
| Unmatched face in "before" | Removed |
| Unmatched face in "after" | Added |
| Matched face with mismatched adjacency | Removed and added again |
| Matched vertex with a different position | Moved |
| Everything else | Unchanged |

### Cleanup pass (Tessera addition)

For each face reported as added or removed, find the reported faces in the other version that lie on the same plane (within the tolerance) and face the same way, and cut away the part they cover. Only what's left is drawn as changed. A plate with a new hole then shows the hole, not the whole re-split top face.

- One triangle can be partly changed, so the output is triangles, not a label per original face.
- This affects only what is **drawn** and the area totals. The matching is kept as MeshGit produced it, because merge needs the real connectivity.
- It needs polygon clipping (`shapely`) and a 3D box index (`rtree`), both new dependencies.

An early experiment ran the clipping alone, without MeshGit. It recovered a drilled plate's changed area to within 0.03% in 0.13 s, and took 0.36 s on an 82k-face sphere with a local cut. Re-splitting every triangle of a 20k-face sphere took 13 s, so dense meshes need a faster version. Those times leave out file loading and building the output triangles.

### Tolerance

`tau = 1e-5 × the "before" mesh's bounding box diagonal`. The paper has no tolerance: any movement counts. This is ours, so float32 rounding in STL doesn't show up as edits. Models far from the origin need a larger floor, because float32 spacing grows with the coordinates. Its size is still open.

### Interface

- **Geometry service:** `POST /diff` takes the `before` and `after` files and returns:
  - `unchanged` triangles (from "after"), with how far each vertex moved;
  - `added` and `removed` triangles;
  - the matching: face pairs and vertex pairs;
  - a summary: areas, volume change (`n/a` unless both meshes are watertight), bounding boxes, and the tolerance used.
- **Backend:** `GET /api/diff?before=<commit_id>&after=<commit_id>` checks that the caller owns both commits and that they're in the same project. It applies a per-user limit before any geometry work and caches the result per commit pair.
- **Viewer:** added is green, removed is red, unchanged is gray, and moved is blue, stronger the further a vertex moved (as in the paper). Colors are fixed, not theme-driven.

The same input always gives the same output, byte for byte, so results can be cached and tested against stored files.

### Performance
The target is under 5 s. The paper reports 14.5 s for 11,475 faces and 585 s for 166,974 faces, on 2013 hardware. Matching identical triangles first should help most on local edits. **Time the matching on a mesh of about 10k faces before building the endpoint or the viewer.** If it misses the target, decide then between optimising it and running it as a background job.

### Known limits
- **Re-exported curves:** a cylinder exported with 96 segments instead of 64 is a different surface, so it shows as changed. The cleanup pass only helps on flat areas.
- **Large moves with connectivity changes** may not be matched (the paper's main limitation).
- **No alignment step:** both versions are assumed to share a coordinate system. A part that was rotated as a whole shows as mostly moved or changed.
- **New walls are added surface:** drilling a hole shows its walls in green and the missing caps in red.

### Merge builds on the same matching
MeshGit's merge diffs each branch against the common ancestor, splits each diff into groups of connected edits, and applies the groups that don't overlap. Two groups conflict when they touch the same ancestor elements. That's why the diff keeps the matching and not only the colors.

### Open questions
- The tolerance floor for models far from the origin.
- Whether decimation could give a quick preview on very large meshes. It changes the connectivity MeshGit matches on, so it could never be the final result.
- Whether large-mesh GitHub mirroring becomes real LFS or stays "skip and tell the user."
- Delta-based commit storage, which waits for the diff to ship.
