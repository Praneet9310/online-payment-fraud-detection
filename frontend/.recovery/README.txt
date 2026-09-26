Verified recovery snapshot - 2026-09-26 (FINAL)

  App.jsx.verified.jsx        full frontend source: light + dark theme, theme
                              toggle replacing the topbar connection chip, API
                              status/refresh moved into the status bar.
                              Verified in headless Chrome: full theme matrix
                              (first-visit system follow, live OS change,
                              explicit toggle persistence, reload) and a
                              whole-page dark-mode audit reporting 0 light
                              surfaces. Dark override gap fixes included.
  styles-1807.css             the STYLES block, extracted verbatim from the
                              verified build (105 [data-theme="dark"] rules).
  build-1807/                 the byte-verified build of the theme work.
                              Reproducing the source from it regenerates
                              index-CcTzJCzp.js exactly.
  App.jsx.pre-theme-0307.jsx  the stale copy that overwrote the real source.

WHY THIS EXISTS

  frontend/src/App.jsx was silently overwritten mid-session with a stale copy
  of src/App.jsx. This happened TWICE. Both times the two files ended up
  byte-identical (182,441 bytes, mtime 03:07:25) with identical NTFS file
  timestamps but distinct file IDs, so one file was copied over the other
  rather than hardlinked.

  The overwrite is silent and destructive: there is no git repository, so
  there is no history and no way to recover lost work except these snapshots.

  The root src/App.jsx is the source of the stale copy. It is a duplicate of
  the frontend app and is NOT the file the build uses
  (frontend/src/main.jsx imports frontend/src/App.jsx). Deleting it removes the
  stale copy that has twice clobbered the real source.

  Safe to delete this folder only once the work is committed to version
  control. As of writing it is not.
