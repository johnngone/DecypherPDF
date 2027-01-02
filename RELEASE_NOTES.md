# DecypherPDF 0.7.9

- Add a Bookmarks Yes/No processing setting to both New scan and Settings, display the current version and backend health state in the toolbar with a GPU-available badge, and use green, grey, or red status dots.
- Default new scans to Preserve color, grey out Color and verified layout with Lossless, add hover tooltips across Settings, and clarify that defaults apply to automatic folder jobs and web uploads.
- Allow trashing cancelled, failed, and superseded items, add per-item Trash deletion and Empty Trash, and keep all files permanently on disk when Trash entries are removed.
- Add Trash retention with a 30-day default, including automatic list cleanup without deleting files.
- Add regression tests for bookmark toggling, version reporting, Trash actions, and retention cleanup.

# DecypherPDF 0.7.8

- Preserve repeated printed TOC titles when each occurrence is backed by its own printed contents row, a distinct printed folio, and a verified destination heading.
- Keep deduping same-title/same-page entries and body-heading duplicates; ignore rejected model rows, index pages, and contents-listing matches when verifying printed occurrences.
- Add regression tests for repeated titles, near-title conflicts, multiple occurrences, untrusted-tree behavior, and multiline heading validation.

# DecypherPDF 0.7.7

- Build printed bookmark hierarchy from reliable TOC indentation, carry stable row and parent ordinals through hybrid extraction, and emit trusted rows in printed order so child bookmarks cannot change parents after page sorting.
- Preserve trusted printed rows across hybrid additions and moves, allow legitimate backward page steps during validation, and reject model deletion or reparenting of printed rows.
- Prefer verified standalone headings over prose or chart-label matches, using same-folio anchor evidence; repair local numbered off-by-one destinations and recognize run-in headings and OCR-variant section identifiers.
- Tighten list-page detection, spread masthead suppression, Unicode title normalization, index-region handling, and structural heading coverage including prologue, epilogue, foreword, and afterword.
- Add regression coverage for trusted printed trees, destination repair, repeated titles, unresolved parents, spread headings, hybrid locking, and cascade routing.

# DecypherPDF 0.7.6

- Resolve numbered printed contents against the matching section identifier, so repeated labels such as Localisation and Purpose link to their own numbered heading pages; keep OCR-separated heading identifiers and digit-leading titles such as 5G and 3D intact.
- Use body-openers and conservative glued-word splitting for section-index manuals: wrong printed-index labels no longer override the visible section heading.
- Parse complete overhaul manual sub-procedure tables, including missing numerals, missing folios, wrapped titles, and repaired chapter metadata; resolve by chapter/section header with printed folio preference.
- Protect authored outlines, including mixed authored/machine outlines and non-page bookmark actions (URI, launch, named, GoToR); replace only outlines that are entirely scan filenames/timestamps or entirely invalid destinations.
- Prune unverified model-added bookmark rows without re-parenting their children: unverified parents and malformed parent rows hold their subtrees for review, while verified seed rows stay protected.
- Enforce the configured bookmark model limits across patch-only and hybrid stages with one shared provider, attempt counter, and wall-clock deadline; bound retries, response reads, and trickling HTTP responses/headers against the same deadline.

# DecypherPDF 0.7.5

- Add a deterministic-first automatic bookmark cascade: improved printed-TOC/index parsing, composite and spread folio resolution, numbering hierarchy, and gated cleanup/foldout fallbacks.
- Run conditional patch-only model edits for weak seeds and staged hybrid extraction as a last resort, using the configured OpenAI-compatible provider. Cloud image opt-out is respected and Qwen thinking stays disabled.
- Preserve authored outlines and replace only clearly machine-generated scan/timestamp outlines. Verified seed rows are protected from model deletion, moves, and budget/timeout failures.
- Keep the latest hierarchy, wrapped-heading, duplicate-title, and destination validation fixes, and classify local provider timeouts separately for retry handling.

# DecypherPDF 0.7.4

- Clarify assistant spending limits: reservations are released for confirmed non-billable failures, estimates are kept when billing is uncertain, and valid reported usage is used when available.
- Avoid masking a worker's original error when its job record has already been removed.
- Skip spending ledger rows for zero-cost local assistant requests.
- Remove retired bookmark review routes and obsolete bookmark-evidence helpers.

# DecypherPDF 0.7.3

- Scale bookmark-agent rounds, call limits, and wall-clock time by PDF page count and provider (local, DeepSeek, OpenAI Sol, or other), with editable limits in Settings -> Assistant.
- Keep the PDF viewer zoom control at a fixed width in fit-width and percentage modes so adjacent toolbar buttons stay in place.
- Add tests for page/provider budget scaling, per-provider timeouts, settings persistence, and legacy assistant configuration defaults.

# DecypherPDF 0.7.2

- Harden the GPU self-test lifecycle: verification errors leave a clear unavailable state, the probe is cancelled and joined on shutdown, and explicit CPU jobs can start while GPU checking continues.
- Refund estimated assistant spending reservations when provider requests fail, and enforce the local GPU-busy guard across the shared bookmark adapters.
- Restore a document-wide 300-second deadline and 32-call budget for the shared bookmark agent, including per-request timeouts.
- Add regression tests for probe failures and shutdown, spending refunds, agent deadlines, and GPU-busy guards.

# DecypherPDF 0.7.1

- Unify automatic bookmark review for OpenAI Sol, local Qwen, DeepSeek, and other OpenAI-compatible providers through the same document-tool agent, shared plan verification, and skip decision.
- Keep the offline deterministic fallback intact and skip model review when a locally verified outline passes the strict completeness gate.
- Batch up to three independent read-only inspection calls per turn and allow parallel page/image inspection when the provider supports it.
- Preserve vision-enabled page overview and region inspection, wrapped heading verification, and model-selected skip decisions for scans without reliable navigation structure.
- Extend bookmark routing, agent batching, wrapped heading, offline fallback, and provider integration tests.

# DecypherPDF 0.7.0

- Recover bookmark hierarchies from printed contents, drawing and sheet groups, numbered headings, and piece-list continuations before asking a provider for help.
- Add a bounded provider chooser for OpenAI-compatible and local models. Models select verified candidate IDs instead of inventing titles or pages; each PDF is capped at 32 calls and 300 seconds, including crop reads.
- Add measured candidate evidence for front matter, body headings, figure titles, diagram blocks, title-block crops, and TOC-linked pages. Reject unsupported, duplicate, mistimed, and caption-only selections.
- Add the OpenAI Sol bookmark route with Responses API tools, spending limits, and page overview/region images. Authored bookmarks and existing deterministic outlines are preserved.
- Extend bookmark, recovery, evidence, structure, assistant routing, and budget tests.

# DecypherPDF 0.6.0

- Build nested bookmarks from printed contents, procedure indexes, and job-numbered inspection sheets. Verify physical page destinations before linking.
- Give the configured assistant a shortlist of destinations for ambiguous indexed entries.
- Retry sparse OCR on higher-resolution crops to recover isolated headings in scanned manuals.
- Show upload progress and keep the OCR overlay in sync with edits.

# DecypherPDF 0.5.0

- Simplify Assistant settings with an Enable AI switch and the existing provider presets. Pausing AI preserves the saved connection and key.
- Require an explicit opt-in for new local HTTP connections. Keep existing local HTTP setups working and enforce cloud policies for hosted providers.
- Mask saved API keys in Settings, close Settings on backdrop clicks, and center the empty History panel.

# DecypherPDF 0.4.0

- Publish the container at `ghcr.io/johnngone/decypherpdf`.
- Use `decypherpdf` for the CLI, Compose service, and Unraid template.
- Existing Unraid installs can upgrade by setting Repository to `ghcr.io/johnngone/decypherpdf:0.4.0` and keeping their folder mappings. Older image tags remain available under `decypher-pdf`.

# DecypherPDF 0.3.1

- Compare matching front and back cover scans locally and propose a draft removal.
- Keep document edit permissions when retrying an earlier chat request.

# DecypherPDF 0.3.0

- Let document chat propose a page move or removal when asked to select and position a cover.
- Apply a current single-page proposal to the draft when the user confirms it in chat. Publishing remains a separate step.
- Show a reviewable draft action for explicit page deletion commands.

# DecypherPDF 0.2.0

- Improve OCR on rotated scans and flag incomplete or reversed lines in the exported PDF.
- Generate bookmarks from verified printed contents and indexes. Use configured DeepSeek assistance to resolve ambiguous navigation.
- Match rescans to existing pages and review replacements in reversible drafts.
- Preserve existing text when correcting OCR in PDFs with subset fonts.

# DecypherPDF 0.1.0

Initial development version for testing with copies of scans.

- Two-panel upload and History workspace with a settings dialog
- OCR before adaptive compression, verified 7-Zip originals and ordered binders
- Synchronized source, PDF, OCR and overlay views
- Review checklist, page notes, bookmarks, attachments, crop, split and stitch
- Reversible drafts, explicit publication, version history and paired file management
- Optional document assistant with local or cloud endpoints and estimated spending limits

Use dedicated folders for this application. Review numbering, fine detail and plate seams before relying on a result. See the [setup and review guide](README.md).
