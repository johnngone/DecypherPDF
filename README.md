# DecypherPDF

<img src="src/folderocr/static/logo.svg" width="64" alt="DecypherPDF icon">

DecypherPDF turns scanned manuals into searchable PDFs and verified archives of the original scans. It runs locally. A document assistant is optional and off by default.

This is a separate application built from the RapidOCR PDF Pipeline processing engine. Use a new set of folders and a separate database. The Python package name `folderocr` and the `FOLDER_OCR_*` environment variables are retained for compatibility with the worker processes.

## Start with Docker Compose

The [v0.7.9 release](https://github.com/johnngone/DecypherPDF/releases/tag/v0.7.9) includes `compose.yaml` and the `decypherpdf.xml` Unraid template. Both use `ghcr.io/johnngone/decypherpdf:0.7.9`.

Use a trusted network. The service opens on port 18081. Set a password in **Settings → System** before giving other people access. Anyone with access can manage the files and use any configured provider account.

1. Download `compose.yaml` from the release. Choose four separate writable folders. The Compose defaults use `folders/input`, `folders/output`, `folders/originals` and `folders/data`. On Linux, create them under the account chosen for PUID and PGID and adjust those values in `compose.yaml` to match.
2. From the folder containing `compose.yaml`, run `docker compose up -d --no-build --pull always` to run the published image.
3. Open [DecypherPDF](http://localhost:18081). Drop in a test PDF and open its entry in History.

If you have a source checkout, run `docker compose up -d --build` to build locally. The build downloads and verifies the OCR models.

When upgrading a Compose install from v0.3.x, run `docker compose stop decypher-pdf` with the old Compose file first. Then upgrade the file in the same directory, preserve your volume mappings, and start the new `decypherpdf` service.

**Use copies for the watch folder.** After the output is written and the archive is verified, DecypherPDF removes the unchanged input from the watch folder. It leaves a changed input in place for another job. Browser uploads work on server-side copies.

| Mount | Contents |
| --- | --- |
| `/input` | Incoming files. Each settled file creates a separate job. |
| `/output` | Published searchable PDFs |
| `/originals` | Matching `.original.7z` archives |
| `/data` | Private database, working files, OCR, review history, source copies, credentials and logs |

Use **Settings → Folders** to select subfolders within the mounts and test write access. Keep the data directory on local storage suitable for SQLite. Keep a backup of all four folders together, with the service stopped. A document with several revisions can need substantially more space than its final PDF.

The container includes CPU and NVIDIA runtimes. CPU works without a GPU. For NVIDIA, expose the GPU to Docker and set `NVIDIA_VISIBLE_DEVICES=all`. See the commented option in Compose.

## Install on Unraid

1. Download `decypherpdf.xml` from the release and save it on the Unraid boot drive as `/boot/config/plugins/dockerMan/templates-user/my-decypherpdf.xml`.
2. Open **Docker → Add Container**, select **decypherpdf**, and set a free host port for container port `8080`.
3. Set all four folder mappings shown above and click **Apply**.

To upgrade an existing Unraid install, edit its container and set **Repository** to `ghcr.io/johnngone/decypherpdf:0.7.9`. Keep the existing port and folder mappings.

## Scan and review

- Drop a PDF, JPEG, PNG or TIFF. With multiple files, choose separate jobs or a single binder. Check the natural filename order, preview the first pages and rearrange them before combining.
- **Smart lossy** runs OCR before image compression. It tries 300 dpi for confidently identified text pages and keeps the source sampling resolution for illustrations, covers, fine print and uncertain pages. A 600 dpi drawing stays at its original resolution. Low-resolution scans cannot regain missing detail. The encoder compares size and dark detail before accepting a candidate. Shared or masked images can stay unchanged.
- **Automatic color** protects color covers and detected color content. **Preserve color** keeps RGB scan streams. **Monochrome** requests grayscale or bilevel encoding where supported. **Lossless** keeps source image pixels and disables the color choice. The optional size target gives a checklist warning if exceeded. It does not force aggressive compression.
- **Preserve color** and **Bookmarks Yes** are the defaults. Set **Bookmarks** to **No** to skip automatic bookmark extraction; authored bookmarks stay intact. **Settings → Processing** sets the defaults for automatic folder jobs and web uploads.
- History shows progress and issue counts. Open a result to compare the source and output with linked zoom and scrolling. **Full scan** reveals the uncropped source. **OCR only** displays hidden text and can be blank on native PDF pages. Double-click a hidden line to correct it. **Overlay** helps check placement.
- Inspect the checklist for numbering gaps, unusual order, repeated scans, edge ink, weak OCR and bookmark destinations. Blank and duplicate pages are retained. A skipped printed number may represent a plate, a blank or a new section. Unnumbered omissions and complete missing sections can go undetected. Check important pages against the binder.
- Add a note to a page or selection. Use **Tools** to edit pages, crop, split, attach a rescan, update bookmarks and metadata, add red text, or run OCR again. Stitching takes consecutive left and right scans with matching scale and a strong shared edge. Inspect the seam. Cropping and stitching rasterize the affected pages. Recompression from the source can replace previous visible edits.
- Select **Recheck** after edits. **Save report** exports page sources, processing choices, review findings and revision labels. Notes, chat and review decisions are private application data.

The first successful job writes the PDF and archive automatically. Subsequent document edits stay in a draft. Use **Undo**, **Redo** or **Versions** to review earlier states. **Publish** verifies the PDF, updates the checklist and replaces the published output. A pending transaction is resumed on restart. External changes to an output stop publication.

A combined archive contains unchanged source files in numbered folders. A source still appears if even one of its pages contributes to the published PDF. Fully replaced scans stay in private history for undo. File operations affect the PDF and archive together and require confirmation. Completed, failed and cancelled items can be moved to Trash. Deleting individual Trash entries, or emptying Trash, removes only the list entries; files on disk stay permanently (including hidden `.trash` folders). Trash entries expire from the list after the retention period, 30 days by default in **Settings → Storage**. Batch actions run one job at a time. Reprocessing starts a new pair from the complete contributing source files, without the draft edits.

## Optional document assistant

Open **Settings → Assistant** and turn on **Enable AI**. Pick a provider preset or enter an OpenAI-compatible base URL, model ID and API key. Hosted endpoints use HTTPS and the cloud budget and image-sharing settings. Turn on **Allow insecure HTTP on trusted local servers** if your own Ollama or another local server uses an HTTP URL. DecypherPDF preserves permission for existing local HTTP configurations. The endpoint must be reachable from the DecypherPDF server. With containers, localhost refers to the container itself.

Presets cover Ollama, OpenAI, DeepSeek and OpenRouter. Check model availability, tool support and pricing for your account. Enter your own per-million-token rates and document and monthly spending limits. Estimates are local safeguards and can differ from provider billing. DecypherPDF releases spending reservations for confirmed non-billable failures, keeps the estimate when billing is uncertain, and uses valid reported usage when available. Set provider-side limits as well.

Bookmark review limits scale with document pages and provider. By default, the agent allows 18 rounds for up to 50 pages, adds one round for each started block of 100 pages above that (so 51 pages gets 19 rounds), and caps at 30 rounds. Calls are twice the rounds, bounded between 32 and 64. Time is the rounds multiplied by the provider allowance (25 seconds for local models, 10 for DeepSeek, 30 for OpenAI Sol, 20 for other providers), bounded by that provider's maximum. **Settings → Assistant → Bookmark agent limits** controls the page thresholds, round and call limits, and per-provider time allowances.

Automatic bookmarking runs the local deterministic extractor first and skips the model when the outline is already well supported. Weak seeds can use a bounded patch-only model pass, and staged hybrid extraction runs only as a last resort for fragmented or still-unverified outlines. Authored bookmarks are preserved; only clearly machine-generated scan/timestamp outlines are replaced. Verified deterministic rows are protected from model deletion, moves, and timeout or budget exhaustion. Offline mode uses only the deterministic stage.

The **OpenAI** preset uses `gpt-6.2-sol`. Enter an API key for a billed OpenAI project and leave automatic investigation enabled to use it for bookmarks. Sol starts with local OCR and layout cues, then can search headings, inspect neighboring pages, and revise an outline after validating its links. Turn on cloud image sharing to let automatic bookmark review request page images, contact sheets, and detail crops. Authored PDF bookmarks are preserved. Each request counts toward the assistant's spending limits. The job keeps the local outline or a validated draft if review stops early.

Automatic investigation can also send a small set of OCR excerpts and findings after local checks. Document chat can send notes, headings, recent messages, OCR text and search results. Images in chat require both the cloud settings opt-in and a per-message selection. Use Offline mode to disable model requests. Only configure endpoints you trust. The provider key is stored in a private server file in the data mount, outside the processing settings export. Protect the data mount and its backups. Use HTTPS on the network when transmitting passwords or provider keys.

The model may propose a structured edit or inspect text. Simple commands for a single page can immediately update the draft. Other changes require review. File operations are confined to managed documents. The model cannot run arbitrary commands or publish a draft. Log and preview cleanup requires a separate confirmation, whether requested through chat or **Settings → Storage**.

## Development

Use Python 3.12 and install 7-Zip (`7zz` or `7z`). The optional JPEG 2000 and JBIG2 checks use OpenJPEG command-line tools and jbig2dec. Run in a new virtual environment.

```sh
python -m pip install -r requirements/cpu.txt -r requirements/test.txt
python -m pip install --no-deps -e .
python tools/prepare_models.py
python -m folderocr --host 127.0.0.1 --port 18081 --root .runtime --models .models
```

Run `python -m pytest -q` for the regression suite. For browser checks, install Playwright Chromium or set `OCR_BROWSER` to a Chrome executable, then run `python tools/browser_check.py`. Synthetic fixtures and screenshots stay under ignored artifacts. Run `python tools/privacy_check.py --staged` before committing. Keep credentials, scans, model weights and runtime folders outside version control.

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
