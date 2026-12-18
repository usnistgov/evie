# Security Policy

## Reporting a vulnerability

**Please do not open a public issue for a security problem.**

Use GitHub's private vulnerability reporting on this repository
(Security → Report a vulnerability), which opens a channel visible only to the
maintainers. If that is unavailable to you, email
**zachary.grey@nist.gov** with `[evie security]` in the subject.

Please include what you need to make the problem reproducible: the version or
commit, the platform, the input that triggers it, and what you observed. A
proof of concept helps but is not required — a clear description of the class
of problem is enough to start.

You can expect an acknowledgement within five working days and an assessment
within fifteen. If a fix is warranted we will agree a disclosure timeline with
you; if we conclude the behavior is intended we will explain why, and that
explanation is itself something you are welcome to argue with.

There is no bounty program. Credit is offered in the release notes unless you
prefer otherwise.

### Supported versions

`evie` is at 1.0.1. Only the latest release receives fixes.

---

## What this software is, in security terms

`evie` is a **scientific analysis library and a local, single-user tool.** It
is not a service, it does not authenticate remote users, and it is not designed
to process input from an adversary. Understanding that shapes which risks are
real.

The realistic exposures, in order of how much they should worry you:

1. **Data files you did not write.** The library reads images, orientation maps
   and curve ensembles. A malicious file is the most plausible attack an
   ordinary user will meet.
2. **The local dashboard**, if you run it. It opens a socket.
3. **The dependency supply chain.** Larger than either of the above by volume,
   and the one that changes without you doing anything.

### Deserialization: nothing `evie` reads is ever unpickled

NumPy can only read an object array with `allow_pickle=True`, and unpickling
**executes arbitrary code contained in the file**. Sharing files is ordinary
in research — a colleague's curve ensemble, their saved results — so a format
that needed unpickling would make opening one a code-execution vector. This is
a security decision and it is load-bearing:

- **Packed curve ensembles** (`.npz`, `.mat`) are flat coordinate arrays plus
  integer offsets, never an object array.
- **Saved results** (`.npz`) hold only numbers, booleans and text.
  `save_results`, which every writer passes through, refuses to write anything
  that could only be read back by unpickling.
- **Every reader uses `allow_pickle=False`.** A file that stores Python
  objects is refused with an explanation, not read. Listing a folder of
  results reads key names only.

If you are extending a reader or a writer, keep it that way. Tests guard each
of these, including that listing or loading a hostile file runs nothing.

Relatedly, `.npz` and `.mat` inputs are **inspected rather than trusted by
extension** — `evie` writes its own results as `.npz`, and claiming the
extension made a results file look like valid input.

### Size limits: every file, before it is decoded

A small compressed file can declare an enormous image or array, and decoding
it would exhaust memory: a "decompression bomb". So every input file is
checked where it is read, before anything is decoded, and not a sample of a
dataset:

- **Images**: file size, and the dimensions the header declares, page by page
  and in total for a multi-page TIFF.
- **EBSD orientation maps and curve files**: file size.
- **Compressed curve containers** (`.npz`, `.mat`): the sizes their arrays
  declare, read from the array headers before anything is loaded. Only the
  variables the packed format defines are read from a `.mat`.

The limits are environment variables (`EVIE_MAX_*`, listed in the package
README), so a legitimately larger dataset is one setting away.

### Path handling

Run inputs — image directories, saved ensemble sets — are validated against
the resolved data root, and paths escaping it are rejected.

**A file that names a path gets no more trust than the path would.** Six
kinds of file do, or could:

- **A saved ensemble set** lists the directories its images come from. A
  manifest is a file: it can be edited, or handed to you, and it can name any
  path. So the function that opens those directories refuses any outside the
  data root, whoever calls it, and does so before touching it. A set with a source
  outside the data root is listed as broken and will not run. It can still be
  reopened, corrected or deleted, because those only touch the manifest.
- **A saved results file** records the image directory it was computed from.
  The terminal UI reopens that directory only to draw overlays, and when it
  lies outside the data root it shows the path and asks first.
- **The session history** records the directory of each earlier run. Replaying
  one checks that directory as if it had been typed in now, under the flags of
  the present launch rather than those of the recorded one.
- **A headless configuration** may **name** its results and log files but not
  choose their folder: configurations are made to be passed around, and one
  you were given must not be able to write wherever you can.
- **A configuration's remembered folders** (`[data_paths]` in an `.evierc`,
  which the dashboard lists as datasets) are looked at only inside the data
  root, or anywhere under `--allow-external`. The configuration may be one
  you were given, or the `.evierc` in the folder you started from.
- **A GIS file.** GDAL, which reads `.shp`, `.geojson` and `.gpkg` files for
  `evie`, also reads formats made of references to other files or to web
  addresses, and it picks the format from a file's content, not its name. So
  `evie` first checks that each file is what its extension says, and refuses
  one that is really another format before GDAL opens it.

On Windows a network path (`\\server\share`) is refused from its text, before
anything asks whether it exists. Asking is enough to make Windows connect to
that server and offer it your credentials.

**The dashboard reads and writes only its own files, in its own folders.** It
loads and saves sessions only as `.npz` and configurations only as `.evierc`,
only in the results folder or the data root, it never creates a folder, and it
replaces an existing file only when you confirm. Its requests arrive over a
socket, so whatever held the session token must not be able to read your
other files, write anywhere else (a `~/.evierc` that quietly changes your
later runs, say, or a file in a folder your shell runs at login), or name a
network share. To keep results somewhere else, set `EVIE_RESULTS_DIR` before
launching: that choice is yours, made outside any request.

In the terminal UI and on the command line, a path you type yourself (a save
location, `--output`) goes where you say: the person typing it is you.

`--allow-external` (dashboard) and `--allow-external-paths` (terminal UI) lift
the location rules for what is **read**, network locations included: the
directories you name, a session the dashboard loads, **and the sources of any
saved set you open**. Use them with folders and sets you trust. They never
widen where the dashboard writes, and the kind of file is never lifted.

None of this is a sandbox. `evie` runs with your privileges and can read what
you can read, and the libraries that decode your files run inside it. **Analyze
only data you trust**: you choose what `evie` reads, and a file whose origin
you cannot vouch for should not be opened at all. What `evie` adds is narrower:
it decodes images only as PNG, JPEG, TIFF, BMP or GIF, whatever a file's name
says, and it checks every file's size before decoding it.

A directory you pass to a library function yourself is read as given. A saved
set's sources are the exception, because they come from a file: the library
refuses those outside the data root unless the call opts in, with
`with evie.validation.allowing_external_sources(): ...` around it.

`evie` also reads the `.evierc` in the folder you start it from. Its settings
change the defaults of your analyses, though never the location rules above,
so check one you did not write before starting `evie` in that folder.

On the MATLAB/Octave side, the platform's `imread` chooses the decoder from a
file's content, and Octave's can pass some formats on to Ghostscript. Keep
Ghostscript up to date on any machine that opens data you did not make.

### The web dashboard

Install with `[gui]` and run with `python -m evie.gui`. It is a configuration
writer and a heads-up display for a pipeline you are running yourself.

- **Binds to `127.0.0.1` only.** It is not reachable from your network.
- **Per-session token**, issued at startup and required by every API and
  WebSocket request. (The static page itself loads without it; it holds no
  data until the token is presented.)
- **Host-header validation**, which blocks DNS-rebinding attacks that would
  otherwise let a web page in your browser reach a loopback service. The
  WebSocket handshake is checked the same way.
- **Same-origin only.** The WebSocket, and every request that changes
  anything, is refused when it comes from a page of any other origin, another
  port on this machine included.
- **The token stays off command lines.** A browser keeps the address it was
  started with in its argument list, which every account on a Linux or macOS
  machine can list. So on those desktops the launcher hands the browser a
  private file (readable by you only, removed when the dashboard stops) that
  forwards it to the dashboard. On a host with no display (an SSH session, an
  HPC login node) it starts no browser at all and prints how to tunnel in.
  Windows does not show one account's command lines to another, so there the
  address is opened directly.
- **The token leaves the address bar** as soon as the page loads, so browser
  history, screen sharing and copied links do not carry it.
- **A Content-Security-Policy** that lets only the dashboard's own script run,
  so markup injected through a crafted file name cannot execute. The page may
  talk only to its own server, and no other site may frame it, hold a
  reference to its window, or embed its responses.
- **Refused requests are reported** in the terminal that started the
  dashboard (see A09 under "Review against the OWASP Top 10" below). A tab left
  open from an earlier session is the usual cause. Otherwise a web page in your
  browser, or another program, tried to use the dashboard and was refused.
- **Plain `uvicorn`, not `uvicorn[standard]`** — deliberately declining four
  packages the dashboard never uses plus a C HTTP parser, leaving HTTP parsing
  to the pure-Python `h11`. Throughput is irrelevant for a single-user loopback
  service, so the smaller attack surface is free.

**Do not expose this dashboard to a network.** It has no user model, no
authorization beyond the session token, and was never designed to face one. If
you need remote access, tunnel over SSH rather than changing the bind address.

### Dependencies

- **One declaration, not two.** `python/pyproject.toml` is the single source of
  dependency truth; there is deliberately no `requirements.txt`. Two files that
  must agree will eventually disagree, and a disagreement over whether an
  accelerator is optional is enough to make continuous integration and a plain
  `pip install` take different code paths and report **different p-values for
  the same seed**.
- **Minimal and segregated.** The core installs a scientific stack; everything
  else is an optional extra, so your exposure matches what you actually use.
- **Version floors are treated as a control.** A floor set too low silently
  permits a vulnerable install even when the developer's own machine is
  current. Floors are raised whenever an audit forces a bump, and the reason is
  recorded inline in `pyproject.toml`.
- **A floor must name a version that actually exists.** A constraint referring
  to a release the project never published is not a weak floor, it is *no
  floor* — it forbids nothing while looking deliberate. This is most likely
  after a package is renamed and its version series restarts, when a floor
  copied from the old name can silently mean "any version at all". Audits here
  check floors by resolving them, not by reading them.
- **Every extra is installed in the audit job.** An extra that is not installed
  is an extra that is not audited: advisories otherwise sit undetected beneath
  the declared floors of extras the audit never reaches.
- **The floors themselves are audited.** A fresh install gets the newest
  versions, but a floor is what an older environment is still allowed to keep.
  CI resolves every extra at its declared minimum and audits that set as well.
- **A floor can reach past the direct dependencies.** Re-installing into an
  existing environment keeps any release already there that satisfies the
  declared constraints, including releases of packages an extra pulls in only
  indirectly, which the floor audit resolves at their newest. When an advisory
  hits such a package, the extra gets a floor of its own for it.

### Code and data fetched for you

- MATLAB's `setup()` fetches chebfun and crameri at **pinned commits**,
  verifies each before use, and adds them at the **end** of the path, so they
  cannot replace a built-in or a project function.
- The data fetch scripts verify each download's **SHA-256** and discard any
  file that does not match.
- Pre-commit hooks are pinned to commits, and release tooling to exact
  versions.

**Audit history.** The dates matter less than the pattern:

| Date | Result |
|---|---|
| 2026-12-18 | Release 1.0.1. GitHub code scanning, on since the repository went public, raised 28 alerts: 27 were paths that pass through the validation routines described above, which the scanner does not model, and were dismissed with the routine named in each; the 28th, an event name from the dashboard's own connection placed in a browser-console format string, is fixed. The dashboard's directory check now tests whether a path is inside the data root before testing whether it exists, so a refusal does not reveal whether a folder outside the root exists. Newest and floor dependency sets re-audited clean, every extra. |
| 2026-12-07 | The weekly dependency audit found that the build requirement's floor, `setuptools` ≥ 82.0.1, admitted two advisories (one medium, one low); it is now ≥ 84.1.0. Neither was reachable from a normal install, which builds with the newest setuptools. The floor audit had never seen it, because a build requirement is not an ordinary dependency, so CI now audits that floor too. The same day, a review against the OWASP Top 10 (2025) (see above) moved the dashboard's token check ahead of parameter validation on every route, and added a test that sends every route a request without the token. The next day, following that review, the dashboard began reporting each request it refuses in the terminal that started it. |
| 2026-11-30 | A developer environment re-installed over an older one still held vulnerable releases of four packages that the extras reach only indirectly. The floor audit resolves those at their newest, so it could not see them. Each now has a floor in the extras that reach it: `jupyter-server` ≥ 2.21.0 and `tornado` ≥ 6.6.1 (`notebooks`; `tornado` also `test`), and `urllib3` ≥ 2.8.0 and `certifi` ≥ 2026.10.18 (`notebooks`, `ebsd`). They join the `soupsieve` ≥ 4.0.0 floor of 2026-11-23 (`notebooks`, `test`). Both floor sets re-audited clean; the full suite is green on Python 3.11 and 3.12, at the floors as well. |
| 2026-11-09 | Full review of the release tree before submission. Found and fixed: a saved ensemble set's manifest could name source directories outside the data root, and they were opened without the check this policy described. Listing datasets in the dashboard was enough, and on Windows a network path in a manifest would have made the machine contact the server it named. The terminal UI reopened the image directory named in a saved results file the same way, a replayed session's directory went unchecked, and the two-sample workflow's second directory was never checked. The dashboard's configuration export wrote a file of any type to any path it was given. A manifest that named itself, or had the wrong shape, failed the dashboard's whole dataset list. The WebSocket handshake was outside the Host-header check, and a token holding non-ASCII characters produced an error instead of a refusal. Verified clean: newest and floor dependency sets, no secrets, nothing unpickled, no shell execution on input, workflow actions pinned. Full suite green on Python 3.11. |
| 2026-10-21 | The floors audit found eight advisories in `Pillow` 12.3.0. All are fixed only in 13.0.0, which requires Python 3.11, so **Python 3.10 support was dropped** (matrix 3.11 / 3.12). Four floors rose to their first releases with Python 3.11 wheels: `numpy` 1.23.2, `scikit-image` 0.20.0, `numba` 0.57.0, `ripser` 0.6.8. Two rose to what their neighbors allow: `networkx` 2.8, `ipykernel` 6.5.1. A floor that cannot be installed is no floor. Both floor sets re-audited clean; the full suite passes at the floors on Python 3.11. |
| 2026-10-04 | Full review of the release tree. Found and fixed: saved results were read with `allow_pickle=True`, contradicting this policy's own deserialization commitment, which until then held for curve ensembles only; even listing a results folder unpickled files it did not recognize. Three floors admitted six advisories (`jupyterlab` → 4.6.4, `ipython` ≥ 8.10.0, `scipy` → 1.10.0), unseen because only the newest resolution was audited. A headless configuration could choose where its log and results were written. One file name in the dashboard was shown unescaped. MATLAB dependencies were fetched unpinned, and data downloads were not verified. The battery images' microscope metadata, which identified the instrument and its operator account, was removed. Full suite green, and green at the raised floors on Python 3.10. |
| 2026-09-14 | Two floors found admitting advisories on a fresh resolve: `geopandas` → 1.1.2 (CVE-2025-69662, SQL injection in `to_postgis()`), `httpx2` → 2.12.0 (five advisories, two HIGH). The `httpx2` floor was a **no-op** — `>=0.28` named a version that package never published, so it excluded nothing. Verified by resolving the old constraints, which landed on `geopandas 0.14.0` and `httpx2 2.0.0`. Re-audit clean; 1053 tests pass on the bumped versions. |
| 2026-07-29 | 25 advisories found and remediated the same day: `Pillow` → 12.3.0, `jupyterlab` → 4.6.2, declared floors raised to match. All `[gui]` packages were clean. Re-audit clean; full suite and the bit-for-bit engine parity test green after the bump. |
| 2026-07-09 | `[gui]` dependencies brought into audit scope; frontend output escaping added. |
| 2026-06-28 | Core dependency audit; Python 3.9 support dropped (matrix 3.10 / 3.12). |

The 2026-07-29 result is worth naming: every finding was in the **core
image parser** — the oldest and most-exercised dependency — and **none** were in
the newer, network-facing dashboard stack. Audit freshness, not interface
surface, is where this project's dependency risk lives.

### Automated controls

| Control | What it covers | Enforced |
|---|---|---|
| `pip-audit` in CI | Known advisories across the core and **every** extra, at the newest versions **and** at the declared floors, the build requirement's included | server-side |
| Content-Security-Policy | Injected script in the dashboard page | your browser |
| `bandit` in CI | Static analysis of `python/evie/` | server-side |
| Test suite | Every pull request, Python 3.11 and 3.12 | server-side |
| Dependabot | Dependency updates and security alerts | server-side |
| Secret scanning with push protection | Credentials in a push, before it reaches the repository | server-side |

Push protection blocks a push that contains a recognized credential on
GitHub's side, where nobody can skip it. It replaced a local `detect-secrets`
pre-commit hook, which a contributor could bypass with `--no-verify` and which
never ran on a fork. If push protection blocks your push, treat the finding as
real until you have shown otherwise.

### `evie` does not embed an AI agent

**`evie` is a harness around principled mathematical routines. It does not ship,
embed, or endorse an autonomous agent, and there is no plan to.** An earlier
roadmap item for a local language model driving the pipeline was canceled
permanently: measured against the dashboard's actual purpose — writing a run
configuration and showing a live view of a run — it added nothing the run form
does faster, while introducing by far the largest attack surface in the project.
A model driving a command registry is, structurally, code execution behind a
natural-language front door.

What `evie` does provide is a **validated, typed command surface** that external
tooling may drive if an operator chooses. That choice, and its consequences,
belong to the operator:

- Driving it requires being **on the same machine** and holding **that
  session's token**. An external caller is exactly as privileged as the user
  already is, and gains no capability the dashboard does not already have.
- Every request still passes through `RunSpec` / `evie.validation`. Nothing
  reaches the pipeline unvalidated because a program sent it rather than a
  person.
- If you connect a model to it, **you** own the resulting risk — prompt
  injection, unintended tool calls, and anything the model persists are yours to
  threat-model, not properties of `evie`.

### Endpoint security tooling (EDR)

Launching the dashboard can trigger a behavioral alert from endpoint protection
such as SentinelOne, CrowdStrike, or Defender for Endpoint. **This is expected
and is not an indication of a flaw.**

The launch produces a process chain that behavioral heuristics score: a shell
starts a Python interpreter (in a virtual environment, which on Windows may be a
launcher executable inside the user profile), which opens a listening socket,
opens a browser, and spawns worker processes for parallel computation. Each step
is ordinary for scientific and development tooling; the combination resembles
patterns detection engines are tuned to notice.

If your endpoint agent flags it, verify rather than assume — check the listening
socket is bound to `127.0.0.1`, and that the process tree is the one you
started. **An EDR detection is not evidence of a vulnerability, and neither is
its absence evidence of safety.**

### Review against the OWASP Top 10 (2025)

NIST's IT security guidance refers to the
[OWASP Top 10](https://owasp.org/Top10/), the Open Worldwide Application
Security Project's list of the ten most critical security risks to web
applications. On 2026-12-07 `evie` was reviewed against the 2025 edition, one
category at a time, using each category's "How to prevent" list. The review
covers everything in this repository. The dashboard gets the most attention,
because it is the only part that is a web application. Each statement below was
checked against the code, not carried over from earlier text in this document.

Much of the Top 10 assumes a networked service with many users: accounts,
passwords, TLS, central logging. The dashboard is a single-user tool on the
loopback interface, so several categories apply only narrowly. The table says
where, and why.

| Category | How it applies to `evie` |
|---|---|
| **A01 Broken Access Control** | **Applies to the dashboard.** Every request under `/api`, and the WebSocket, needs the session token. The check runs before anything else in a request, including validation of its parameters, so the dashboard denies by default. A test sends every route a request with no token and with a wrong one. The Host and Origin checks refuse DNS rebinding and pages from any other site, another port on this machine included. Every refusal is reported in the terminal that started the dashboard (see A09). No cross-origin (CORS) headers are sent, so no other site can read a response. The page's folder holds only the page's own files and is never listed. File access is limited to the data root and `evie`'s own folders (see "Path handling"). *Server-side request forgery:* the package makes no network requests of its own. The launcher's only connection is to the dashboard's own loopback port. GIS files are checked so that GDAL cannot be steered to a web address. *Not applicable:* record ownership and roles, since there is one user. |
| **A02 Security Misconfiguration** | **Applies.** The safe settings are the defaults, and nothing loosens them. The bind address is fixed to loopback, with no option to change it (pinned by tests). Each launch makes a fresh random token, so there are no default credentials. The interactive API pages FastAPI normally serves (`/docs`, `/redoc`, `/openapi.json`) are turned off. Every response carries the security headers listed above. An unexpected error returns a generic message, never a stack trace. The install is minimal: plain `uvicorn`, and everything beyond the core is an optional extra. |
| **A03 Software Supply Chain Failures** | **Applies.** See "Dependencies", "Code and data fetched for you" and "Automated controls". In short: one declaration of dependencies; minimum versions audited for known advisories, the build requirement included; every extra installed and audited; Dependabot weekly for Python packages and GitHub Actions; workflow actions pinned to commit hashes; downloads verified by SHA-256; MATLAB dependencies fetched at pinned commits. Releases are built in CI and published to PyPI through Trusted Publishing, so no upload token is stored anywhere. The dashboard's page uses no third-party code: no CDN and no JavaScript packages. GitHub's dependency graph lists every declared dependency, the build requirement included, and the workflow actions at their pinned commits, and exports the list as a software bill of materials (SBOM) in SPDX format (Insights → Dependency graph → Export SBOM). It names the Python packages without versions, because `evie` declares minimum versions and the installer chooses the exact ones. *Not yet done:* an SBOM of the exact versions each release was tested with is not published with releases. |
| **A04 Cryptographic Failures** | **Applies narrowly.** `evie` stores no passwords, keys or personal data. Its one secret is the dashboard's session token: 128 bits from Python's `secrets` module, compared in constant time, never written to disk or to a log, and valid only while that dashboard runs. The dashboard's traffic is plain HTTP over the loopback interface (`127.0.0.1`), which the operating system keeps inside the computer: it never reaches a network, and no other computer can connect to it. Other programs and accounts on the same computer can connect, which is why every request needs the token, and only someone allowed to capture network traffic on that computer could read it. Another computer can reach the dashboard only through a tunnel the user sets up, such as SSH port forwarding, which encrypts what crosses the network. The SHA-256 hashes `evie` computes (asset versions, run digests) are identifiers, not security controls. |
| **A05 Injection** | **Applies.** There is no database and no query language. `evie` never runs a shell or another program on its input, never evaluates input as code, and never unpickles a file (see "Deserialization"). Configuration files are read with Python's standard `tomllib`, which cannot run code. The dashboard escapes the strings it writes into them. *Cross-site scripting:* text that comes from files is escaped before the page shows it. The Content-Security-Policy stops injected script from running, even if an escape were missed. |
| **A06 Insecure Design** | **Applies.** The threat model is stated at the top of this document and decides which risks get controls. Tests cover misuse as well as use: hostile and oversized files, paths that escape the data root, network paths, foreign origins, missing tokens. Run parameters have upper bounds, so a request cannot ask for an unbounded computation. The decision not to embed an AI agent is a design decision for the same reason (see below). |
| **A07 Authentication Failures** | **Applies narrowly.** There are no accounts or passwords, so multi-factor authentication, password rules and account enumeration do not arise. The session token is the only credential. It is random and new at each launch, and it ends with the process. It is not a cookie, so a page from another site cannot use it in a cross-site request. It is removed from the address bar when the page loads, kept for that tab only, and kept off command lines. At 128 bits, guessing it is impractical. There is no lockout after wrong tokens, by design: any web page open in your browser can send wrong tokens, so a lockout would let it lock you out of your own dashboard. Refused requests are reported instead (A09). The token is printed in the terminal that started the dashboard: keep that output to yourself. |
| **A08 Software or Data Integrity Failures** | **Applies.** Nothing `evie` reads is unpickled, and its file formats are plain arrays and text. Downloads are verified by SHA-256 and pinned commits. CI runs the full test and audit suite on every push and every pull request, on every branch. Releases are built and published by CI, not from a developer's machine. Each file uploaded to PyPI also carries a signed attestation (PEP 740) that ties it to this repository's release workflow, so anyone can check where a file came from. The first public release will be the first to carry one. |
| **A09 Security Logging and Alerting Failures** | **Applies narrowly.** A single-user local tool has no security operations team to alert, so there is no central logging or monitoring. The dashboard reports each request it refuses in the terminal that started it: what was asked for, why it was refused (no token, a wrong token, a page from another site, or an address other than `localhost`), and the page or address the request named. A report never contains the token, or the query part of an address, which can carry it. What a request supplied is written as plain ASCII escape sequences (`\x1b`, `\n`), so a crafted address cannot inject terminal control codes or a line that looks like another report. At most one report is printed every 10 seconds, with a count of the others, so a flood of requests cannot flood the terminal. The access log is off, so the token is never written to a log. A headless run writes a log file of the run itself. |
| **A10 Mishandling of Exceptional Conditions** | **Applies.** `evie` fails closed. A curve that cannot be processed stops the analysis and names the curve, rather than leaving a placeholder that would bias every later result. A file that is too large or is not what its extension says is refused before it is decoded. A malformed manifest or configuration file is refused, never half-read. A WebSocket message of the wrong shape is ignored. An unexpected server error returns a generic response. A headless run's exit code tells a configuration error from a failed run. |

**What the review changed.**

- **The token check now runs before parameter validation, on every route.**
  Each route always checked the token. But FastAPI validates a route's declared
  parameters before the route itself runs, so a request without the token
  could be told which parameters a route expected (a 422 response) instead of
  being refused outright (401). Nothing else was exposed: no data, and nothing
  the source code does not already show. The check is now attached to every
  route under `/api`, and the test described under A01 pins it.
- **The dashboard reports the requests it refuses** (A01, A09), in the
  terminal that started it. Before, it refused them without recording them
  anywhere, so nothing showed a web page or a program probing it.
- **The minimum-version audit in this repository's CI now covers the build
  requirement** (`setuptools`). Build requirements are not ordinary
  dependencies, so the audit's resolver had left them out.

---

## What is out of scope

These are not vulnerabilities in this project. Reporting them is not useful,
and each is a deliberate position rather than an oversight:

- **`evie` reading a file you gave it and consuming resources.** A pathological
  input can make segmentation slow or memory-hungry. It is an analysis library
  invoked on data you chose.
- **The dashboard being insecure when deliberately exposed to a network.**
  Changing the bind address off loopback is outside the supported
  configuration, as stated above.
- **Anything requiring an attacker who already has local code execution as
  you.** They can read your data directly; they do not need this library.
- **Advisories in an optional extra you have not installed.** Report them if
  the extra is one we ship a floor for and the floor admits the vulnerable
  version — that is a real finding.

## What we would very much like to hear about

- Any path by which reading a data file leads to code execution.
- Any way to reach the dashboard, or its token, from outside the local machine
  in its default configuration.
- A dependency floor that admits a known-vulnerable version.
- A numerical result that changes depending on which optional packages are
  installed. This is not a conventional security bug, but it undermines every
  numerical claim the software makes, and we treat it with equal seriousness.
