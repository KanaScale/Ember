# SGLang static preparation CPU fixture

These four source files are copied verbatim from the modified local SGLang
worktree based on `b8eab207d843333be3a5a6739678dd59fe47e89a`.
`manifest.json` records their byte hashes and upstream repository; `LICENSE`
retains the upstream license.

The CPU tests extract selected methods with `ast` and supply fake dependencies.
They do not import this tree as SGLang or use it as a GPU deployment overlay.
Keeping this snapshot in Git removes the tests' dependency on an ignored local
checkout under `experiments/runs/`. GPU qualification belongs to the separately
versioned experiment sources described in `docs/experiments/`.
