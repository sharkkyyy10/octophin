# Contributing

1. Install Node 22.13 or newer, npm, git, curl and bash.
2. Run `bash scripts/setup.sh` once. It installs the site's dependencies and the Playwright browser.
3. Run `git config core.hooksPath scripts/hooks` so the commit hooks are active.
4. Make one change at a time, add or update tests, and run `bash scripts/check.sh` until it is green.
5. Open a pull request. Workflows from outside contributors run only after approval.

Never weaken or delete a test to make it pass; fix the code instead. Every number on the site
must come from a committed result file or a release asset.

## Teaching with a language model

`node tools/teach.mjs --help` lists the options; `tools/mcp.mjs` exposes the same as MCP tools
for editors. Lessons are cleaned to plain ASCII prose, re-trained exactly in CI, refused if they
contain exam text, and judged by the same exams as every other update. To propose a new book for
the curriculum, open a pull request adding it to `creature.config.json` (public domain only).
