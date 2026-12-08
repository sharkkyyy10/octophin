# Security

Please report vulnerabilities privately through GitHub's "Report a vulnerability" button on the
Security tab of this repository. Do not open a public issue for a security problem.

In scope: the edge worker (`worker/index.js`), the update gate (`ci/merge-updates.mjs`), the creature
file reader (`brain/brain.js`), the exam split (`ci/common.mjs`) and the site. Please test only against
a local relay (`node scripts/dev-relay.mjs`), never against the live site.
