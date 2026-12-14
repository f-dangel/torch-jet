# Changelog entries of unreleased changes

Each pull request adds its changelog entry as one file in this folder, instead of
editing `changelog.md`. This way, open pull requests do not conflict with each
other.

- The file is named `<PR number>.<type>.md`, e.g. `385.internal.md`. The type is
  `added` (section "Added/New"), `fixed` ("Fixed/Removed") or `internal`
  ("Internal").
- It contains the entry's text without the leading `- ` and without the link to
  the pull request, which is added from the file name.
- An entry that belongs to two pull requests is one file per pull request with
  the same text.

At release time, [towncrier](https://towncrier.readthedocs.io) collects the
files into a new section of `changelog.md` and deletes them:

```bash
uvx towncrier build --draft --version X.Y.Z  # preview
uvx towncrier build --version X.Y.Z
```

The first release with this folder also needs one step by hand: move the entries
under `## [Unreleased]` in `changelog.md` into the new section and remove that
heading.
