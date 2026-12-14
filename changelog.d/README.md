# Changelog entries of unreleased changes

Each pull request adds its changelog entry as one file in this folder, instead of
editing `changelog.md`. This way, open pull requests do not conflict with each
other. Nothing needs to be installed or run for that.

- The file is named `<PR number>.<type>.md`, e.g. `385.internal.md`. The type is
  `added` (section "Added/New"), `fixed` ("Fixed/Removed") or `internal`
  ("Internal").
- It contains the text of one entry, without the leading `- ` and without the
  link to the pull request, which is added from the file name. An entry with
  sub-items does not work, because the link is appended to its last line.
- An entry that belongs to two pull requests is one file per pull request with
  exactly the same content.

## Release

[towncrier](https://towncrier.readthedocs.io) collects the files into a new
section of `changelog.md` below `## [Unreleased]` and deletes them. It runs
through [uv](https://docs.astral.sh/uv/):

```bash
uvx towncrier build --draft --version X.Y.Z  # preview
uvx towncrier build --version X.Y.Z
```

Then update the links at the end of `changelog.md` by hand, as before. The
first release with this folder needs one more step by hand: move the entries
that are still listed under `## [Unreleased]` into the new section.
