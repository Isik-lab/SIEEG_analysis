# Editing the Overleaf manuscript

The manuscript is a separate git repo, cloned inside this one but ignored by it:

| | |
|---|---|
| Local path | `reports/writing/manuscript/` (ignored via `reports/writing/*`) |
| Remote | `github.com/emaliemcmahon/McMahon_EEG2026_Revised` (private), branch `main` |
| Main files | `main.tex` (main text + Methods), `supplement.tex`, `setup.tex` (packages), `references.bib`, `figures/` |
| Overleaf link | Overleaf ↔ GitHub sync (manual, both directions) |

Always run manuscript git commands as `git -C reports/writing/manuscript ...`, never from this
analysis repo, so the two histories stay separate.

## Sync cycle

1. **Overleaf → GitHub.** In Overleaf: Menu → GitHub → *Push Overleaf changes to GitHub*.
   Do this before every local editing session, because collaborators may have edited online.
2. **GitHub → local.** `git -C reports/writing/manuscript pull`
3. **Edit locally** (see the conventions below), then commit in the manuscript repo.
4. **Local → GitHub.** `git -C reports/writing/manuscript push`. Claude asks before pushing.
5. **GitHub → Overleaf.** In Overleaf: Menu → GitHub → *Pull GitHub changes into Overleaf*.

Keep the gap between steps 1 and 5 short. If the same paragraph is edited in Overleaf in
the meantime, you will get a merge conflict that has to be resolved by hand.

## Marking revisions

**Overleaf Track Changes cannot be used.** Track Changes lives in Overleaf's own database, not
in the `.tex` files, so changes that come in through GitHub/git appear as plain edits. They are
not attributed as tracked suggestions, by you or anyone else. Revisions are marked in the source
instead:

- **New or reworded text** goes inside `\hl{...}`. The `soul` package is already loaded in
  `setup.tex`. Highlight only the words that changed, not the whole sentence.
- **`\hl` limitations (soul):** it can break on `\cite`, `\ref`, math (`$...$`) and nested
  commands. Split the highlight around them, e.g.
  `\hl{we used a 25 ms window} \cite{x} \hl{for all plots}`, or leave those elements outside the
  highlight.
- **Deleted text** is removed from the compiled text, and the old wording is kept as a LaTeX
  comment directly above the edit (`% OLD: ...`), so it is visible in Overleaf but not in the PDF.
- Overleaf's **History** view (and `git diff` here) still shows exact before/after diffs for the
  response-to-reviewers letter.

## Methods review after pushing analysis code

When an analysis-repo `git push` is run in a Claude Code session, a hook
(`.claude/hooks/methods_review_prompt.sh`) reminds Claude to ask whether the Methods should be
reviewed. Pushes to the manuscript repo itself are skipped. If the answer is yes:

1. **Find the code changes to review.** The baseline commit is stored in
   `reports/writing/.last_methods_review`. Review
   `git diff $(cat reports/writing/.last_methods_review)..HEAD -- src scripts makefile`.
   If that file doesn't exist, ask which commit to start from.
2. **Pull the manuscript** (sync steps 1–2 above).
3. **Identify which methods changed in substance**, such as preprocessing, filtering, channel
   selection, regression settings, statistics, smoothing or reliability. Refactors, plotting
   tweaks and file paths do not count.
4. **Propose the smallest possible text edits**, mainly in Methods (`main.tex`, section
   "Materails & Methods") and `supplement.tex`. Change only sentences that are now inaccurate
   or missing a necessary detail; no rewording for style. Show the proposed changes (old → new,
   with `\hl{}` marking) and the code change each one reflects, and wait for approval.
5. **After approval**, apply the edits with the conventions above, commit in the manuscript repo
   with a message that names the analysis commits it reflects, and ask before pushing.
6. **Update the baseline**: `git rev-parse HEAD > reports/writing/.last_methods_review`.
7. **Remind the user** to run *Pull GitHub changes into Overleaf*.

The hook only fires for pushes Claude runs. Pushes from your own terminal don't trigger it; for
those, ask Claude to "review methods changes".
