# QuantForge Notes (the blog)

A dependency-light static blog: Markdown posts in `content/`, a ~200-line generator `build.py` (Python +
the `markdown` package), plain CSS with light / dark themes, and inline-SVG charts generated from the measured numbers.

```bash
pip install markdown
python _source/quantforge-notes/build.py    # writes site/ next to this file; --publish also copies it over the root
```

* Add a post: create `content/NN-name.md` with a front matter block (`title`, `date`, `order`, `summary`, `tags`, `stat`, `stat_label`), start the body with `## TL;DR {#tldr}`,
  add the Vietnamese twin in `content/vi/`, and run the build. `stat` is the headline number shown as the picture of the post;
  the first tag picks its colour.
  A line `{{chart:name}}` is replaced by a chart defined in `build.py` (`CHARTS`).
* Site title, author and the GitHub link live in `site.json` (leave `github_url` empty to hide the link).
* `site/` is the complete output (it also contains `.nojekyll`, so GitHub Pages serves it as is).

## Docs (`/docs/`)

`docs.json` lists the documentation pages and, for each, the sections (by heading) of `README.md`,
`python/quantforge/PIPELINE.md` and `CHANGELOG.md` it is made of. `build.py` extracts them (fence-aware, headings
shifted, relative links pointed at GitHub, an unknown heading is a build error), so the reference text lives in one
place only. Add a page or a section by editing `docs.json`. The docs are English only; the blog has both languages.

## Publishing

`build.py --publish`, then commit and push `main`: GitHub Pages serves the repository root.

## Diagrams

A fenced `mermaid` block whose first line is `%% title` becomes a numbered figure. Mermaid is loaded from jsDelivr, only on pages
with a diagram. Quote node labels, and do not start an edge label with `>` (it is read as a Markdown blockquote).
