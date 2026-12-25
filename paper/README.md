# Reversing the Matthew Split in KV Retention

**Guoli Wu and Zeyi Wen** · Hong Kong University of Science and Technology (Guangzhou)

[Read the paper](https://arxiv.org/abs/2612.41245) · [Download the PDF](https://arxiv.org/pdf/2612.41245) · [Download the LaTeX source](RankKV_source.tar.gz)

The 36-page manuscript presents RankKV, a training-free method for reranking
the tokens retained by a KV-cache compressor. Sections 4 and 5 describe the
selector and its attention-coverage guarantee. Section 6 reports the experiments.
The final two pages examine how the repetition penalty affects the results.

## Build the paper

Use a full TeX Live installation with pdfLaTeX, BibTeX and `latexmk`. From the
repository root, run

```sh
tar -xzf paper/RankKV_source.tar.gz
cd RankKV_source
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build RankKV.tex
```

The output is `build/RankKV.pdf`. The source archive includes all figure inputs,
the cited references and the conference styles. To check the extracted files
on Linux, run `sha256sum --check SHA256SUMS` in `RankKV_source/`.

The source was rebuilt with TeX Live 2022. All 36 pages matched the supplied
PDF in extracted text and rendered images at 144 dpi. PDF metadata and file
hashes can vary across builds.
