# Reversing the Matthew Split in KV Retention

**Guoli Wu and Zeyi Wen** · Hong Kong University of Science and Technology (Guangzhou)

[**Read PDF**](https://arxiv.org/pdf/2612.41245) · [**Repository PDF**](https://cdn.jsdelivr.net/gh/WuGL-CS/RankKV@63c353de421bae92526ce0d60cc40b8a91a5eab1/paper/RankKV.pdf) · [arXiv](https://arxiv.org/abs/2612.41245) · [LaTeX source](RankKV_source.tar.gz)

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

The source was tested with TeX Live 2022. The repository PDF is a 36-page
PDF 1.4 export. Rebuilding from LaTeX can produce a different PDF version,
metadata and file hash.
