# TeX Live con la clase acmart (formato ACM) y soporte para español
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      texlive-latex-extra texlive-publishers texlive-fonts-extra \
      texlive-lang-spanish texlive-bibtex-extra texlive-science texlive-plain-generic latexmk make \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /paper
