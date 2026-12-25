# Silicon Zoo

A categorized, searchable library of the great ASIC architectures and microarchitectures across every field of silicon design — built to be shared.

**Live site:** https://luckymsk.github.io/silicon-zoo/

619 architecture entries across 14 categories (CPU, GPU, AI accelerators, Video & Media, Imaging & ISP, SoC platforms, DSP & Audio, Networking & DPU, Memory & Interconnect, Security, Automotive, Emerging, Testability & DFT, Low-Power Architecture), plus Foundations, a Silicon Success section (bandwidth, latency, power/PPA, testability, yield), a timeline and a glossary.

Every entry is broken down into its base building blocks — the fundamental pieces, how they connect, and the one or two pieces that make that architecture special. All 619 of 619 entries carry hand-written, chip-specific breakdowns. The drill-down goes three levels deep: 619 entries decompose into their signature blocks (Level-2), 619 into the fundamental circuit primitives — FIFOs, muxes, crossbars, arbiters, register files, SRAM banks, CAMs, adder trees (Level-3), and 619 all the way down to gates and transistors (Level-4). Every checked fact carries a primary source, an exact quote, and a status in `fact-records/` (56,639 records).

- `index.html` — the full compendium as a single self-contained page
- `architecture-corpus/` — the same content as a markdown corpus, split into
  `part-01.md`, `part-02.md`, … at entry boundaries (both files outgrew
  GitHub's single-file upload limit in Dec 2026); concatenating the parts
  in order reproduces the full corpus byte-for-byte:
  `cat architecture-corpus/part-*.md > architecture-corpus.md`
- `fact-records/` — the checked-fact records, split into `part-01.json`, …
  Each part is valid JSON with the same metadata and a chunk of the records
  list; merging the parts' `records` in order reproduces the full set.

The compendium keeps growing: new entries and deeper breakdowns are added over time. This repo is refreshed daily.
