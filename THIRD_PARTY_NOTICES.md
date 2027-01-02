# Third-party notices for SwitchMeter-MA

The SwitchMeter-MA source code is released under the MIT License (see `LICENSE`). That
license covers **the code only**. Several bundled data resources carry their own upstream
terms, and those terms govern the data regardless of the code license. In particular, the
research bundle is **not** usable for commercial purposes, because the DODa dataset it
derives from is licensed NonCommercial.

If you redistribute this bundle, or any derived lexical table, keep this file with it.

## Bundled data resources

| Resource | Origin | License | Redistribution |
|---|---|---|---|
| DODa sentences, semantic category tables, and the attestation counts derived from them | Outchakoucht & Es-Samaali (2021), `darija-open-dataset/dataset` | **CC BY-NC 4.0** (Attribution, NonCommercial) | Permitted with attribution, non-commercial only |
| Curated Darija lexicon and corpus-type word list | Derived from DODa | **CC BY-NC 4.0** (inherited) | Same as DODa |
| Reference frequency lists (English, French, Spanish, Italian) | `pyspellchecker` | MIT (PyPI classifier) | Permitted |
| Moroccan toponym gazetteers (`data/reference/cities.csv`, `countries.csv`) | Compiled for this project from public place-name lists | MIT (same as project code) | Permitted |
| spaCy pipeline `en_core_web_lg` | Explosion AI | MIT (spaCy); model distributed under its own model terms | Used at runtime, not redistributed |

## Runtime dependencies (not redistributed in the bundle)

| Package | Version tested | License |
|---|---|---|
| spaCy | 3.8.x | MIT |
| NLTK | 3.10.x | Apache 2.0 |
| pyspellchecker | 0.9.x | MIT |
| langdetect | 1.0.9 | MIT (PyPI classifier) |
| Plotly | 7.x | MIT |

## Required attribution for DODa

Any use of the bundled Darija tables must credit:

> The DODa dataset: Outchakoucht, A., & Es-Samaali, H. (2021). DODa: A Moroccan Arabic
> (Darija) dataset. https://github.com/darija-open-dataset/dataset, licensed CC BY-NC 4.0.

and state that SwitchMeter-MA has modified the data by extracting category tables,
normalising orthography, and computing attestation counts.

## Consequence for users

- Academic and personal research use: permitted.
- Redistribution of the bundle with attribution: permitted.
- Commercial use of the bundle, or of any table derived from DODa: **not permitted**
  without a separate commercial licence from the DODa copyright holders.

The MIT license on this repository does not and cannot grant commercial rights to the
bundled DODa-derived data.
