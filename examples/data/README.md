# Data of the examples

All files are CSV. The lines at the top that start with `#` describe the data: system, units, method, reference (with DOI when
known) and the original file it was converted from. Read them with

```python
import pandas as pd
df = pd.read_csv('data/MC/lj-rdf-Verlet1968.csv', comment='#')
```

Values are stored with all their digits; `float_precision='round_trip'` reads them exactly (the default parser of pandas may
differ in the last digit). Unless stated otherwise, LJ data are in reduced units ($\sigma = \epsilon = k_B = 1$). Several data
sets of the same kind are grouped in one file in long format, with a column for the parameter that changes (`rho_b`, `kT`,
`H`, `Structure`, ...).

## `MC/`: simulation data

| File | Content | Source | Used in |
|---|---|---|---|
| `hs-hardwall-Groot1987.csv` | Hard spheres at a hard wall, $\rho(z)$ at 5 bulk densities | Groot et al. (1987), [doi:10.1080/00268978700102631](https://doi.org/10.1080/00268978700102631) | Example2 |
| `hs-hardcylinder-Groot1987.csv` | Hard spheres around a hard cylinder, $\rho(r)$ at 3 bulk densities | same | - |
| `hs-rdf-Barker1971.csv` | Hard-sphere $g(r)$, $\rho_b = 0.2$ to $0.9$ | Barker & Henderson (1971), [doi:10.1080/00268977100101331](https://doi.org/10.1080/00268977100101331) | Example4 |
| `hs-rdf-contact-Barker1971.csv` | Hard-sphere contact value $g(\sigma^+)$ | same | Example4 |
| `hd-rdf-eta0.65.csv` | Hard-disk $g(r)$ at $\eta = 0.65$ | not given | - |
| `lj-hardwall-T1.35.csv` | LJ at a hard wall, $kT = 1.35$, $\rho(z)$ at 3 bulk densities | not confirmed (see the header) | Example3 |
| `lj-slitpore-steele-T1.2-rhob0.5925-MC.csv` | LJ in Steele slit pores, $H$ = 1.8, 2.0, 3.0, 4.0, 7.5 | [doi:10.1063/1.439489](https://doi.org/10.1063/1.439489) | Example3 |
| `lj-slitpore-steele-T1.35-rhob0.09334-H5.csv` | LJ in a Steele slit pore, $H = 5$ | [doi:10.1103/PhysRevE.63.031102](https://doi.org/10.1103/PhysRevE.63.031102) | - |
| `lj-rdf-Verlet1968.csv` | LJ $g(r)$ by MD at 9 states | Verlet (1968), [doi:10.1103/PhysRev.165.201](https://doi.org/10.1103/PhysRev.165.201) | Example4 |
| `lj-rdf-Reatto1986-rho0.84-T0.75.csv` | LJ $g(r)$, $c(r)$ and bridge function near the triple point | Reatto et al. (1986), [doi:10.1103/PhysRevA.33.3451](https://doi.org/10.1103/PhysRevA.33.3451) | - (cited in Example4) |
| `lj-sq-Reatto1986-rho0.84-T0.75.csv` | LJ structure factor $S(q)$, same state | same | - |
| `argon-rdf-Verlet1968-T0.71-rho0.84.csv` | $g(r)$ of argon, $r$ in angstrom | attributed to Verlet (1968), [doi:10.1103/PhysRev.165.201](https://doi.org/10.1103/PhysRev.165.201); origin and units still to be checked | Example4 |
| `lj-vle-NIST.csv`, `lj-isotherms-NIST-TMMC.csv` | LJ vapor-liquid coexistence and isotherms | NIST, Errington (2003) | Example1 |
| `lj-solidfluid-Agrawal1995.csv`, `lj-solidfluid-HansenVerlet1969.csv` | LJ solid-fluid coexistence | see the headers | Example1 |
| `ljts-vle-Vrabec2006.csv`, `ljts-planar-Vrabec2006.csv` | LJTS vapor-liquid equilibrium and planar interface | Vrabec et al. (2006), [doi:10.1080/00268970600556774](https://doi.org/10.1080/00268970600556774) | Example1, Example7 |
| `lj-planar-tension-NIST-TMMC.csv` | Surface tension of the planar interface of the full LJ fluid, $T$ = 0.70, 0.85, 1.10 | NIST, [mmlapps.nist.gov/srs/LJ_PURE](https://mmlapps.nist.gov/srs/LJ_PURE/surface_tension.htm) | Example7 |
| `lj-planar-tension-MD-Lishchuk2018.csv` | Same, by MD with long-range corrections (Mecke and Werth data) | Lishchuk & Fischer (2018), [doi:10.1063/1.5048925](https://doi.org/10.1063/1.5048925); Werth et al. (2013), [doi:10.1016/j.physa.2013.01.048](https://doi.org/10.1016/j.physa.2013.01.048) | Example7 |
| `methane-bulk-GCMC.csv` | Bulk methane: pressure and density vs fugacity, 200-300 K | not given | - |
| `methane-aCarbon-300K-GCMC.csv` | Methane adsorbed in two amorphous carbons at 300 K | not given | Example6 |

## `experimental/`: experimental and literature isotherms

| File | Content | Source | Used in |
|---|---|---|---|
| `methane-saturation.csv` | Methane vapor-liquid saturation | [doi:10.1063/1.555898](https://doi.org/10.1063/1.555898) | Example1 |
| `CH4-MOF5-Zhou2007.csv` | CH4 in MOF-5, absolute and excess, 125-300 K | Zhou et al. (2007), [doi:10.1021/jp074889i](https://doi.org/10.1021/jp074889i) | Example5 |
| `H2-MOF5-Zhou2007.csv` | H2 in MOF-5, absolute and excess, 30-300 K | same | - |
| `CH4-IRMOF-Duren2004.csv` | CH4 in IRMOF-1 (experiment and simulation) and IRMOF-6 | Düren et al. (2004), [doi:10.1021/la0355500](https://doi.org/10.1021/la0355500) | Example5 |
| `CH4-IRMOF1-Fu2015.csv`, `CH4-IRMOF1-Keskin2016.csv`, `CH4-IRMOF1-Pillai2015.csv` | CH4 in IRMOF-1 (GCMC) | Pillai et al. (2015), [doi:10.1021/am506793b](https://doi.org/10.1021/am506793b); Fu et al. (2015) and Keskin et al. (2016) not identified | Example5 |
| `H2-IRMOF1-Fu2015.csv`, `H2-IRMOF1-Kaye2007.csv`, `H2-IRMOF1-Liu2009.csv`, `H2-IRMOF1-Yang2006.csv` | H2 in IRMOF-1 | as in the file names | - |

The original spreadsheets of the isotherms gave only author and year. The DOIs of Zhou, Düren and Pillai were identified on
2026-12-05; the articles of Fu et al. (2015), Keskin et al. (2016), Kaye et al. (2007), Liu et al. (2009) and Yang et al. (2006) were not.

## Conversion notes (2026-12-04)

The `.xls`, `.dat` and `.pickle` files were converted to CSV with all their values (checked value by value) and removed;
they remain in the git history. Changes beyond the format:

- `lj-hardwall-rhob*-T1.35.dat` and `MCdata-lj-hardwall-Balabanic1989.xls` had the same values: merged in `lj-hardwall-T1.35.csv`. The
  spreadsheet was named after Balabanic et al. (1989) but its reference sheet held the BibTeX of Groot et al. (1987), so the source is
  left as not confirmed.
- `lj-radialdistribution-rho0.84-T0.75.dat` (header citing Verlet 1968) became the state $\rho_b = 0.84$, $kT = 0.75$ of
  `lj-rdf-Verlet1968.csv`. On 2026-12-05 that state and $\rho_b = 0.85$, $kT = 0.658$ were removed from the file: the two blocks were
  identical value by value (53 points), so at least one was mislabelled. The state $\rho_b = 0.84$, $kT = 0.75$ is available in
  `lj-rdf-Reatto1986-rho0.84-T0.75.csv`.
- The sheet `Argon` of the Verlet spreadsheet holds the argon $g(r)$ of the same article, with $r$ in angstrom (not reduced
  units); it is kept apart in `argon-rdf-Verlet1968-T0.71-rho0.84.csv`.
- The sheet `IRMOF-6` of `H2-MOF-isotherm-Yang2006.xls` was an exact copy of the methane data of Duren et al. (IRMOF-6) and was dropped.
- The BibTeX sheets (`Info`) of the spreadsheets are summarized in the `#` header lines.
