# Files left out of this folder

This check has no large raw states. Two input files of the paper's source data are not copied: the coordinates read
from them are in `results/authors_frames_global.npz`.

| File | Bytes | SHA-256 |
|---|---|---|
| `source_data/Supplementary Figure 11a.fig` | 908779 | `2cba46eda5fac088f4003ed5b3cca69695f3b83e6e90dedcbbf1df6d0274f9e6` |
| `source_data/Supplementary Figure 12a.fig` | 908782 | `add0309b0ccbe270fcedefb8d60d20c0fdefc34a1c0b4326aecd53a4fd597424` |

They are in the Source Data archive published with L. Ai et al., *Nat. Commun.* 15, 4886 (2024),
[doi:10.1038/s41467-024-49210-3](https://doi.org/10.1038/s41467-024-49210-3) (CC BY 4.0). Download the archive from
the article page, put the two files in `source_data/` and run `python step0.py`, which writes
`results/authors_frames_global.npz` again.
