# Backup

Notebooks that are not part of the current course, kept for reference. They
are outside `docs/`, so they are not built into the course site.

## `earth2studio/`: chapters 5 to 8 of the Earth2Studio module

| Notebook | Topic |
| --- | --- |
| `05-severe-weather-nowcasting.ipynb` | Regional models, StormCast and StormScope, severe weather in global output |
| `06-nowcasting.ipynb` | Coupled nowcasting rollout over a fixed Wyoming storm case |
| `07-data-assimilation.ipynb` | Learned data assimilation and the analysis-to-forecast workflow |
| `08-seasonal-climate-coupled.ipynb` | Long rollouts, coupled models, subseasonal forecasting, climate downscaling |

They still carry their "Chapter N" titles and refer to chapters 1 to 4 of the
Earth2Studio module in `docs/notebooks/earth2studio/`.

To bring a chapter back into the course:

1. Move the notebook to `docs/notebooks/earth2studio/`. Chapter 5 also needs
   `images/` next to it.
   (`images/` also holds three figures no notebook uses: `corrdiff.jpg`,
   `exercise_03.png` and `fno.jpg`.)
2. List it in the `nav` section of `mkdocs.yml`.
3. Add its model and data requests to `environment/prefetch.py` if it should
   have the download fallback that chapters 1 to 4 have.

On NVIDIA Brev, JupyterLab opens in `docs/notebooks/`, so this folder is not
visible in its file browser. Open a terminal and copy the notebook across, or
start JupyterLab from the repository root.
