# Third-party components

| Component | Use here | Licence | Redistributed here? |
|---|---|---|---|
| [DOFA](https://github.com/zhu-xlab/DOFA), weights `earthflow/DOFA` | frozen semantic encoder | code MIT, weights CC-BY-4.0 | no (downloaded by `code/scripts/download_weights.py`) |
| [EO-VAE](https://github.com/nilsleh/eo-vae), weights `nilsleh/eo-vae` | decodable encoder / decoder | Apache-2.0 | base weights: no; our fine-tuned / aligned EO-VAE weights on Hugging Face are derivatives distributed under Apache-2.0 |
| [V-JEPA 2](https://github.com/facebookresearch/vjepa2) (via Hugging Face `transformers`) | predictor architecture and initialisation | MIT | architecture code via `transformers`; predictor weights are trained by us |
| [Tessera](https://github.com/ucam-eo/tessera) embeddings | land-surface context | see the Tessera / Source Cooperative terms | no (streamed by `code/scripts/extract_tessera.py`) |
| [EarthNet2021](https://www.earthnet.tech) and its toolkit | data and official ENS | see the EarthNet terms | no |
| [ERA5-Land](https://cds.climate.copernicus.eu) | weather actions | Copernicus licence | no (needs a CDS account) |
| [EO-WM](https://github.com/Luo-Z13/EO-WM) benchmark lists and metric code | Extreme Summer / Seasonal benchmarks | no licence | no (fetched by `code/scripts/fetch_eowm.sh`) |
| Lato, Doto and Figtree fonts (`code/paper/fonts/`) | figures and the demo video | SIL Open Font License 1.1 (`OFL-*.txt`) | yes |
