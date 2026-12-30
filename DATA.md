# Source data

Create the following paths at the repository root. The preprocessing scripts use the archived field names. Preserve the case and spaces in the original filenames. Only the files below are needed for the analyses.

| Input | Official access and publication | Required local paths | Checks |
|---|---|---|---|
| D1 | [Reaching archive](https://doi.org/10.6084/m9.figshare.31030252) and [data descriptor](https://doi.org/10.1038/s41597-026-07019-3) | `data/raw/D1/dataset.csv`, `hdf5_files/*.h5` and `us_videos/*.mp4` inside D1 | One HDF5 and one video per participant, 36 pairs |
| D2 | [K2MUSE project](https://k2muse.github.io/datasets/), [Kaggle dataset](https://www.kaggle.com/datasets/k2muse/fortest) version 13 and [paper](https://doi.org/10.1177/02783649261444046) | `data/raw/D2/ProcessedData/P*.mat` | P01 through P42, including the reference condition |
| D3 | [Walking archive, version 1](https://doi.org/10.6084/m9.figshare.28937612.v1) and [data descriptor](https://doi.org/10.1038/s41597-026-08156-5) | `data/raw/D3/Processed_update/P*.mat` | 26 original MATLAB files with nested tables |
| D4 | [BioImage Archive S-BIAD1482](https://doi.org/10.6019/S-BIAD1482) and [AnkleImage descriptor](https://doi.org/10.1038/s41597-024-04285-x) | `data/raw/D4/ScientificData/Task 3/Sub_A*/*FL*mat` | 45 combined Task 3 files across nine directories |

Obtain the archives directly from their providers. For D1 extract the dataset package and the videos into the same hierarchy. For D2 use the processed MATLAB data and keep the original HDF5 object references. For D3 expand the processed data archive without re-saving its MATLAB objects. For D4 select all five Task 3 joint-signal files per participant, including the five files that lack the fascicle-length field. The latter files remain in the exclusion audit. No image sequence from Task 5 is required.

Check the providers' file sizes and checksums before unpacking. Run `bash run.sh check` to check the filenames, counts and D1 identifier correspondence. That command does not replace checksum validation. The D1, D3 and D4 distributions used in the analysis were listed under CC BY 4.0 and D2 under CC BY-NC 4.0. Consult the source records for the terms applicable to the version obtained. None of these permissions grants rights over the other collections.

The code reads the existing participant labels locally for grouping. Do not publish the contents of the data, models or results directories as part of the source repository.
