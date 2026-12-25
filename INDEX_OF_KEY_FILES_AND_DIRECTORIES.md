# DeepSRFusion: Index of Key Files and Directories

This index identifies the source code, trained weights, and benchmark settings included in this package. The supplied examples cover experimental Nup96 and simulated Nup107. All links are relative to this file and work after the directory is copied or extracted. For software versions, dependencies, and MATLAB MEX setup, see the [README](README.md) or the [PDF user guide](User%20Guide%20for%20DeepSRFusion.pdf).

## 1. Source Files for Training and Particle Alignment

| Task | Entry point | What to inspect |
| --- | --- | --- |
| GMM-based coarse alignment and particle averaging | [particle_average.py](particle_average.py) | `main()` loads the weights and input point clouds, calls `all2one_alignment()`, and exports aligned particles for MATLAB. |
| Network and data loading | [model.py](model.py), [data.py](data.py) | `DeepGMR` is the network class instantiated by the supplied inference script; `SMLM3d` prepares the point clouds. The class name does not denote a separate DeepGMR baseline run. |
| Model training | [train.py](train.py) | Training and evaluation code. Training from scratch uses additional data files referenced by local paths; these are not the six Nup107 test files below. |
| Data-driven fine alignment | [Experimental-data driver](fine_aligment_matlab/demo_real_data.m), [simulated-data driver](fine_aligment_matlab/demo_simulated_data.m) | The two MATLAB drivers call [one2all3D_xi.m](fine_aligment_matlab/one2all3D_xi.m) and [one2all3D_sim.m](fine_aligment_matlab/one2all3D_sim.m), respectively. |

## 2. Pretrained Model Weights

The Python inference entry point loads **[data/Pretrain_model/model.t7](data/Pretrain_model/model.t7)**. This is the supplied PyTorch checkpoint for the NPC example; retraining is not required to use it. To verify the file after transfer:

- Size: 6,123,617 bytes
- SHA-256: `fd0522f5c60a37325989a44d8f30edcee7a15419e1c08201f961ee153b1a493b`

## 3. Benchmark Data Files and Configuration Settings

The inference settings are defined **in the `arguments` class in [particle_average.py](particle_average.py)**, and the fine-alignment settings are in the corresponding MATLAB driver. The separate [configs.py](configs.py) parser is not used by this inference entry point: it lists four coarse iterations, whereas the example actually sets `iter_times = 5`.

| Example | Input supplied | Settings and where to find them |
| --- | --- | --- |
| Experimental STORM Nup96 | [storm_nup96_200.mat](data/SMLM_real/storm_nup96_200.mat) | Default Python settings: `real_data = True`, 200 particles, 16 GMM components, `iter_times = 5`, `seed = 1`, `is_rot = False`. The experimental MATLAB driver calls fine alignment with `iter = 5`, `scale = 0.1`, and `USE_SYMMETRY = 0`. |
| Simulated Nup107 | Test files are linked below by rotation range and density of labeling (DOL). | In the same Python entry point, set `real_data = False`, select the input via `data_path`, and set the desired particle count. Keep `is_rot = False`: the rotation condition is already encoded in each test set. The simulated MATLAB driver uses `realign_iter = 5`, `scale = 10`, and `USE_SYMMETRY = 0`. |

| Nup107 rotation range | DOL 30% | DOL 50% | DOL 70% |
| --- | --- | --- | --- |
| 2π | [Input MAT](data/SMLM_3Ddata/nup107_testdata_2pi_dol30.mat) | [Input MAT](data/SMLM_3Ddata/nup107_testdata_2pi_dol50.mat) | [Input MAT](data/SMLM_3Ddata/nup107_testdata_2pi_dol70.mat) |
| π/4 | [Input MAT](data/SMLM_3Ddata/nup107_testdata_pi_4_dol30.mat) | [Input MAT](data/SMLM_3Ddata/nup107_testdata_pi_4_dol50.mat) | [Input MAT](data/SMLM_3Ddata/nup107_testdata_pi_4_dol70.mat) |

### Nup96 Example: Output File and MATLAB Input Path

After setting up the dependencies, run `python particle_average.py` from the package root. With the supplied settings, the output consumed by MATLAB is `checkpoints/test/real_data_result_dgmr.mat`. In the experimental MATLAB driver, change `dataFilePath` from the author's local path to that output, then run the driver from its own directory. It exposes the final structure as `result.finalParticles`. The simulated driver likewise requires a local input path; its `filename` must match the output name selected in Python.