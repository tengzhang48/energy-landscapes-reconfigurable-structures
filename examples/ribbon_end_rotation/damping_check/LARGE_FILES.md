# Files left out of this folder

The raw time histories of the check (about 2.3 GB) are not part of the repository. The scripts here write them again. Run these from this folder, after `source env.sh` or with the package installed. A rerun need not give the same bytes; the checksums identify the files that the stored results were computed from. Run times are those recorded with the runs, on one core of a shared machine.

## Releases with the clamp held (`data/`)

| File | Bytes | SHA-256 | Command | Time (s) |
|---|---|---|---|---|
| `data/be_035_nu0.3.npz` | 31508860 | `3cd3315db9e6ca98b89d1ebf48d562e559958e53c919fc82905a4b9c4b45a900` | `python run_one.py be_035_nu0.3 --dL 0.35 --nu 0.3` | 93 |
| `data/be_035_nu0.3_hhalf.npz` | 31508884 | `58cc6247daeee693edbe65f14c028789edb9c51bcb3df569b83eecda0fed1d12` | `python run_one.py be_035_nu0.3_hhalf --dL 0.35 --nu 0.3 --h 5e-05` | 217 |
| `data/be_038_nu0.5.npz` | 31508864 | `243d772d85d9dae4e2ccc0b016667ade5fd04d27fdcb0c021c42ce81410d22cb` | `python run_one.py be_038_nu0.5 --dL 0.38 --nu 0.5` | 89 |
| `data/be_038_nu0.5_hhalf.npz` | 31508888 | `9df465bdab4f585ca8ebfdfa0bfac7f23dcb732202d14f6150b59d4b751865ed` | `python run_one.py be_038_nu0.5_hhalf --dL 0.38 --nu 0.5 --h 5e-05` | 196 |
| `data/be_039_nu0.5.npz` | 62988860 | `4a2d44e80dbdc545d2aabbed4e1e8903fa945027a40131d9b06597db9469e09b` | `python run_one.py be_039_nu0.5 --dL 0.39 --nu 0.5 --t-end 5` | 348 |
| `data/be_039_nu0.5_hhalf.npz` | 62988880 | `1d1b17e5c0a5fcf978196cbe61ee35d6bc8834dd05ec8692a24bdf969096271b` | `python run_one.py be_039_nu0.5_hhalf --dL 0.39 --nu 0.5 --h 5e-05 --t-end 5` | 595 |
| `data/be_040_nu0.05.npz` | 75580856 | `7bf163085d9d8e554b45bba79b700f311bc505868c44c79b4ad1465a6a0e8290` | `python run_one.py be_040_nu0.05 --dL 0.40 --nu 0.05 --t-end 6` | 333 |
| `data/be_040_nu0.099.npz` | 75580864 | `db28fbebd75b2d287e988cc2ebca218cfd33039ca8d2c21e05b7600ac661e611` | `python run_one.py be_040_nu0.099 --dL 0.40 --nu 0.099 --t-end 6` | 291 |
| `data/be_040_nu0.1.npz` | 125948852 | `750da0355639d9833568f96507cc8bf2b6799b78489516fd1b546bb59342b4ed` | `python run_one.py be_040_nu0.1 --dL 0.40 --nu 0.1 --t-end 10` | 384 |
| `data/be_040_nu0.101.npz` | 75580860 | `c8c0dbf5509c97a502caf696b9d6fbb315ad85ed71eb2d7ffec946d2c4cd91e5` | `python run_one.py be_040_nu0.101 --dL 0.40 --nu 0.101 --t-end 6` | 297 |
| `data/be_040_nu0.1_Ix0.5.npz` | 125948872 | `1f75cea75b82d10589ec00f0d0b1507ba8c0983faa1f23478315604326ccaa37` | `python run_one.py be_040_nu0.1_Ix0.5 --dL 0.40 --nu 0.1 --t-end 10 --inertia 0.5` | 377 |
| `data/be_040_nu0.1_Ix2.npz` | 125948872 | `a71413900db2e6341824f2ef776d2b4d3dd26e9a41779b2026a587b3a5b43a5e` | `python run_one.py be_040_nu0.1_Ix2 --dL 0.40 --nu 0.1 --t-end 10 --inertia 2` | 361 |
| `data/be_040_nu0.1_hhalf.npz` | 125948872 | `3ce8dbdfa912db6fd7aa881c44c4bea1330c8b349e4f8799aa5866e290131c3c` | `python run_one.py be_040_nu0.1_hhalf --dL 0.40 --nu 0.1 --h 5e-05 --t-end 10` | 958 |
| `data/be_040_nu0.1_hhalf_Ix0.5.npz` | 62988892 | `c28f8008e1d19dbf6ed7acd0c0b727c72eab6da5d0fad8a8ff8a0ebdbab5e37a` | `python run_one.py be_040_nu0.1_hhalf_Ix0.5 --dL 0.40 --nu 0.1 --h 5e-05 --t-end 5 --inertia 0.5` | 308 |
| `data/be_040_nu0.1_hhalf_Ix2.npz` | 62988880 | `94cbacf0cf04077f36876bd0ad09c74a944e444d291e807e22b84b40a587c96f` | `python run_one.py be_040_nu0.1_hhalf_Ix2 --dL 0.40 --nu 0.1 --h 5e-05 --t-end 5 --inertia 2` | 305 |
| `data/be_040_nu0.1_hquarter.npz` | 62988892 | `c8a4520927da542a93b43f416d88d76704bdc0476c3f38c0dd44493447ddea0d` | `python run_one.py be_040_nu0.1_hquarter --dL 0.40 --nu 0.1 --h 2.5e-05 --t-end 5` | 1059 |
| `data/be_040_nu0.2.npz` | 75580844 | `9c684e8f7a3bfb3c6bf5bd06344a41d3140a782cee3c5153d6769e1929d0ec91` | `python run_one.py be_040_nu0.2 --dL 0.40 --nu 0.2 --t-end 6` | 279 |
| `data/be_040_nu10.npz` | 31508840 | `67ffa30be9961dfdedcbd93f2e6b425d6febea9f94d6d01788ab9bc39d982c54` | `python run_one.py be_040_nu10 --dL 0.40 --nu 10` | 63 |
| `data/be_040_nu10_hhalf.npz` | 31508860 | `e1b031e64454bd33b4c97a2516b9031f029d66e24cc30b21e1569aaa8dc1b7c7` | `python run_one.py be_040_nu10_hhalf --dL 0.40 --nu 10 --h 5e-05` | 249 |
| `data/im_035_nu0.3.npz` | 31508856 | `375af9fe6da5e70c8e8ae5a14be78c1fdbeac5161e7a424551b3e7e13b763c42` | `python run_one.py im_035_nu0.3 --dL 0.35 --nu 0.3 --scheme im` | 220 |
| `data/im_038_nu0.5.npz` | 31508860 | `8c995ec6bd43066d76a8782bc20e1608a03e9c8e9efe645bb9670a4c644ae49d` | `python run_one.py im_038_nu0.5 --dL 0.38 --nu 0.5 --scheme im` | 191 |
| `data/im_039_nu0.5.npz` | 62988852 | `b97005bb3b55f9c8bc6dd52592cbe2aeee19460bd947066da4cde8d9bb4284ae` | `python run_one.py im_039_nu0.5 --dL 0.39 --nu 0.5 --scheme im --t-end 5` | 674 |
| `data/im_040_nu0.099.npz` | 75580852 | `94a611c0d609e26c596d7dd1848a91825f4b6d36eaeb5c820c14b4c72971c39f` | `python run_one.py im_040_nu0.099 --dL 0.40 --nu 0.099 --scheme im --t-end 6` | 918 |
| `data/im_040_nu0.1.npz` | 125948844 | `85fdddf5befc464690faeb09a903311ef896d0993580a80de0c2f8aebb09ed6e` | `python run_one.py im_040_nu0.1 --dL 0.40 --nu 0.1 --scheme im --t-end 10` | 1504 |
| `data/im_040_nu0.101.npz` | 75580848 | `543f1fd5f446b0b821d4ff92893b9bdf3afbe4a5112042dacb21329031c07c6b` | `python run_one.py im_040_nu0.101 --dL 0.40 --nu 0.101 --scheme im --t-end 6` | 938 |
| `data/im_040_nu0.1_Ix0.5.npz` | 75580860 | `07b8b7148a58b0919b5493c19d2947324dadc17e30e8c41bbe90fca916dd6e44` | `python run_one.py im_040_nu0.1_Ix0.5 --dL 0.40 --nu 0.1 --scheme im --t-end 6 --inertia 0.5` | 914 |
| `data/im_040_nu0.1_Ix2.npz` | 75580852 | `ed644570c8ff105940b21054f2be4d5a5e7b3eb757314d4779161d607d3e1787` | `python run_one.py im_040_nu0.1_Ix2 --dL 0.40 --nu 0.1 --scheme im --t-end 6 --inertia 2` | 941 |
| `data/im_040_nu0.1_hhalf.npz` | 75580860 | `7a3b4245e50da85a63ba73346cc4da8a7d01fb41b75781e79667eac88eaf52cd` | `python run_one.py im_040_nu0.1_hhalf --dL 0.40 --nu 0.1 --scheme im --h 5e-05 --t-end 6` | 1464 |
| `data/im_040_nu0.2.npz` | 50396836 | `672a58ddd286b3a4cc3a6db6af07a3ee456072d325547fe9991a578cc9898b57` | `python run_one.py im_040_nu0.2 --dL 0.40 --nu 0.2 --scheme im --t-end 4` | 591 |
| `data/im_040_nu0.3.npz` | 50396836 | `c2cfd59ae7e0dd15d9e83d80d8c7868ebe0639f0c0de0fe4aa81b1ec3cf7dd4e` | `python run_one.py im_040_nu0.3 --dL 0.40 --nu 0.3 --scheme im --t-end 4` | 584 |
| `data/im_040_nu0.5.npz` | 50396836 | `f21aa2706ad83be97f43e6b3b65abfd7e5b1ad1d60cd6a37dec10e2d14a41fb6` | `python run_one.py im_040_nu0.5 --dL 0.40 --nu 0.5 --scheme im --t-end 4` | 579 |
| `data/im_040_nu0.npz` | 125948832 | `cf78c52a701523401dfde09f456e5ea2669e80386968cfbb1ad7d574fd871961` | `python run_one.py im_040_nu0 --dL 0.40 --nu 0 --scheme im --t-end 10` | 1471 |
| `data/im_040_nu10.npz` | 31508836 | `8fb3c67f868f11686660addd963283c9808de9da7fbe992f9a3b103bf832f190` | `python run_one.py im_040_nu10 --dL 0.40 --nu 10 --scheme im` | 150 |

## Turning-clamp runs (`data_turn/`)

| File | Bytes | SHA-256 | Command |
|---|---|---|---|
| `data_turn/turn_be_040_nu0.1.npz` | 18999304 | `3fb38f36612226b414c686334ab77260d024ca88730d6d784b98bcee4d117d91` | `python run_turn.py turn_be_040_nu0.1 --dL 0.40 --nu 0.1` |
| `data_turn/turn_be_040_nu0.1_hhalf.npz` | 18999324 | `de7849cfb251043ab2162cdd0d70d0a5d3a560b557211d8c5eeae2f419210733` | `python run_turn.py turn_be_040_nu0.1_hhalf --dL 0.40 --nu 0.1 --h 5e-05` |
| `data_turn/turn_im_040_nu0.1.npz` | 18999304 | `07b93ef0eb8ab4f2a4a0ffec315d045d139b3bacb84aecf7faca5f7e81dc43bd` | `python run_turn.py turn_im_040_nu0.1 --dL 0.40 --nu 0.1 --scheme im` |

## Time series derived from the releases (`data/series/`)

`python analyze.py` writes one for each file in `data/`, together with `results/analysis.json`.

| File | Bytes | SHA-256 |
|---|---|---|
| `data/series/be_035_nu0.3.npz` | 202762 | `550b2bbce4ca479b790f992ca4d5b3d51b600bc0e51ff227af577b453948cd67` |
| `data/series/be_035_nu0.3_hhalf.npz` | 202762 | `7b757631f21b1634ae5c53537817de0b6678aa55d3915f752617900e80559d3f` |
| `data/series/be_038_nu0.5.npz` | 202762 | `40e4915b30cc61e20c7b5ab589c383ab3d1249c8b04d2baeaa856ee07bf18b9e` |
| `data/series/be_038_nu0.5_hhalf.npz` | 202762 | `066b8aacfa27e83bc1bc15342f16bc479476e85029f645ca998e1f95d749aed9` |
| `data/series/be_039_nu0.5.npz` | 402762 | `ec5c72d3d08f0edbddd16f3e1547012b662cfcc5a8fda48253053edc19cc49e3` |
| `data/series/be_039_nu0.5_hhalf.npz` | 402762 | `ecbf0f5ba6265897aa284dacf50433c2f1c1e32df711711861b482ffc4f65b2e` |
| `data/series/be_040_nu0.05.npz` | 482762 | `ad4383bf2e58ec9ac33fbe4aae7039c1d0c085a4cf703cb5214b0d1881f11d0d` |
| `data/series/be_040_nu0.099.npz` | 482762 | `a3f1f3c1f4715423ac9a631aa9e838b3310adee5b5eda089fc4ffd8383562d73` |
| `data/series/be_040_nu0.1.npz` | 802762 | `d43840f702f43dcb283c8fa3dd9e0ad3921c0c8bbb765c70fe0c8f37abf78919` |
| `data/series/be_040_nu0.101.npz` | 482762 | `1ba0281a0b6a7906ed6f1a61fae3d9c44a32ce99236d24483dabda7a494fb6d3` |
| `data/series/be_040_nu0.1_Ix0.5.npz` | 802762 | `885bbb23f904d7434cdfa4e6f42bef1bbf8a816d25b740ec615fa3dfcc3308c5` |
| `data/series/be_040_nu0.1_Ix2.npz` | 802762 | `a29ede320e8197453107123a0d1db8366ac314ebb534800a25717defa9ef93a7` |
| `data/series/be_040_nu0.1_hhalf.npz` | 802762 | `a62dc304b593114b2e99dd24bcae98089e55fcb09912337d9f52c404ef96fa88` |
| `data/series/be_040_nu0.1_hhalf_Ix0.5.npz` | 402762 | `f5af1f2e5ea9d5bf4b6235879e41f5a8508289ebee4c730f87f1fa584e41b085` |
| `data/series/be_040_nu0.1_hhalf_Ix2.npz` | 402762 | `692cb1da34292a268fcbe19e2adaddb53222c3f58a0b4ad865346a3fb9488b7b` |
| `data/series/be_040_nu0.1_hquarter.npz` | 402762 | `d7ac4a8b3328f7716d9acf546919c148b563a744bd461d40f0b82df359280ccb` |
| `data/series/be_040_nu0.2.npz` | 482762 | `0ad0f3152f7097b7818879f2cfdd3e270cf8fe1677ccb6babb65e24db4e1a962` |
| `data/series/be_040_nu10.npz` | 202762 | `d46a657be602c3742d343dc5c29c2ae9b547584c2d98691a43644022e19104c1` |
| `data/series/be_040_nu10_hhalf.npz` | 202762 | `2a35cef1d2f8e7c122fc5798b73055ea7fc1251b60b107a94f474e45ab46411d` |
| `data/series/im_035_nu0.3.npz` | 202762 | `578d0b8ae2e6939fa835374a44b8458b5b8b1fe8b5507e143ffa77b5a224ba22` |
| `data/series/im_038_nu0.5.npz` | 202762 | `c2b48778d1c5e29aa178e6d482c950497022c88d6fe58f3485844754bb407cdc` |
| `data/series/im_039_nu0.5.npz` | 402762 | `8ad208d5d5fe842494bd3f79c3c85355d0a8f777a286e00b36eb64186fc71a38` |
| `data/series/im_040_nu0.099.npz` | 482762 | `0ab958a3fc2262e5fb6956ac6ca84fd3a016cf2f4bcfaa60b3e070a5638f725b` |
| `data/series/im_040_nu0.1.npz` | 802762 | `959dfe20f27df9d252816ea63a5bc7ef01bc125a8da66c6710f62332588403da` |
| `data/series/im_040_nu0.101.npz` | 482762 | `0ba3d21593eaa68a73fb27562a51e69fd858c17aaef2cbab6d987d649389feb9` |
| `data/series/im_040_nu0.1_Ix0.5.npz` | 482762 | `5d6fe1b36f667d94ce618c1ab83fbd34e6388bee3ddb52890f99a8d61dcbaae3` |
| `data/series/im_040_nu0.1_Ix2.npz` | 482762 | `ad2df44f49c995ce47a8d8370397eaff1e7cfb86a4f72c7d794aab3c72479208` |
| `data/series/im_040_nu0.1_hhalf.npz` | 482762 | `28b24fc96390742b248679c88992cdec565a3f1f649fb781d9959bfbbb4b0e56` |
| `data/series/im_040_nu0.2.npz` | 322762 | `75c7e32e2915f57bf09d440d7a09e0ca3b08f91d1568f05ad5338240e6ee52f3` |
| `data/series/im_040_nu0.3.npz` | 322762 | `8beee20e088e6a83f1796e89f7b60e837f651c090433e51b859297e92c0f67e7` |
| `data/series/im_040_nu0.5.npz` | 322762 | `430ce7dd809b23e7d20831d2de9842dba19e4e1ba934cca1cee619b62f13857e` |
| `data/series/im_040_nu0.npz` | 802762 | `2eebc2c2fc52208a3fdb0fe607c5314b7ec819a849156314f7035cc3e6695e71` |
| `data/series/im_040_nu10.npz` | 202762 | `8f2921f50397f95056f7d91f7e9645a7cc3e444cc64ee09203cf005c4e21f598` |

## State caches

The static states were cached in two Python pickle files, which are not published. The arrays that the scripts use are in `results/states_dW040.npz` (the same values). `python states.py` and `python states039.py` compute them again.

| File | Bytes | SHA-256 |
|---|---|---|
| `results/cache_states_dW040.pkl` | 167835 | `c4e0567670a88fd400fd0884cd294297b632a990869394a1cdb80674da35712b` |
| `results/states_039/cache_states_dW040.pkl` | 42282 | `6405460514a7d744d62d437dccd91a82379df2ebdfdf39c4f0ff0c42c0aea239` |
