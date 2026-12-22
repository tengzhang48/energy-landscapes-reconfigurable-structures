# Files left out of this folder

The check reads full ring states: node positions along the families of the parent example. They were kept in one folder of 90 files, 109 MB, which is not part of the repository. The parent studies write them again. Run these from the repository root, in this order:

```bash
python examples/meta_ribbon/studies/sweep.py creases 8 --top 70 --no-down   # sweep_creases_N8_states.npz
python examples/meta_ribbon/studies/crease_ts.py 8 --top 115               # crease_ts_N8_A.npz
python examples/meta_ribbon/studies/crease_ts.py 8 --resume                # crease_ts_N8_fold.npz
python examples/meta_ribbon/studies/folded.py 8                            # folded_N8_down.npz
python examples/meta_ribbon/studies/folded.py 8 --W 200                    # needed by the next line
python examples/meta_ribbon/studies/width_check.py 8 --W 200               # width_check_N8_W200_*.npz
```

They go to `examples/meta_ribbon/states/`, where the scripts here read them (set `META_RIBBON_STATES` for another folder). Run times are in the parent README, about an hour in all on one core. The studies also rewrite their own files in the parent `results/` folder. A rerun need not give the same bytes; the checksums identify the files that the stored results were computed from.

## Read by the scripts of this check

| File | Bytes | SHA-256 | Read by |
|---|---|---|---|
| `crease_ts_N8_A.npz` | 425469 | `f2c7124f5982635975d4e5f3d5599bf3efa6c18ed575515a7145a6c1cdc1d059` | step0, step2, step3, step4_nw4, rod_check, shell_sym |
| `crease_ts_N8_fold.npz` | 4048880 | `5a14c0f68d97a5ba66cf7bfdf96065c36f9465bc8b7bf182443ef43a3c909d45` | step0, step2, step3 |
| `folded_N8_down.npz` | 816651 | `cea696fb7b0da93e952034428930847f1a10a70657e7fd059447e23e16603061` | rod_check |
| `sweep_creases_N8_states.npz` | 647711 | `7da04e37040ac33607c9c57a6003ab952a00c9bc85e274c6993dd32b8d199a8f` | step2, step3, shell_sym |
| `width_check_N8_W200_open.npz` | 5235564 | `bdfa6e3bc40918ffeee2238bbc77f416c7865ef8e2408996e64f9ccc598591e5` | step3 (W 200), step4_w400, shell_sym (W 200), crease_dev |
| `width_check_N8_W200_ts.npz` | 4577810 | `06ccfdc9f39129aa44e0690a725ad8420c152084be09340703eefa1cebf4da43` | step3 (W 200) |

## In the same folder, not read by this check

These are states of other studies of the parent example. The commands are those of the table of studies in the parent README.

| File | Bytes | SHA-256 | Written by |
|---|---|---|---|
| `branches_creases_N6_A.npz` | 1392562 | `646cd91e3d528d64ee9645b83183b4588657498964b6157df4c8b9f6bb6b6910` | studies/branches.py creases 6 --only-A |
| `cut_phi120_anchor_down_0.npz` | 715138 | `6efac13ac71f86d3a5271460db24942bdc01d542a0c6fda1f30d693e852a8aa1` | studies/cuts.py with the cut's first command (README, table of studies) |
| `cut_phi120_small_psi_up_0.npz` | 1665001 | `1edb602c8fb1e77299ce5f2f81188f7700b9bca5296e49673b209a3ea86957b7` | studies/cuts.py with the cut's first command (README, table of studies) |
| `cut_psi120_anchor_down.npz` | 737779 | `7e205f957879731c271fbd7f9ce9c3baf6a965ea42902677a62a4d718f5c6698` | studies/cuts.py with the cut's first command (README, table of studies) |
| `cut_psi120_anchor_down_0.npz` | 737779 | `7e205f957879731c271fbd7f9ce9c3baf6a965ea42902677a62a4d718f5c6698` | studies/cuts.py with the cut's first command (README, table of studies) |
| `cut_psi120_anchor_down_1.npz` | 4152117 | `aee587e99a74b8bdc3d9254e58189f3e241b54867a103b864f120f13e7eaebc8` | studies/cuts.py with the cut's first command (README, table of studies) |
| `cut_psi120_anchor_up.npz` | 303949 | `2f2527a2c499168cb6b3c9634347c8a58b6b729cb9d74e2fdc8d9db844dc7e85` | studies/cuts.py with the cut's first command (README, table of studies) |
| `cut_psi120_anchor_up_0.npz` | 303949 | `2f2527a2c499168cb6b3c9634347c8a58b6b729cb9d74e2fdc8d9db844dc7e85` | studies/cuts.py with the cut's first command (README, table of studies) |
| `cut_psi60_anchor_down_0.npz` | 840100 | `62faa08e46dabb5746130143ae7c48f408e17389cac4ab181dde7b6ae9c77062` | studies/cuts.py with the cut's first command (README, table of studies) |
| `cut_psi60_anchor_down_1.npz` | 5247145 | `07df8814ff4578826afe56b9d2db678a01ee17c6be8b4c0be054524f4707e84f` | studies/cuts.py with the cut's first command (README, table of studies) |
| `cut_psi60_anchor_up_0.npz` | 192953 | `0c1aeefe591253e77fb41a0118a6a5599ea5a92a239fd97dc5bb8f056d593299` | studies/cuts.py with the cut's first command (README, table of studies) |
| `cut_psi60_small_phi_up_0.npz` | 6161973 | `ede7b233adf4813984fcd2e9258b17fae3937c196d644306b954587741db2f67` | studies/cuts.py with the cut's first command (README, table of studies) |
| `cut_psi60_small_phi_up_1.npz` | 6162154 | `8b5d040165909fd44c3c32844b04f16b46003b6f56e6a8ef90d5ed96a11a0400` | studies/cuts.py with the cut's first command (README, table of studies) |
| `folded_N8_W200_down.npz` | 1820641 | `6beed463c91b43b1d4ba1b18ba6d898704fe94f2666ee2b63b515b9e07dfdab4` | studies/folded.py 8 --W 200 |
| `folded_N8_W200_up.npz` | 477831 | `e442d39db8308d616ca4926bcc5c031b3aec915913414a4334e8e810bfac4cef` | studies/folded.py 8 --W 200 |
| `folded_N8_up.npz` | 227031 | `ceadf7277bf3cb23666107d1339194996b6d2f821d56ac1b9b5fd790ef2c5a99` | studies/folded.py 8 |
| `kink_branch_N8_one_turn_0.npz` | 715768 | `fe17ec2fe96c319253f37c54593ed63975a18c4b682574768de80d4e725fd2aa` | studies/kink_branch.py 8 |
| `kink_branch_N8_one_turn_mode0.npz` | 3259491 | `f9ea43a22ba5ed21eb1850a8931f0e16d0291f0adae8b72caf3e20938bf1a490` | studies/kink_branch.py 8 |
| `kink_branch_N8_one_turn_mode1.npz` | 5509458 | `9f833c56055f6e71e5637a0cc6a200b40ca43b31354156579cedce44a17ca4cd` | studies/kink_branch.py 8 |
| `kink_branch_N8_one_turn_mode2.npz` | 6145561 | `5b015117241731e34c3f82e0e70611c1b8ced116e3153d65195efaa316abdbd1` | studies/kink_branch.py 8 --turns 1 --modes 2 --tag _sides |
| `kink_branch_N8_one_turn_mode2_cont.npz` | 6160660 | `0611d86892708874729508e4ecabf494566f78fb903b90a14b558084e0956dbb` | studies/kink_branch.py 8 --resume kink_branch_N8_one_turn_mode2.npz --tag _sides_cont |
| `kink_orient_mode0_p_80.npy` | 21584 | `20d0f2101e06f03ff78eae085e59ca807d6f1ceb7ed0937ca5db275510e6c736` | an exploratory run that the stored results do not use |
| `rolling_kinks_N8_A.npy` | 21584 | `5d9fefa47e88819a98a9e2fb76e52cc848e87a7891c898fdb81f7fd5228c4464` | studies/rolling.py kinks 8 80 |
| `rolling_kinks_N8_B.npy` | 21584 | `37ca84dcec49eca8594aae5a522a800a57a520c7dd2162b22c33a21ff99162fc` | studies/rolling.py kinks 8 80 |
| `rolling_kinks_N8_TS.npy` | 21584 | `a25daa00337593e2a3c2dda0cb609624161b5ec0ab027ca54dff80675d95a883` | studies/rolling.py kinks 8 80 |
| `sweep_creases_N6_states.npz` | 2309545 | `6e173f754e985b41b6534cd1f72ae2ebe4b3c31f1d1942cd3837522d9f83dbda` | studies/sweep.py creases 6 |
| `sweep_kinks_N8_states.npz` | 298276 | `059b898fdb604a07f3f032a506b26b90bd76dda87213cdf647f22afe530ab7bc` | studies/sweep.py kinks 8 --top 44 --no-down |
| `switch_creases_N8_folds_end0.npy` | 21584 | `e7f65b39db167fd46f7b87d174bdaa45f19bcd1dc49f26449efad980fcd6ea99` | studies/switch.py creases 8 80 ... --tag _folds --ends (after the held path) |
| `switch_creases_N8_folds_end1.npy` | 21584 | `a8dc6fcef8327f0d6d358c3a5b5aac6a2ede2b0553416757fd5d56a95e73b84b` | studies/switch.py creases 8 80 ... --tag _folds --ends (after the held path) |
| `switch_creases_N8_folds_end2.npy` | 21584 | `035b6a732a6c6b09fa8023b2c644bcb6e2e08ef729c4777aa4d62cbdeebee418` | studies/switch.py creases 8 80 ... --tag _folds --ends (after the held path) |
| `switch_creases_N8_folds_end3.npy` | 21584 | `352f8f4e5c6cdbd09d699fd02912da65688753781d38d335c95f7995c414ed4f` | studies/switch.py creases 8 80 ... --tag _folds --ends (after the held path) |
| `switch_creases_N8_folds_free.npy` | 6415472 | `e38a8c6001548b082ad9cfde528a07aaf1505de0e9909c09780bccbcea2652a5` | studies/switch.py creases 8 80 --source crease_ts_N8_A.npz --at folds --blue 0,4 --red 2,6 --dmax 0.06 --max-points 150 --tag _folds |
| `switch_creases_N8_folds_min.npy` | 21584 | `bbc5e172af202474b17b4e205b0ff9d0a72625f194494113d50ef4d3d6a0746b` | studies/switch.py creases 8 80 --source crease_ts_N8_A.npz --at folds --blue 0,4 --red 2,6 --dmax 0.06 --max-points 150 --tag _folds |
| `switch_creases_N8_folds_path.npz` | 5067295 | `8c42e374e08e75901893a6ffb7e7ded896185d445970931aaef91698d5f3fd84` | studies/switch.py creases 8 80 --source crease_ts_N8_A.npz --at folds --blue 0,4 --red 2,6 --dmax 0.06 --max-points 150 --tag _folds |
| `switch_creases_N8_folds_zero0.npy` | 21584 | `0dd1fd467b01c1ed58fc31715e5ee57f1e96f93f42ea306eac08a563874c694c` | studies/switch.py creases 8 80 --source crease_ts_N8_A.npz --at folds --blue 0,4 --red 2,6 --dmax 0.06 --max-points 150 --tag _folds |
| `switch_creases_N8_folds_zero1.npy` | 21584 | `3135f8ae63205d897a4604187b6c2e8e981bdb376b23b583528d09994def1cdd` | studies/switch.py creases 8 80 --source crease_ts_N8_A.npz --at folds --blue 0,4 --red 2,6 --dmax 0.06 --max-points 150 --tag _folds |
| `switch_creases_N8_folds_zero2.npy` | 21584 | `fab1ed347874e810d68561a843051870edf592c64e008f0da101dbb63832c284` | studies/switch.py creases 8 80 --source crease_ts_N8_A.npz --at folds --blue 0,4 --red 2,6 --dmax 0.06 --max-points 150 --tag _folds |
| `switch_creases_N8_folds_zero3.npy` | 21584 | `04c6b8bb7ba09b071dc15e246f5c6c242d2de905f7df6144e1719f5216304a55` | studies/switch.py creases 8 80 --source crease_ts_N8_A.npz --at folds --blue 0,4 --red 2,6 --dmax 0.06 --max-points 150 --tag _folds |
| `switch_creases_N8_folds_zero4.npy` | 21584 | `b1099fd49bc63221ab09e2b35e7d038ef833699c84a98fd91b6de7f5b5527cd9` | studies/switch.py creases 8 80 --source crease_ts_N8_A.npz --at folds --blue 0,4 --red 2,6 --dmax 0.06 --max-points 150 --tag _folds |
| `switch_creases_N8_folds_zero5.npy` | 21584 | `178550e7a05326b6a094cf1e499531fd4e0b33a0cec5cb0ae80ab0edd5f7399b` | studies/switch.py creases 8 80 --source crease_ts_N8_A.npz --at folds --blue 0,4 --red 2,6 --dmax 0.06 --max-points 150 --tag _folds |
| `switch_creases_N8_folds_zero6.npy` | 21584 | `240007d5b49be2ae2eb8fd39d6ecce809163900c01cb4ead74bee28f54ac31e5` | studies/switch.py creases 8 80 --source crease_ts_N8_A.npz --at folds --blue 0,4 --red 2,6 --dmax 0.06 --max-points 150 --tag _folds |
| `switch_creases_N8_folds_zero7.npy` | 21584 | `3335051a5d5d6e0646de03caee953ab899cabc1b34367873b662b2b803c2ad9c` | studies/switch.py creases 8 80 --source crease_ts_N8_A.npz --at folds --blue 0,4 --red 2,6 --dmax 0.06 --max-points 150 --tag _folds |
| `switch_creases_N8_folds_zero8.npy` | 21584 | `d63e684273514b938bfbefe9b512e2fdf93d566930b1e3d229dba7ec53853032` | studies/switch.py creases 8 80 --source crease_ts_N8_A.npz --at folds --blue 0,4 --red 2,6 --dmax 0.06 --max-points 150 --tag _folds |
| `switch_creases_N8_folds_zero9.npy` | 21584 | `d80c4a73bdff0190c91237f2837177ba2d755e095736ba9a75dd133dde266fcc` | studies/switch.py creases 8 80 --source crease_ts_N8_A.npz --at folds --blue 0,4 --red 2,6 --dmax 0.06 --max-points 150 --tag _folds |
| `switch_creases_N8_min.npy` | 21584 | `63df25279d7970d9f503847abf13af1dc64fdb3b880fad07fe18656200b3b865` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_path.npz` | 13524831 | `ccc47337746f3441d602c8e7d695f83bad5fd6b80c110238f86563c4cc86a222` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero0.npy` | 21584 | `a70aa3aeb30f57dfe6726cd5f26dd8ab59c60d635df4070c86d6ca214951ac05` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero1.npy` | 21584 | `8896a6e1591ea0e94499f138b5ff230d8993df20d04b4648fe3a870b1532ae09` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero10.npy` | 21584 | `6d194c473bce07da03c39edc1621f6aa0cb4aa6a9f74873c0476b70448816efb` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero11.npy` | 21584 | `6b938162000c71eb8747337ce090587b2b4e3f837a2a14e2cc6624cee2e48b51` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero12.npy` | 21584 | `162400a741a61f3470db4bc38b5bc7fb117da517623a648cdf371b04f95781f1` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero13.npy` | 21584 | `1f68e84be262740f0dc37bc4fb7afd5106154f2f79b482cfa1c5a8e428277c13` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero14.npy` | 21584 | `3999f3ba13269b6729eb05aa39fea8cb9c8da22b615616f867cfd1a12bb32cd5` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero15.npy` | 21584 | `497a2a05987574a1563ebbcac5ccf4256ed5068ef668e9cca6c2e738a9693ab3` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero16.npy` | 21584 | `a2a28c48f5bfece679ab43bf7ef83b9a2bbb8f52c6f99000131b2ed101d9a63a` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero17.npy` | 21584 | `1089ee4b0297aab43a6934fd7fb4ea04e3047cce4b63592df1ad01b546ed6add` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero18.npy` | 21584 | `5fcc54a2bca3b9c9052379393f0eae8b7572421379a7d711865d3bd622b6c7f9` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero19.npy` | 21584 | `5831aa01eb83de65e9f2f95deb90b528c50e333e0811d2c20ec690a36cb968aa` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero2.npy` | 21584 | `3591b2386eb6e55feb7999731b9d66c01ae386ca44c9eefc0feb0c130fa73061` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero20.npy` | 21584 | `a0be8b8e79654a2917c3c63c82431a8fbe52018b0b931cdfaa8ce7696ab25917` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero21.npy` | 21584 | `d2e6e7507abffa01d19a9c1094b68e713a22c16dde4e1f2670dec12dcea7a311` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero22.npy` | 21584 | `606ac87558cfcaddc000bf463a331d61917167e742db082d133c78138f92aab6` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero23.npy` | 21584 | `8fc9bff0216134b9f26398779731a93a890fb89f1c37374282621b74530e3a21` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero24.npy` | 21584 | `d7522353f3d63ea88ea082e9eae600bbd68ebf667a6664adc56f9396c03a69ed` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero25.npy` | 21584 | `9cff953011bf12a33845aa147f479b5cb4e0f5eb3d3a15a0734c7a73ae2932f3` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero3.npy` | 21584 | `3d80e07dc076ffc728c07351e70c6310f0d6f01a6ade364d80a780ded7cdf79e` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero4.npy` | 21584 | `d79f3958131c8442c2882a77b649d6e101768ff0ed45ae11370c5cb969413557` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero5.npy` | 21584 | `8df103d46a1b9ab5b91d10d8671e4ce12f2eae001107b98f03256943a35085cd` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero6.npy` | 21584 | `30ffe3b80143472be467631f68a941317db818522311a132c1b9b4500aa3d63f` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero7.npy` | 21584 | `47dcc802b4d99c148e23642afb8d91e6b889ad78f19053ca122103a18bf9f019` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero8.npy` | 21584 | `aea9a5e221f815729de0ae56aaad3649528daff66df416d9bb93590013cb7331` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_creases_N8_zero9.npy` | 21584 | `d8df714a9722d9999ef367463cf45b99d1d3aa57e97a188d845df873c82e7760` | studies/switch.py creases 8, a run without --tag that the stored results do not use |
| `switch_kinks_N8_A_end0.npy` | 21584 | `69eb1ce1005b65c116c1dcddb2b66bc65b6c9905c7e97ca15b3479b6d49a60f5` | studies/switch.py kinks 8 80 ... --tag _A --ends (after the held path) |
| `switch_kinks_N8_A_end1.npy` | 21584 | `82245d75cd510e438609f0a5da7295a5ac46dbf085c6fa5b728287b8576d7b50` | studies/switch.py kinks 8 80 ... --tag _A --ends (after the held path) |
| `switch_kinks_N8_A_free.npy` | 6415472 | `64ac412aca75f1156b6525a27bce8d6613f5cf1721dcdabb334b1bba7dbf06fd` | studies/switch.py kinks 8 80 --source rolling_kinks_N8_A.npy --blue 2,6 --red 4,0 --dmax 0.2 --max-points 150 --tag _A |
| `switch_kinks_N8_A_min.npy` | 21584 | `1a1d30c0a06e589c47aa100b2e8524b759b7d1d04b3f11d3c60446cf69e93319` | studies/switch.py kinks 8 80 --source rolling_kinks_N8_A.npy --blue 2,6 --red 4,0 --dmax 0.2 --max-points 150 --tag _A |
| `switch_kinks_N8_A_path.npz` | 5041746 | `8b4eb3f1635ab40027bc5dfb3557f3b1e587242b110f37de8335411ff6dcef48` | studies/switch.py kinks 8 80 --source rolling_kinks_N8_A.npy --blue 2,6 --red 4,0 --dmax 0.2 --max-points 150 --tag _A |
| `switch_kinks_N8_A_turnm.npy` | 21584 | `69eb1ce1005b65c116c1dcddb2b66bc65b6c9905c7e97ca15b3479b6d49a60f5` | studies/switch.py kinks 8 80 --source rolling_kinks_N8_A.npy --blue 2,6 --red 4,0 --dmax 0.2 --max-points 150 --tag _A |
| `switch_kinks_N8_A_turnp.npy` | 21584 | `82245d75cd510e438609f0a5da7295a5ac46dbf085c6fa5b728287b8576d7b50` | studies/switch.py kinks 8 80 --source rolling_kinks_N8_A.npy --blue 2,6 --red 4,0 --dmax 0.2 --max-points 150 --tag _A |
| `switch_kinks_N8_A_zero0.npy` | 21584 | `0966bb68ad535f08a8ab5edbcbdfbdf23f6ec5e97b50b29f59ae3c5465af260d` | studies/switch.py kinks 8 80 --source rolling_kinks_N8_A.npy --blue 2,6 --red 4,0 --dmax 0.2 --max-points 150 --tag _A |
| `switch_kinks_N8_A_zero1.npy` | 21584 | `84f6dd80ebc5f861e99316fb8176dd7ad3f45251494bc297f07303b2160d3648` | studies/switch.py kinks 8 80 --source rolling_kinks_N8_A.npy --blue 2,6 --red 4,0 --dmax 0.2 --max-points 150 --tag _A |
| `switch_kinks_N8_A_zero2.npy` | 21584 | `4067e2244622ffd3e92c3a3df3d78425480746aa82c5eeef80f6f45fa0e671a9` | studies/switch.py kinks 8 80 --source rolling_kinks_N8_A.npy --blue 2,6 --red 4,0 --dmax 0.2 --max-points 150 --tag _A |
| `switch_kinks_N8_A_zero3.npy` | 21584 | `1489f8a48ccaa1af818bc268882395824047fb14e75a50944d08fb956e37e0f3` | studies/switch.py kinks 8 80 --source rolling_kinks_N8_A.npy --blue 2,6 --red 4,0 --dmax 0.2 --max-points 150 --tag _A |
| `switch_kinks_N8_A_zero4.npy` | 21584 | `4c89e2133c86643ed89c026d7f80dc883e6b03b9bbf4cbfe5aa9705c377282dc` | studies/switch.py kinks 8 80 --source rolling_kinks_N8_A.npy --blue 2,6 --red 4,0 --dmax 0.2 --max-points 150 --tag _A |
