VoxCeleb1-O, raw cosine scoring, no score normalisation. Each test file embedded once. 95% intervals (cleaned list only): bootstrap over the 40 enrolment speakers, 1000 resamples, seed 1346. ONNX fp16 and 'first 12 s' rows cut every file to its first 12 s (the exported model's input limit). Model card figure quoted from https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb (accessed 2026-10-27): EER only; minDCF and normalisation not stated.

| system | trial_list | n_target | n_impostor | eer_pct | min_dcf_0.01 | min_dcf_0.05 | frr_pct_at_far_0.01 | frr_errors_at_far_0.01 | frr_pct_at_far_0.001 | frr_errors_at_far_0.001 | eer_ci_pct | min_dcf_0.01_ci | min_dcf_0.05_ci | bootstrap_clusters |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PyTorch, full utterance | cleaned | 1.88e+04 | 1.881e+04 | 0.8985 | 0.1104 | 0.0694 | 0.7872 | 148 | 5.51 | 1036 | [0.64, 1.18] | [0.072, 0.140] | [0.049, 0.090] | 40 |
| PyTorch, first 12 s | cleaned | 1.88e+04 | 1.881e+04 | 0.9145 | 0.1069 | 0.06908 | 0.8137 | 153 | 5.521 | 1038 | [0.65, 1.18] | [0.073, 0.137] | [0.048, 0.090] | 40 |
| ONNX fp16 (watch), first 12 s | cleaned | 1.88e+04 | 1.881e+04 | 0.9145 | 0.1073 | 0.06924 | 0.8191 | 154 | 5.515 | 1037 | [0.65, 1.18] | [0.073, 0.137] | [0.048, 0.090] | 40 |
| PyTorch, full utterance | original | 1.886e+04 | 1.886e+04 | 1.039 | 0.1131 | 0.07227 | 1.071 | 202 | 5.801 | 1094 |  |  |  |  |
| PyTorch, first 12 s | original | 1.886e+04 | 1.886e+04 | 1.05 | 0.1097 | 0.07195 | 1.092 | 206 | 5.811 | 1096 |  |  |  |  |
| ONNX fp16 (watch), first 12 s | original | 1.886e+04 | 1.886e+04 | 1.05 | 0.11 | 0.07211 | 1.098 | 207 | 5.806 | 1095 |  |  |  |  |
| model card (speechbrain/spkrec-ecapa-voxceleb) | cleaned |  |  | 0.8 |  |  |  |  |  |  |  |  |  |  |
