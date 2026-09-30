# Model compression

*Draft, 1 October 2026. Numbers are from `deploy/reference/quantize.json`, `precision_eval.json` and `shipping.json`. Still to confirm: whether the supervisors accept the selection criterion discussed at the end.*

## Why compress

The exported encoder in 32-bit floating point is 84.05 MB, over the 60 MB limit for the watch. The policy network is 0.02 MB and does not need compressing. Two standard options were built from the fp32 ONNX file: 16-bit floating point (fp16), which halves the storage of every weight, and dynamic 8-bit integer quantisation (int8), which stores the convolution weights as 8-bit integers with a scale factor and quantises activations on the fly, so it needs no calibration data.

## fp16 needed three fixes

The first fp16 model loaded and ran without complaint, and returned embeddings with an average cosine of 0.964 to fp32, and 0.851 at worst. Nothing crashed. Three causes were found, each by measuring rather than by inspection:

1. **The first ECAPA layer cannot run in fp16.** It is the only layer that still sees raw decibel-scale features (up to about ±63). Its convolution outputs reach about 1,800, where fp16 can only represent steps of 1, and its batch normalisation then divides by standard deviations as small as 4, which magnifies the rounding. Converting one region of the network at a time showed this single layer caused all of the loss. It was kept in fp32, at a cost of under 1 MB for that layer.
2. **The converter rounded constants that belong to fp32 layers.** The conversion tool (onnxconverter-common) turns every stored weight into fp16 even when every node using it is marked to stay fp32. That rounded the 1e-10 floor before the logarithm and a 1e-12 epsilon to zero.
3. **The converter round-tripped values between fp32 layers through fp16.** It wraps each kept layer in type conversions as if its neighbours were fp16, so 40 values inside the fp32 regions were still squeezed through fp16 and back. The visible symptom was that one second of digital silence, as from a muted microphone, produced an embedding of NaN values. LibriSpeech contains no exact silence, so the accuracy evaluation alone would never have shown it. The extra conversions are now removed after conversion, and a test checks silence for every precision.

After the fixes, fp16 matched fp32 with a mean cosine of 0.999997 (worst 0.999935) on 100 held-out one-second chunks. Keeping the front end, the first layer and the pooling in genuine fp32 made the file 4.1 MB larger than a naive conversion (46.51 MB against 42.37 MB). int8 needed no fixes, but matched less closely: mean 0.992, worst 0.971.

## Results

Each precision rebuilt the full score tables (300 enrolment clips, 8,000 one-second chunks) through ONNX Runtime, one input at a time as on the device. The exported policy was then scored on the same 3,200-episode held-out pool as the research phases. The PyTorch row is the original research tables. The fp32 row reproducing it confirms the evaluation harness.

| Precision | Size | EER, 1 s | EER, 5 s | Balanced acc. | FAR | FRR | Audio |
|---|---|---|---|---|---|---|---|
| PyTorch | | 4.17% | 1.02% | 98.98% | 2.03% | 0.00% | 1.19 s |
| fp32 | 84.05 MB | 4.17% | 1.01% | 98.98% | 2.03% | 0.00% | 1.19 s |
| fp16 | 46.51 MB | 4.17% | 1.01% | 98.98% | 2.03% | 0.00% | 1.19 s |
| int8 | 21.87 MB | 4.17% | 1.13% | 98.83% | 2.33% | 0.00% | 1.19 s |

EER is pooled over the 30 enrolled speakers. Balanced accuracy, FAR and FRR are for the shipped policy (seed 11). Over all three seeds, balanced accuracy was 98.90 ± 0.25% for fp32, 98.89 ± 0.26% for fp16 and 98.77 ± 0.21% for int8.

Episode by episode against fp32, fp16 makes the same decision after the same number of seconds on all 3,200 held-out episodes. int8 changes the decision on 15 episodes (0.47%). Twelve of those are impostors it now accepts, so false accepts rise from 61 to 70.

## Choice

fp16 ships: 46.51 MB for the encoder plus 0.02 MB for the policy, 46.53 MB in total, under the 60 MB limit. It is the smallest version with no measurable change in behaviour.

The planning document suggested choosing the smallest version whose EER is no more than 0.5 points worse than fp32. int8 passes that rule, at 1.13% against 1.01%. It was not chosen because it raises the false accept rate from 2.03% to 2.33%. For an authentication system, an impostor being let in is the error that matters most, and at 46.5 MB fp16 already fits. Whether false accepts, rather than the EER margin, should decide is still to be confirmed with the supervisors. int8 remains the fallback if the watch turns out to be short of memory or speed.

No pruning or distillation was tried. The 60 MB limit was met by quantisation alone.
