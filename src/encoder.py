"""The frozen speaker encoder.

WHAT AN ENCODER DOES, IN PLAIN TERMS
------------------------------------
A waveform is a huge array of numbers (5 seconds = 80,000 of them) and almost
all of that variation is about *what* was said, not *who* said it. A speaker
encoder is a neural network trained to throw away the "what" and keep the
"who". It maps any length of audio to a fixed-length vector -- here 192
numbers -- called an EMBEDDING.

The useful property is geometric: two recordings of the same person land close
together in that 192-dimensional space, and recordings of different people land
far apart. "Close" is measured with COSINE SIMILARITY, which is the cosine of
the angle between two vectors: +1 means identical direction, 0 means unrelated,
-1 means opposite. If we first scale every embedding to unit length (L2
normalisation), the cosine is just the dot product, which is why we normalise
once here and never think about it again.

The model is ECAPA-TDNN, pretrained by SpeechBrain on VoxCeleb (thousands of
speakers). We never train it. It is used purely as a fixed feature extractor,
which is the single decision that makes this project's timeline realistic --
training a speaker recogniser from scratch would take weeks and a GPU.

CAVEAT WORTH WRITING DOWN: this model has ~20M parameters, well over the 1M
budget in the brief. It is a stand-in so the pipeline can be built. Phase 8
measures exactly how far over it is.
"""

from __future__ import annotations

import numpy as np
import torch

from . import config  # must be first: sets HF_HOME before speechbrain reads it


class FrozenSpeakerEncoder:
    """Wraps SpeechBrain's pretrained ECAPA-TDNN. Inference only, never trained.

    On first use this downloads ~80 MB of weights into models/. After that it
    runs entirely offline.
    """

    def __init__(self, device: str = "cpu", verbose: bool = True) -> None:
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        self.device = device
        config.ENCODER_SAVEDIR.mkdir(parents=True, exist_ok=True)

        if verbose:
            print(f"loading encoder {config.ENCODER_SOURCE} (cpu, frozen) ...")

        self.model = EncoderClassifier.from_hparams(
            source=config.ENCODER_SOURCE,
            savedir=str(config.ENCODER_SAVEDIR),
            run_opts={"device": device},
            # WINDOWS: SpeechBrain defaults to symlinking the downloaded files
            # from the HuggingFace cache into savedir. Creating a symlink on
            # Windows needs Developer Mode or admin rights, and otherwise fails
            # with "OSError: [WinError 1] Incorrect function". COPY duplicates
            # the files instead (~80 MB, both copies under models/, so both are
            # off the C: drive and both are gitignored).
            local_strategy=LocalStrategy.COPY,
        )

        # Freeze, three ways, belt and braces:
        #  1. eval() disables dropout / batchnorm update behaviour
        #  2. requires_grad_(False) means no gradients are even tracked
        #  3. every forward pass below runs inside torch.no_grad()
        self.model.eval()
        for p in self.model.mods.parameters():
            p.requires_grad_(False)

    # -- embedding ---------------------------------------------------------

    @torch.no_grad()
    def embed_batch(self, waveforms: list[np.ndarray], normalise: bool = True) -> np.ndarray:
        """Embed a list of EQUAL-LENGTH waveforms. Returns (N, 192) float32.

        If `normalise`, each row is scaled to unit length so that a dot product
        between two rows is exactly their cosine similarity.
        """
        if not waveforms:
            return np.zeros((0, config.EMBEDDING_DIM), dtype=np.float32)

        lengths = {len(w) for w in waveforms}
        if len(lengths) != 1:
            raise ValueError(
                f"embed_batch needs equal-length waveforms, got lengths {sorted(lengths)}. "
                "Use embed_one() in a loop for variable-length audio."
            )

        batch = torch.from_numpy(np.stack(waveforms)).to(self.device)
        # wav_lens is the RELATIVE length of each item (1.0 = full, no padding).
        # SpeechBrain needs it so padded batches do not pool over silence.
        wav_lens = torch.ones(batch.shape[0], device=self.device)

        emb = self.model.encode_batch(batch, wav_lens=wav_lens)  # (N, 1, 192)
        emb = emb.squeeze(1).cpu().numpy().astype(np.float32)

        if normalise:
            emb = l2_normalise(emb)
        return emb

    @torch.no_grad()
    def embed_one(self, waveform: np.ndarray, normalise: bool = True) -> np.ndarray:
        """Embed a single waveform of any length. Returns (192,) float32."""
        return self.embed_batch([waveform], normalise=normalise)[0]

    # -- bookkeeping -------------------------------------------------------

    def n_parameters(self, trainable_only: bool = False) -> int:
        """Total parameter count. Used by Phase 8's budget accounting."""
        params = self.model.mods.parameters()
        if trainable_only:
            return sum(p.numel() for p in params if p.requires_grad)
        return sum(p.numel() for p in params)


# -- free functions, useful without instantiating the model -------------------


def l2_normalise(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Scale each row to unit length. Works on (D,) or (N, D)."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return x / max(float(np.linalg.norm(x)), eps)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity, safe whether or not the inputs are pre-normalised.

    Accepts (D,) vs (D,), or (N, D) vs (D,), and returns a scalar or (N,).
    """
    a = l2_normalise(np.asarray(a, dtype=np.float32))
    b = l2_normalise(np.asarray(b, dtype=np.float32))
    if a.ndim == 1 and b.ndim == 1:
        return float(np.dot(a, b))
    if a.ndim == 2 and b.ndim == 1:
        return a @ b
    if a.ndim == 1 and b.ndim == 2:
        return b @ a
    return a @ b.T
