# Third-Party Notices

## zxdrfile-derived XDR trajectory code

ztraj includes XDR/XTC/TRR trajectory reader and writer code integrated from zxdrfile v0.4.0 under `src/io/xdr.zig`, `src/io/xtc_format.zig`, and `src/io/trr_format.zig`.

The integrated code is distributed under the BSD 2-Clause License:

BSD 2-Clause License

Copyright (c) 2009-2014, Erik Lindahl & David van der Spoel
Copyright (c) 2014, Robert T. McGibbon (mdtraj modifications)
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

## ManiProt representation specification (clean-room reimplementation)

The backbone local coordinate system (`backboneLcs`), SO(3) log/exp maps, and
intrinsic Fréchet/Karcher mean (`src/analysis/features.zig`), plus the
representation comparison workflow (`src/analysis/maniprot.zig`), are
clean-room Zig reimplementations of the published algorithms from:

- Giottonini et al. (2026), *ManiProt* (arXiv:2604.00580v1)
- Reference implementation: `ibmm-unibe-ch/ManiProt` (MIT License,
  Copyright (c) 2026 Axel Giottonini)

## Dynamics & MSM algorithm references (clean-room implementations)

- **TICA / VAMP-2**: Molgedey & Schuster (1994); Pérez-Hernández et al. (2013);
  Wu & Noé (2020), *Variational approach for learning Markov processes from
  time series data*, J. Nonlinear Sci. 30:23–66.
- **Ledoit-Wolf shrinkage**: Ledoit & Wolf (2004), *A well-conditioned
  estimator for large-dimensional covariance matrices*, J. Multivariate Anal.
  88:365–411.
- **Reversible MSM MLE**: Prinz et al. (2011), J. Chem. Phys. 134:174105;
  Trendelkamp-Schroer et al. (2015), J. Chem. Phys. 143:174101.
