# Dori 2.0 package: licenses and provenance

This page collects license and provenance references for the Dori 2.0 local
package described by its `LEGGIMI.md` (V27.2). It does not change build flags,
linking, or the distributed binaries.

## Source code and executables

- The package executables (`llama-server.exe`, `test-backend-ops.exe`) and the
  fork sources correspond to branch `main`, V27.2, commit
  `f6cfa262de2ccc4b1031823324ba6e92fa3664ec` of
  <https://github.com/alemoppo/llama.cpp-dory-vulkan>.
- The fork started from the Dory2-compatible snapshot
  <https://github.com/shan18/llama.cpp/commit/c7a2009584dce855eb7dece379010e89f1ceb521>
  and is based on upstream <https://github.com/ggml-org/llama.cpp>.
- The root [LICENSE](../LICENSE) is the MIT license for llama.cpp, with
  copyright notices for The ggml authors (2023-2026) and KyaniteLabs (2026,
  SandRunes Dory input-sharing adaptations). Keep it with copies or
  substantial portions of the software.
- Third-party notices remain in the source tree, including
  [licenses/LICENSE-jsonhpp](../licenses/LICENSE-jsonhpp),
  `vendor/*/LICENSE*`, `gguf-py/LICENSE`, `ui/**/LICENSE` and
  `cmake/license.cmake`.
- The package's `Sorgenti.zip` contains the tracked source tree for V27.2
  (its `README.md` is the upstream file rather than this fork's README).
  `v272.patch` is the difference against V27.1
  (`640cd7af99250b029f0b570cd9138c9920c387f8`) and must not be reapplied to
  the included sources. `SHA256.json`, `Verifica.py` and `bin/hashes.json`
  provide the package checksums.
- The Windows runtime DLLs in `bin/` are distributed under their own licenses,
  with the applicable texts copied into `Licenze/` of the package:
  - `libgcc_s_seh-1.dll`, `libgomp-1.dll`, `libstdc++-6.dll`: GCC runtime
    libraries, GPLv3 with the GCC Runtime Library Exception (`Licenze/gcc/`,
    `Licenze/libgcc/`, `Licenze/libgomp/`, `Licenze/libstdc++/`).
  - `libwinpthread-1.dll`: mingw-w64 winpthreads, MIT (`Licenze/winpthreads/`,
    `Licenze/libwinpthread/`).
  - `libcrypto-4-x64.dll`, `libssl-4-x64.dll`: OpenSSL, Apache License 2.0
    (`Licenze/openssl/LICENSE`).
  - `vulkan-1.dll` is not part of the package; Vulkan is supplied by the
    installed GPU driver.

## Model

- `Modello/Dory2.0-4B-Q5_K_M.gguf` has GGUF metadata
  `general.name = NVIDIA-Nemotron-Labs-Dory2.0-4B` and
  `general.url = https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`.
- NVIDIA publishes the model under the OpenMDW License Agreement, version 1.1:
  <https://openmdw.ai/license/1-1/>. The full agreement is retained in
  [licenses/OpenMDW-1.1.txt](../licenses/OpenMDW-1.1.txt) and in the package
  as `Licenze/OpenMDW-1.1.txt`.
- The model card is at
  <https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF>.
  OpenMDW-1.1 requires anyone distributing the Model Materials or portions of
  them to retain a copy of the agreement and all applicable copyright and
  origin notices. Keep the license text, this origin information and the
  model card notices with any redistribution of the model or its quantized
  derivatives.
- Outputs generated with the model are not restricted by OpenMDW-1.1.

The software licenses of this fork do not replace the model license, and the
model license does not replace the software and runtime licenses above.
