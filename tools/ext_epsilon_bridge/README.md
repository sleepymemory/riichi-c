# Epsilon Prism bridge (`tools/ext_epsilon_bridge`)

Runs [Epsilon Prism v4.0](https://github.com/eq-y/epsilon) (upstream: Epsilon / GPL-3.0)
as a **separate JVM process** and exposes a line-delimited JSON protocol to
`tools/ext_epsilon.py` (used by `tools/rh_table.py` via `e:<model dir|zip>`).

```
rh_table.py --agents e:/path/to/epsilon-prism-v4.0-balance, ...
      │  (python, this repo)
      ▼
tools/ext_epsilon.py  ── stdin/stdout JSON lines ──►  java -cp <epsilon jar>:<classes> EpsilonBridge
                                                        └─ LiveTable (Epsilon engine, one per seat)
```

Only `EpsilonBridge.java` (GPL-3.0-or-later, see header) lives here; it is
compiled on demand with `javac` into `~/.cache/ext_epsilon/bridge-<sha>/`.
No Epsilon code or weights are vendored in this repository.

## Protocol (one JSON line per request/response)

| request | response |
|---|---|
| `{"cmd":"info"}` | `{"ok":true,"variant":"TENHOU_4P","seats":4}` |
| `{"cmd":"event","seat":0,"ev":<MJAI event>}` | `{"ok":true}` |
| `{"cmd":"decide","seat":0}` | `{"ok":true,"action":null}` or `{"ok":true,"action":{"code":..,"type":"DAHAI","tile":..,"base":..,"red":..,"tsumogiri":..,"selection":"..","tiles":[phys ids],"faces":["5mr",...]}}` |
| `{"cmd":"close"}` | `{"ok":true}` then exit |

* Events are the same MJAI dicts as `OurAgent.feed` (`start_game`, `start_kyoku`,
  `tsumo`, `dahai`, `reach`, `reach_accepted`, `chi`, `pon`, `daiminkan`,
  `ankan`, `kakan`, `dora`, ...). The bridge feeds one `LiveTable` per seat.
* `decide` is called when riichienv asks that seat for an action. Epsilon's
  engine enumerates candidate transitions; the policy returns the value-argmax.
  `NO_DECISION` (no decision / only PASS) is reported as `"action":null`, and
  the Python adapter maps it to the legal PASS action.
* `RIICHI_DAHAI` is a single Epsilon action; riichienv splits reach and discard
  into two decisions. The first maps to `reach`, the following one to `dahai`.

## Runtime requirements

* Linux x86_64, **Java 21** (JRE is enough at runtime; a JDK is needed once to
  compile `EpsilonBridge.java`; or pre-set `EPSILON_BRIDGE_CP`).
* The official v4.0 release jar (17.1 MB, `epsilon-prism-1.0-SNAPSHOT-all.jar`)
  **with the Linux DJL JNI added** (the stock jar only ships a Windows JNI and
  will try to download libtorch / fail). Place it at
  `build/ext_epsilon/epsilon-prism-linux.jar` or point `EPSILON_JAR` at it.
* A checkpoint directory with `policy.json` + `m0/{model.json,weights.bin}`
  (v4.0 balance zip is 17.3 MB). A `.zip` path is extracted once under
  `~/.cache/ext_epsilon/weights/`.

Env knobs (see `tools/ext_epsilon.py` docstring): `EPSILON_JAR`,
`EPSILON_JAVA`, `EPSILON_MODEL`, `EPSILON_CACHE_DIR`, `EPSILON_BRIDGE_CP`,
`EPSILON_LD_PRELOAD` / `EPSILON_LIBSTDCXX`, `EPSILON_STATS`,
`EPSILON_KEEP_LOG`.

## Building the Linux JNI for the release jar (one-time, ~5 min)

The release jar is built against DJL PyTorch 2.11.0 with DJL `0.40.9-rocm`
(branch `rocm`) and bundles `jnilib/linux-x86_64/cpu/libdjl_torch.so`? — **no**:
only `jnilib/windows-x86_64/...` is inside. We add the Linux JNI built from
the same DJL sources.

1. Download libtorch 2.11.0 CPU (185.8 MB zip, ~801 MB extracted) — DJL would
   download the same file on first run into `$DJL_CACHE_DIR/pytorch/...`:

   ```bash
   mkdir -p /tmp/epsbridge && cd /tmp/epsbridge
   curl -fsSL --retry 3 -o libtorch.zip \
     "https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-2.11.0%2Bcpu.zip"
   unzip -q libtorch.zip -d libtorch_full
   ```

2. Clone DJL `rocm` branch (djl 0.40.9-rocm) and check out the JNI module:

   ```bash
   git clone --depth 1 -b rocm https://github.com/deepjdk/djl.git /tmp/djl-rocm
   cd /tmp/djl-rocm
   git sparse-checkout set engines/pytorch/pytorch-engine engines/pytorch/pytorch-native
   # If pytorch-engine sources are missing (PyTorchLibrary.java), add it:
   # git sparse-checkout add engines/pytorch/pytorch-engine
   ```

3. Build the JNI (JDK 21 + cmake + gcc/g++). Use the system g++ (9.4 on this
   host) so the resulting `.so` only needs `GLIBCXX_3.4.26` — a conda gcc 15
   build needs `GLIBCXX_3.4.29`, which this host's libstdc++ 3.4.28 lacks.
   If you must use conda gcc, run Java with
   `LD_PRELOAD=/path/to/conda/lib/libstdc++.so.6` (the adapter can find it via
   `EPSILON_LD_PRELOAD`, `EPSILON_LIBSTDCXX`, or `EPSILON_LIBSTDCXX_SEARCH`).

   ```bash
   export JAVA_HOME=/tmp/epsbridge/jdk-21.0.13.1+2   # Temurin 21
   export PATH="$JAVA_HOME/bin:/home/process/.local/bin:/usr/bin:/bin"  # cmake is in ~/.local/bin
   cd /tmp/djl-rocm/engines/pytorch/pytorch-native && rm -rf build
   LIBTORCH_ROOT=/tmp/epsbridge/libtorch_full/libtorch \
   CC=/usr/bin/gcc CXX=/usr/bin/g++ BUILD_JOBS=8 \
   bash build.sh 2.11.0 cpu "" amd64
   # -> build/libdjl_torch.so  (~1.37 MB)
   ```

   (Set `PYTORCH_VERSION`/arguments exactly as above; this is DJL's
   `pytorch-native/build.sh <version> <flavor> <cuda> <platform>`.)

4. Add the JNI to a copy of the release jar:

   ```bash
   cp epsilon-prism-1.0-SNAPSHOT-all.jar epsilon-prism-linux.jar
   mkdir -p stage/jnilib/linux-x86_64/cpu
   cp /tmp/djl-rocm/engines/pytorch/pytorch-native/build/libdjl_torch.so \
      stage/jnilib/linux-x86_64/cpu/
   (cd stage && jar uf ../epsilon-prism-linux.jar jnilib)
   ```

   The stock jar's LibUtils extracts this resource on first run into
   `$DJL_CACHE_DIR/pytorch/2.11.0-cpu-linux-x86_64/`; libtorch itself is
   loaded from the same cache (copied from `libtorch_full/libtorch` or
   downloaded once). On this host the full `$DJL_CACHE_DIR` is ~741 MB.

## License / GPL note

* Upstream Epsilon code is **GPL-3.0**; the v4.0 weights are **MIT**.
* We do **not** copy or link Epsilon code into the Python application: the
  engine runs as a separate `java` process and talks JSON over pipes.
* `EpsilonBridge.java` in this directory directly imports and calls Epsilon
  classes; it is therefore distributed under **GPL-3.0-or-later** and should
  be treated as part of the Epsilon side of the process boundary. It is not
  compiled into any other binary of this repo.
* If you redistribute the jar, weights, or the bridge, comply with GPL-3.0
  (source offer for the Epsilon + bridge code) and the weights' MIT notice.
