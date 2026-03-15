{
  description = "vidya — real-time background removal for webcam livestreaming";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };

        # Native libraries that pip wheels (numpy, opencv, torch) need to dlopen
        nativeLibs = with pkgs; [
          stdenv.cc.cc.lib   # libstdc++
          zlib               # libz
          glib               # libglib-2.0
          libGL              # libGL (opencv)
          libsm              # libSM (opencv)
          libice             # libICE
          libx11             # libX11
          libxext            # libXext
        ];

        ldLibraryPath = pkgs.lib.makeLibraryPath nativeLibs;

      in {
        devShells.default = pkgs.mkShell {
          packages = with pkgs; [
            python313
            uv
            v4l-utils   # v4l2-ctl
          ];

          buildInputs = nativeLibs;

          shellHook = ''
            # Symlink NVIDIA/CUDA driver libs into a local dir so we don't
            # pollute LD_LIBRARY_PATH with all of /usr/lib (which breaks
            # Nix binaries due to jemalloc conflicts etc.)
            _cuda_libs="$PWD/.nix-cuda-libs"
            if [ ! -d "$_cuda_libs" ] || [ /usr/lib/libcuda.so.1 -nt "$_cuda_libs" ]; then
              rm -rf "$_cuda_libs"
              mkdir -p "$_cuda_libs"
              for lib in /usr/lib/libcuda.so* \
                         /usr/lib/libnvidia-ml.so* \
                         /usr/lib/libnvidia-ptxjitcompiler.so* \
                         /usr/lib/libnvidia-nvvm.so*; do
                [ -e "$lib" ] && ln -sf "$lib" "$_cuda_libs/"
              done
            fi

            export LD_LIBRARY_PATH="${ldLibraryPath}:$_cuda_libs''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            export UV_PYTHON_PREFERENCE=only-system
          '';
        };
      }
    );
}
