{
  description = "Airgapped Signal training quickstart shell";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-24.11";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
    in {
      devShells = forAllSystems (system:
        let
          pkgs = import nixpkgs { inherit system; };
        in {
          default = pkgs.mkShell {
            packages = with pkgs; [
              bash
              coreutils
              curl
              git
              gnugrep
              gawk
              iproute2
              jq
              python312
              python312Packages.pyyaml
              sqlcipher
              which
            ];
          };
        }
      );
    };
}
