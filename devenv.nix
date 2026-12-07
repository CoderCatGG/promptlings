{ pkgs, ... }:

{
  languages.python = {
    enable = true;
    lsp.enable = true;
    uv.enable = true;
  };

  packages = [
    pkgs.ruff
  ];
}
