param(
    [Parameter(Mandatory=$true)][string]$SourceDir,
    [Parameter(Mandatory=$true)][string]$OutputDir,
    [string]$ConfigYaml = "configs/eog.yaml"
)

$ErrorActionPreference = "Stop"

python -m exo_eog.cli inspect --source "$SourceDir" --config "$ConfigYaml"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python -m exo_eog.cli run --source "$SourceDir" --condition realMove --config "$ConfigYaml" --out "$OutputDir"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python -m exo_eog.cli verify --run "$OutputDir"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python -m exo_eog.cli report --run "$OutputDir"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
