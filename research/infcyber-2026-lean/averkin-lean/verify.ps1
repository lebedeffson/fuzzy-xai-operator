$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
function Run-Checked { param([scriptblock]$Command) & $Command; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }
Run-Checked { python tools/no_sorry.py }
Run-Checked { python tools/lint_paper.py }
Run-Checked { python tools/check_claims.py --static }
Run-Checked { lake build }
Run-Checked { python tools/check_claims.py }
